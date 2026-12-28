// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
extern "C" void *s842_next_core_launch8();
extern "C" void *s842_next_core_launch8_tree();
#include <stdexcept>
// A pointer pair exists only while the serving thread is submitting one
// checked GDN layer. During graph replay the kernel already has the addresses.
namespace backup170 {
static thread_local float *expected,*destination;
extern "C" int q4_shadow170(float* source,float* backup){
 if(!source)return expected?0:1;
 if(!backup||expected)return 0;
 expected=source;destination=backup;return 1;
}
static float *take(float *p){
 if(!expected)return nullptr;
 if(p!=expected)throw std::logic_error("S170 unexpected GDN layer");
 expected=nullptr;return destination;
}
}

// Local DG2 port: corrected native sqrt for positive norms.
#include "arc_sqrt.hpp"
// Xenithium · the GDN decode core (internal: gdn.cpp instantiates the 4-row segments, gdn_core8.cpp the 8-row ones, both
// at 128 GRF; gdn_core16.cpp the 16-row tree in the 256-GRF library). See gdn.hpp for the semantics and the row protocol.


#include <cmath>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels::arcg107 {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = gdn_bf16;

constexpr int kD = kGdnDim;  // 128
// Value rows of S per work-item (32 items per head).
constexpr int kVR = 4;
constexpr int kOutKSplit = 8;  // out_proj [hidden][val_w]: its k split
// The committed S's store: past L2, through L1 as a stream. Where device memory is compressed (the runtime's default
// on host kernel 7.2.7 at any card count; on 7.0 with one card visible) an L1- and L2-uncached store runs ~4x slower:
// the core at 16 x 1 on one TP4 card, 211 us a layer with both uncached against 58 with this pair (59-60 with either
// on uncompressed memory).
inline constexpr auto kStateStore = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::uncached>};

template <int VR, bool SWISH, int NR, int NP, int ABI, int KM, bool TREE>
class ArcGdn107;

template <int N>
inline esimd::simd<float, N> round_bf16(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  // Avoid a truncating bf16 conversion for two lanes in the DG2 compiler.
  if constexpr (N == 2) {
    esimd::simd<uint32_t,N> b=v.template bit_cast_view<uint32_t>();
    b=(b+0x7fffu+((b>>16)&1u))&0xffff0000u;
    return b.template bit_cast_view<float>();
  } else return esimd::simd<float, N>(esimd::simd<bf16, N>(v));
}
template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}
inline float rsqrt_ieee(float v) SYCL_ESIMD_FUNCTION {
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), ::arc_dg2::sqrt_norm(esimd::simd<float, 1>(v)))[0];
}

// One work-group per value head of this card; item i owns value rows [i VR, i VR + VR) of S and
// conv channels [i VR, i VR + VR) of the head's q, k and v groups. Latency-bound (3 MB of state
// over 24 work-groups), so every global load is issued up front, before anything depends on
// `accept`: S rows, both steps' projection rows (staged in SLM, picked by accept afterwards),
// windows, conv taps, z, the previous a / b, the scalars; then the a / b dots.
// 1 conv: replayed rows (the previous step's projections) then this step's rows, through
// the channel window; bf16(silu) into SLM; the window after the replayed rows is the
// new committed one (written to win[parity] by its owner: the v group by its head,
// q/k by the first head of each key head).
// 2 gates: a / b of replayed rows from the previous step's log, of new rows from the SLM
// partials (summed in item order, bf16; item 0 logs them); g, beta per row.
// 3 state: per row: decay, delta update, output for new rows; the S after the replayed rows
// is written back (the committed state).
// 4 norm: gated RMSNorm of each new row's o (128 values from SLM), y -> core.
// The compile-time shape:
// NR rows of this step the code is unrolled for (1 or kM): a 1-row step loads and dots one x row, one z row and stages
// one current row instead of four clamped copies.
// NP previous-step rows staged (1 or kM): the host's bound on every accept word (GdnState:accept_max).
// ABI a / b dot iterations known at compile time (hidden / 512; 0 = the runtime loop): every weight and x load first,
// then the FMAs in the loop's order (one memory round trip instead of three).
// The previous step's a / b words come in one 8-lane gather instead of 8 scalar loads.
// commit (GdnState:commit): the step's rows are final (a 1-row step is never speculative), so S and the window are
// committed after the last row and the next step replays nothing (accept 0): one state update per row instead of
// two at 1-row decode.
// TREE (DDTree; records only): the segment's record may carry a draft tree (kSegTree) and the previous step's
// accepted rows as a path mask (kSegPath). The replayed rows are staged from the mask's rows; a current row's conv taps
// are its ancestors' inputs (then the window after the replay), and its state update starts from its parent's state:
// the row before it, or (a branch) the parent's state saved to GdnState:tree_S when its first child started. So row
// j's out / y are what a chain of its ancestors computes, bit for bit (the same expressions on the same values).
// The 4-tap conv is one explicit multiply and three fused multiply-adds (taps oldest first): under the project's fast
// floating point the compiler would otherwise choose the contraction per instance, and the tree instance's chain rows
// would come out of another form than the chain cores'.
template <int VR>
inline esimd::simd<float, VR> conv4(esimd::simd<float, VR * kGdnTaps> wt, const esimd::simd<float, VR> &a, const esimd::simd<float, VR> &b,
                                    const esimd::simd<float, VR> &c, const esimd::simd<float, VR> &u) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, VR> w0 = wt.template select<VR, kGdnTaps>(0), w1 = wt.template select<VR, kGdnTaps>(1), w2 = wt.template select<VR, kGdnTaps>(2),
                               w3 = wt.template select<VR, kGdnTaps>(3);
  esimd::simd<float, VR> r = w0 * a;
  r = esimd::simd<float, VR>(__builtin_elementwise_fma(w1.data(), b.data(), r.data()));
  r = esimd::simd<float, VR>(__builtin_elementwise_fma(w2.data(), c.data(), r.data()));
  return esimd::simd<float, VR>(__builtin_elementwise_fma(w3.data(), u.data(), r.data()));
}

template <int VR, bool SWISH, int NR, int NP, int ABI, int KM, bool TREE = false>
sycl::event core(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                 bf16 *core_out, float *backup) {
  constexpr int kItems = kD / VR;
  // A/B reductions always use 32 items to keep the FMA/reduction order independent of VR.
  static_assert(VR == 2 || VR == 4);
  constexpr int kM = KM, kTMax = 2 * KM;  // rows per segment this instance stages (4, or 8)
  constexpr int kAbW = 16;  // k elements per a / b load
  constexpr int kStageF = 0, kConvF = kTMax * 3 * kD, kOF = kM * kD, kAbF = 32 * 2 * kM;
  // TREE: + one saved state of the head (aux bit 48: a tree's only saved row) after the rest. Not
  // in the 16-row instance (its stage and conv rows fill the shared local memory: every saved state goes to tree_S)
  constexpr bool kSaveSlm = false;   // DG2: use tree_S for saved state; the state alone is 64 KiB.
  constexpr int kSaveF = kSaveSlm ? kD * kD : 0;
  constexpr int kSlm = (kStageF + kConvF + kOF + kAbF + kSaveF) * static_cast<int>(sizeof(float));
  constexpr int kConvBase = kStageF, kOBase = kStageF + kConvF, kAbBase = kStageF + kConvF + kOF, kSaveBase = kAbBase + kAbF;  // floats
  const int vh = s.vh(), rep = s.rep(), KW = s.key_w(), VW = s.val_w(), CC = s.conv_ch(), H = s.hidden, ldy = w.qkvz.n, ldab = s.ab_n();
  const float scale = 1.f / std::sqrt(static_cast<float>(s.k_dim)), eps = s.eps;
  // One sequence: host parity, slot 0, the projections are the log (y[parity]). Several: per work-group
  // (value head, segment) the segment's record gives accept / parity / slot; the step's projections
  // come from ystep and the core writes the segment's rows into its slot's log.
  const bool segm = st.seg != nullptr;
  const int sr = segm ? seg_size(rows, st.seg_rows) : rows, nseg = segm ? seg_count(rows, st.seg_rows) : 1;
  float *y0 = st.y[0], *y1 = st.y[1], *ab0 = st.ab[0], *ab1 = st.ab[1];
  bf16 *wn0 = st.win[0], *wn1 = st.win[1];
  const float *yst = segm ? ystep : st.y[parity];
  const size_t sS = st.slot_S, sW = st.slot_win, sY = st.slot_y, sA = st.slot_ab;
  float *S = st.S;
  const int32_t *accept = st.accept, *rec = st.seg;
  const int hpar = parity;
  const bool commit_new = st.commit;
  const int seg_code = st.seg_rows;  // seg_het = unequal segments (records give each one's rows)
  const bf16 *conv = w.conv, *alog = w.a_log, *dtb = w.dt_bias, *nw = w.norm, *wa = w.a, *wb = w.b;
  float *treeS = st.tree_S;
  return q.parallel_for<ArcGdn107<VR, SWISH, NR, NP, ABI, KM, TREE>>(
      sycl::nd_range<2>({static_cast<size_t>(nseg), static_cast<size_t>(vh) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        static_assert(kSlm <= 65536);
        esimd::slm_init<kSlm>();
        // a (segment, value head) grid: the ids come from the launch, not from a division by the run-time head count in every item
        const int sg = static_cast<int>(it.get_group(0)), hv = static_cast<int>(it.get_group(1)), i = static_cast<int>(it.get_local_id(1)), kh = hv / rep;
        auto slm_off = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * sizeof(float)); };
        // the segment: rows [r0, r0 + srows) of the step; its slot's state and logs
        int r0 = sg * sr, srows = rows - r0 < sr ? rows - r0 : sr;
        if (segm && seg_code < 0) seg_span(seg_code, rows, sg, r0, srows);  // unequal segments
        const int32_t *sgr = rec + sg * kSegRec;
        const int acc0 = segm ? sgr[kSegAccept] : accept[0];
        const int par = segm ? (sgr[kSegParity] & 1) : hpar;
        const size_t slot = segm ? static_cast<size_t>(sgr[kSegSlot]) : 0;
        // the tree word and the previous step's accepted-row mask (0 / 0: a chain)
        const uint64_t tw = TREE ? rec_word(sgr, kSegTree, kSegTreeHi) : 0ull, pmask = TREE ? rec_word(sgr, kSegPath, kSegPathHi) : 0ull;
        auto prow = [&](int r) SYCL_ESIMD_FUNCTION { return TREE ? path_row(pmask, r) : r; };
        const float *ycur = yst + static_cast<size_t>(r0) * ldy;
        const float *yprev = (par ? y0 : y1) + slot * sY;
        float *ylog = (par ? y1 : y0) + slot * sY;  // this step's rows, for the sequence's next step
        const float *abprev = (par ? ab0 : ab1) + slot * sA;
        float *abcur = (par ? ab1 : ab0) + slot * sA;
        const bf16 *winR = (par ? wn0 : wn1) + slot * sW;
        bf16 *winW = (par ? wn1 : wn0) + slot * sW;
        // a current row j of the segment (rows past it repeat its last row: finite, never kept)
        auto crow = [&](int j) SYCL_ESIMD_FUNCTION { return static_cast<size_t>(j < srows ? j : srows - 1); };

        // ---- 0: every global load ----
        float *Sp = S + slot * sS + (static_cast<size_t>(hv) * kD + i * VR) * kD;
        esimd::simd<float, VR * kD> Sb;
#pragma unroll
        for (int j = 0; j < VR; ++j) Sb.template select<kD, 1>(j * kD) = esimd::block_load<float, kD>(Sp + j * kD);
        // Each work-item owns a disjoint group of state rows. Preserve
        // exactly the old FP32 bits before applying decay or updating S.
        if(backup){
          float* dst=backup+slot*sS+(static_cast<size_t>(hv)*kD+i*VR)*kD;
#pragma unroll
          for(int j=0;j<VR;++j)
#pragma unroll
            for(int h=0;h<kD;h+=64)
              esimd::block_store<float,64>(dst+j*kD+h,Sb.template select<64,1>(j*kD+h),kStateStore);
        }
        static_assert(KM==8 && VR==2 && !TREE && !SWISH && NR==8 && NP==8);
        // Only called for one full segment, eight current rows and at most eight prior rows.
        esimd::simd<float, VR> zr[kM];
#pragma unroll
        for (int r = 0; r < NR; ++r) zr[r] = esimd::block_load<float, VR>(ycur + crow(r) * ldy + CC + hv * kD + i * VR);
        const esimd::simd<float, VR> wn = esimd::block_load<bf16, VR>(nw + i * VR,esimd::properties{esimd::alignment<4>});
        esimd::simd<float, kM> pa, pb;
        {
          esimd::simd<uint32_t, 2 * kM> off;
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            off[r] = static_cast<uint32_t>((prow(r) * ldab + hv) * sizeof(float));
            off[kM + r] = static_cast<uint32_t>((prow(r) * ldab + vh + hv) * sizeof(float));
          }
          esimd::simd<float, 2 * kM> pab = esimd::gather<float, 2 * kM>(abprev, off);
          pa = pab.template select<kM, 1>(0);
          pb = pab.template select<kM, 1>(kM);
        }
        const float al = static_cast<float>(alog[hv]), db = static_cast<float>(dtb[hv]);
        if (i < 32) { // preserve 32 lanes and order for the a/b projection
          esimd::simd<float, kAbW> acc[2 * kM];
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) acc[j] = 0.f;
          const bf16 *pwa = wa + static_cast<size_t>(hv) * H, *pwb = wb + static_cast<size_t>(hv) * H;
          if constexpr (ABI > 0) {  // every load first, then the FMAs in the loop's order
            esimd::simd<bf16, ABI * kAbW> la, lb, lx[NR];
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const int k0 = i * kAbW + j * 32 * kAbW;
              la.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwa + k0);
              lb.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) lx[r].template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
            }
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const esimd::simd<float, kAbW> va = la.template select<kAbW, 1>(j * kAbW), vb = lb.template select<kAbW, 1>(j * kAbW);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = lx[r].template select<kAbW, 1>(j * kAbW);
                acc[r] = xv * va + acc[r];
                acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          } else {
#pragma unroll 4
            for (int k0 = i * kAbW; k0 < H; k0 += 32 * kAbW) {
              const esimd::simd<float, kAbW> va = esimd::block_load<bf16, kAbW>(pwa + k0), vb = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
                acc[r] = xv * va + acc[r];
                acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          }
          esimd::simd<float, 2 * kM> part;
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) part[j] = esimd::reduce<float>(acc[j], std::plus<>());
          esimd::slm_block_store<float, 2 * kM>(slm_off(kAbBase + i * 2 * kM), part);
        }
        const int A = acc0 < 0 ? 0 : (acc0 > kM ? kM : acc0);
        const int T = A + srows;
        const int last = commit_new ? T - 1 : A - 1;  // the row after which S and the window are committed (-1: before any)

        auto rne16 = [](esimd::simd<float,16> v) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t,16> u=v.bit_cast_view<uint32_t>();
          u=(u+0x7fffu+((u>>16)&1u))&0xffff0000u;
          return esimd::simd<float,16>(u.bit_cast_view<float>());
        };
        const esimd::simd<uint32_t,16> lanes(0,1);
        const esimd::simd<uint32_t,16> offsets=((lanes>>1)*uint32_t(ldy)+(lanes&1u))*4u;
        const esimd::simd<uint32_t,16> slane=((lanes>>1)*(3u*kD)+(lanes&1u))*4u;
        // Keep slots 0..7 for last step and slots 8..15 for the new rows. No overlap
        // when the previous step is rejected midway. The recurrence skips rejected slots.
#pragma unroll 1
        for (int G=0;G<3;G++) {
          const int c=(G==0?kh*kD:(G==1?KW+kh*kD:2*KW+hv*kD))+2*i;
          const bool owner=G==2||hv%rep==0;
          const esimd::simd<float,16> old=esimd::gather<float,16>(yprev+c,offsets);
          const esimd::simd<float,16> cur=esimd::gather<float,16>(ycur+c,offsets);
          const esimd::simd<float,8> w0=esimd::block_load<bf16,8>(conv+c*4);
          esimd::simd<float,16> wf[4];
#pragma unroll
          for(int k=0;k<4;k++){
            wf[k].select<8,2>(0)=w0[k];
            wf[k].select<8,2>(1)=w0[4+k];
          }
          esimd::simd<float, 24> u(0.f);
#pragma unroll
          for(int j=0;j<3;j++) u.select<2,1>(2*j)=esimd::simd<float,2>(esimd::block_load<bf16,2>(winR+j*CC+c,esimd::properties{esimd::alignment<4>}));
#pragma unroll
          for(int block=0;block<2;block++){
            u.select<16,1>(6)=rne16(block ? cur : old);
            esimd::simd<float,16> a=u.select<16,1>(0);
            esimd::simd<float,16> cv=wf[0]*a;
#pragma unroll
            for(int j=1;j<4;j++) {
              a=u.select<16,1>(j*2);
              cv=esimd::simd<float,16>(__builtin_elementwise_fma(wf[j].data(),a.data(),cv.data()));
            }
            const esimd::simd<float,16> values=rne16(cv*sigmoid_v<16>(cv));
            const esimd::simd<uint32_t,16> at=slane+slm_off(kConvBase+(block*8*3+G)*kD+2*i);
            esimd::slm_scatter<float,16>(at,values);
            if(block==0) {
              // Elements 2*A through 2*A+5 are the last three committed pairs.
              esimd::simd<float,6> tail=u.select<6,1>(2*A);
              u.select<6,1>(0)=tail;
              if(owner){
#pragma unroll
                for(int j=0;j<3;j++){
                  esimd::simd<float,2> v=tail.select<2,1>(j*2);
                  esimd::block_store<bf16,2>(winW+j*CC+c,esimd::simd<bf16,2>(v),esimd::properties{esimd::alignment<4>});
                }
              }
            }
          }
          if(owner) esimd::scatter<float,16>(ylog+c,offsets,cur);
        }
        esimd::barrier();
        auto slot107 = [&](int t) SYCL_ESIMD_FUNCTION {return t<A?t:kM+t-A;};
        constexpr bool pre = true;
        if (pre) {
          const int nq = T - A;
          auto norm_row = [&](int u) SYCL_ESIMD_FUNCTION {
            const bool isk = u < T;
            const int t = isk ? u : A + (u - T);
            const uint32_t off = slm_off(kConvBase + (slot107(t) * 3 + (isk ? 1 : 0)) * kD);
            const esimd::simd<float, kD> r = esimd::slm_block_load<float, kD>(off);
            const float f = rsqrt_ieee(esimd::reduce<float>(r * r, std::plus<>()) + 1e-6f);
            esimd::slm_block_store<float, kD>(off, isk ? esimd::simd<float, kD>(r * f) : esimd::simd<float, kD>(r * (f * scale)));
          };
          // Item 32 is idle while rows 0..23 normalise q and k.
          // Reuse its idle time to reduce a and b in the original order.
          if(i==32){
        esimd::simd<float, 2 * kM> abn(0.f);  // new rows: a0..a3 | b0..b3 (bf16 values)
#pragma unroll
        for (int p = 0; p < 32; ++p) abn += esimd::slm_block_load<float, 2 * kM>(slm_off(kAbBase + p * 2 * kM));
        abn = round_bf16<2 * kM>(abn);
            esimd::slm_block_store<float,2*kM>(slm_off(kAbBase),abn);

#pragma unroll
          for (int r = 0; r < kM; ++r) {
            abcur[static_cast<size_t>(r) * ldab + hv] = abn[r];
            abcur[static_cast<size_t>(r) * ldab + vh + hv] = abn[kM + r];
          }
        }
          if constexpr (2 * kTMax <= kItems) {  // one row per item
            if (i < T + nq) norm_row(i);
          } else {  // the 16-row instance's up to 64 rows, two per item
            for (int u = i; u < T + nq; u += kItems) norm_row(u);
          }
          esimd::barrier();
        }

        // ---- 2: gates ----
        esimd::simd<float,2*kM> abn=esimd::slm_block_load<float,2*kM>(slm_off(kAbBase));
        esimd::simd<float, kTMax> av(0.f), bv(0.f);
#pragma unroll
        for (int t = 0; t < kTMax; ++t) {
          const int tp = t < kM ? t : 0;
          const int tn = t - A < 0 ? 0 : (t - A > kM - 1 ? kM - 1 : t - A);
          av[t] = t < A ? static_cast<float>(pa[tp]) : static_cast<float>(abn[tn]);
          bv[t] = t < A ? static_cast<float>(pb[tp]) : static_cast<float>(abn[kM + tn]);
        }
        const esimd::simd<float, kTMax> xx = av + db;
        esimd::simd<float, kTMax> sp = esimd::log(esimd::simd<float, kTMax>(1.f) + esimd::exp(xx));
        sp.merge(xx, xx > 20.f);
        const float ea = esimd::exp(esimd::simd<float, 1>(al))[0];
        const esimd::simd<float, kTMax> decay = esimd::exp(sp * (-ea));
        const esimd::simd<float, kTMax> beta = sigmoid_v<kTMax>(bv);

        // ---- 3: state ----
        // TREE: row j's saved state (a branch row: a later row is its child) in tree_S, per (step row, head)
        auto tree_slot = [&](int j) SYCL_ESIMD_FUNCTION { return treeS + ((static_cast<size_t>(r0 + j) * vh + hv) * kD + i * VR) * kD; };
        const uint64_t aux = TREE ? rec_word(sgr, kSegTreeAux, kSegTreeAux2) : 0ull;  // side / save / restore rows (rows.hpp)
        esimd::simd<float, TREE ? VR * kD : 16> Shold;  // the holder's state around a side leaf
        const bool save_reg = kSaveSlm && ((aux >> 48) & 1u);  // a tree's only saved state: in SLM (kSaveBase)
        for (int t = 0; t < T; ++t) {
          bool side = false;  // a side leaf (its update in temporaries: the holder's state stays)
          if constexpr (TREE) {
            if (t >= A) {
              const int j = t - A;
              if ((aux >> (32 + j)) & 1u) {  // the parent's saved state back
                if (save_reg) {
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::slm_block_load<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD));
                } else {
                  const float *src = tree_slot(tree_parent(tw, j));
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::block_load<float, kD>(src + jj * kD);
                }
              }
              side = (aux >> j) & 1u;
            }
          }
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + (slot107(t) * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + (slot107(t) * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<8>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[t], bt = beta[t];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          if constexpr (TREE) {
            if (side) Shold = Sb;
          }
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
          if (t >= A) {
            const esimd::simd<float, kD> qr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + (slot107(t) * 3 + 0) * kD));
            esimd::simd<float, kD> qn = qr;  // normalised and scaled in 1b
            if (!pre) qn = qr * (rsqrt_ieee(esimd::reduce<float>(qr * qr, std::plus<>()) + 1e-6f) * scale);
            esimd::simd<float, VR> ov;
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
              ov[j] = esimd::reduce<float>(row * qn, std::plus<>());
            }
            esimd::slm_block_store<float, VR>(slm_off(kOBase + (t - A) * kD + i * VR), round_bf16<VR>(ov),esimd::properties{esimd::alignment<8>});
          }
          if (t == last) {
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              // the committed S bypasses L2 (LSC hint stores take <= 64 elements): nothing reads it before the next
              // step, and the 1.5 MB per layer does not drain through L2 into the next GEMM's weight stream. Same bits.
#pragma unroll
              for (int h = 0; h < kD; h += 64)
                esimd::block_store<float, 64>(Sp + j * kD + h, Sb.template select<64, 1>(j * kD + h), kStateStore);
            }
          }
          if constexpr (TREE) {
            if (side) Sb = Shold;
          }
          if constexpr (TREE) {
            if (t >= A && ((aux >> (16 + t - A)) & 1u)) {  // a later in-place row's parent: its state for it
              const int j = t - A;
              if (save_reg) {
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::slm_block_store<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD), Sb.template select<kD, 1>(jj * kD));
              } else {
                float *dst = tree_slot(j);
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::block_store<float, kD>(dst + jj * kD, Sb.template select<kD, 1>(jj * kD));
              }
            }
          }
        }
        esimd::barrier();
        // One full reduction per output row instead of 64 identical copies.
        if(i<kM) {
          const auto o=esimd::slm_block_load<float,kD>(slm_off(kOBase+i*kD));
          const float rr=rsqrt_ieee(esimd::reduce<float>(o*o,std::plus<>())/static_cast<float>(kD)+eps);
          esimd::slm_block_store<float,1>(slm_off(kAbBase+i),esimd::simd<float,1>(rr),esimd::properties{esimd::alignment<4>});
        }
        esimd::barrier();
        const auto scales=esimd::slm_block_load<float,kM>(slm_off(kAbBase));
#pragma unroll
        for (int r=0;r<NR;r++) {
          if (r>=srows)break;
          const float rr=scales[r];
          const esimd::simd<float, VR> om = esimd::slm_block_load<float, VR>(slm_off(kOBase + r * kD + i * VR),esimd::properties{esimd::alignment<8>});
          const esimd::simd<float, VR> zb = round_bf16<VR>(zr[r]);
          esimd::simd<float, VR> gate = sigmoid_v<VR>(zb);
          if constexpr (SWISH) gate = zb * gate;  // silu(z) = z sigmoid(z)
          const esimd::simd<float, VR> y = om * rr * wn * gate;
          esimd::block_store<bf16, VR>(core_out + static_cast<size_t>(r0 + r) * VW + hv * kD + i * VR, esimd::simd<bf16, VR>(round_bf16<VR>(y)),esimd::properties{esimd::alignment<4>});
        }
        // ---- 5: several sequences: this step's q | k | v rows into the slot's log (from the SLM stage;
        // last, so no store waits on a load) ----
      });
}
}

namespace xenithium::kernels::arcg686 {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = gdn_bf16;

constexpr int kD = kGdnDim;  // 128
// Value rows of S per work-item (32 items per head).
constexpr int kVR = 4;
constexpr int kOutKSplit = 8;  // out_proj [hidden][val_w]: its k split
// The committed S's store: past L2, through L1 as a stream. Where device memory is compressed (the runtime's default
// on host kernel 7.2.7 at any card count; on 7.0 with one card visible) an L1- and L2-uncached store runs ~4x slower:
// the core at 16 x 1 on one TP4 card, 211 us a layer with both uncached against 58 with this pair (59-60 with either
// on uncompressed memory).
inline constexpr auto kStateStore = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::uncached>};

template <int VR, bool SWISH, int NR, int NP, int ABI, int KM, bool TREE>
class ArcGdn686;

template <int N>
inline esimd::simd<float, N> round_bf16(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  // Avoid a truncating bf16 conversion for two lanes in the DG2 compiler.
  if constexpr (N == 2 || N == 1) {
    esimd::simd<uint32_t,N> b=v.template bit_cast_view<uint32_t>();
    b=(b+0x7fffu+((b>>16)&1u))&0xffff0000u;
    return b.template bit_cast_view<float>();
  } else return esimd::simd<float, N>(esimd::simd<bf16, N>(v));
}
template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}
inline float rsqrt_ieee(float v) SYCL_ESIMD_FUNCTION {
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), ::arc_dg2::sqrt_norm(esimd::simd<float, 1>(v)))[0];
}

// One work-group per value head of this card; item i owns value rows [i VR, i VR + VR) of S and
// conv channels [i VR, i VR + VR) of the head's q, k and v groups. Latency-bound (3 MB of state
// over 24 work-groups), so every global load is issued up front, before anything depends on
// `accept`: S rows, both steps' projection rows (staged in SLM, picked by accept afterwards),
// windows, conv taps, z, the previous a / b, the scalars; then the a / b dots.
// 1 conv: replayed rows (the previous step's projections) then this step's rows, through
// the channel window; bf16(silu) into SLM; the window after the replayed rows is the
// new committed one (written to win[parity] by its owner: the v group by its head,
// q/k by the first head of each key head).
// 2 gates: a / b of replayed rows from the previous step's log, of new rows from the SLM
// partials (summed in item order, bf16; item 0 logs them); g, beta per row.
// 3 state: per row: decay, delta update, output for new rows; the S after the replayed rows
// is written back (the committed state).
// 4 norm: gated RMSNorm of each new row's o (128 values from SLM), y -> core.
// The compile-time shape:
// NR rows of this step the code is unrolled for (1 or kM): a 1-row step loads and dots one x row, one z row and stages
// one current row instead of four clamped copies.
// NP previous-step rows staged (1 or kM): the host's bound on every accept word (GdnState:accept_max).
// ABI a / b dot iterations known at compile time (hidden / 512; 0 = the runtime loop): every weight and x load first,
// then the FMAs in the loop's order (one memory round trip instead of three).
// The previous step's a / b words come in one 8-lane gather instead of 8 scalar loads.
// commit (GdnState:commit): the step's rows are final (a 1-row step is never speculative), so S and the window are
// committed after the last row and the next step replays nothing (accept 0): one state update per row instead of
// two at 1-row decode.
// TREE (DDTree; records only): the segment's record may carry a draft tree (kSegTree) and the previous step's
// accepted rows as a path mask (kSegPath). The replayed rows are staged from the mask's rows; a current row's conv taps
// are its ancestors' inputs (then the window after the replay), and its state update starts from its parent's state:
// the row before it, or (a branch) the parent's state saved to GdnState:tree_S when its first child started. So row
// j's out / y are what a chain of its ancestors computes, bit for bit (the same expressions on the same values).
// The 4-tap conv is one explicit multiply and three fused multiply-adds (taps oldest first): under the project's fast
// floating point the compiler would otherwise choose the contraction per instance, and the tree instance's chain rows
// would come out of another form than the chain cores'.
template <int VR>
inline esimd::simd<float, VR> conv4(esimd::simd<float, VR * kGdnTaps> wt, const esimd::simd<float, VR> &a, const esimd::simd<float, VR> &b,
                                    const esimd::simd<float, VR> &c, const esimd::simd<float, VR> &u) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, VR> w0 = wt.template select<VR, kGdnTaps>(0), w1 = wt.template select<VR, kGdnTaps>(1), w2 = wt.template select<VR, kGdnTaps>(2),
                               w3 = wt.template select<VR, kGdnTaps>(3);
  esimd::simd<float, VR> r = w0 * a;
  r = esimd::simd<float, VR>(__builtin_elementwise_fma(w1.data(), b.data(), r.data()));
  r = esimd::simd<float, VR>(__builtin_elementwise_fma(w2.data(), c.data(), r.data()));
  return esimd::simd<float, VR>(__builtin_elementwise_fma(w3.data(), u.data(), r.data()));
}

template <int VR, bool SWISH, int NR, int NP, int ABI, int KM, bool TREE = false>
sycl::event core(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                 bf16 *core_out, float *backup) {
  constexpr int kItems = kD / VR;
  // A/B reductions always use 32 items to keep the FMA/reduction order independent of VR.
  static_assert(VR == 1);
  constexpr int kM = KM, kTMax = 2 * KM;  // rows per segment this instance stages (4, or 8)
  constexpr int kAbW = 16;  // k elements per a / b load
  constexpr int kStageF = 0, kConvF = kTMax * 3 * kD, kOF = kM * kD, kAbF = 32 * 2 * kM;
  // TREE: + one saved state of the head (aux bit 48: a tree's only saved row) after the rest. Not
  // in the 16-row instance (its stage and conv rows fill the shared local memory: every saved state goes to tree_S)
  constexpr bool kSaveSlm = false;   // DG2: use tree_S for saved state; the state alone is 64 KiB.
  constexpr int kSaveF = kSaveSlm ? kD * kD : 0;
  constexpr int kSlm = (kStageF + kConvF + kOF + kAbF + kSaveF) * static_cast<int>(sizeof(float));
  constexpr int kConvBase = kStageF, kOBase = kStageF + kConvF, kAbBase = kStageF + kConvF + kOF, kSaveBase = kAbBase + kAbF;  // floats
  const int vh = s.vh(), rep = s.rep(), KW = s.key_w(), VW = s.val_w(), CC = s.conv_ch(), H = s.hidden, ldy = w.qkvz.n, ldab = s.ab_n();
  const float scale = 1.f / std::sqrt(static_cast<float>(s.k_dim)), eps = s.eps;
  // One sequence: host parity, slot 0, the projections are the log (y[parity]). Several: per work-group
  // (value head, segment) the segment's record gives accept / parity / slot; the step's projections
  // come from ystep and the core writes the segment's rows into its slot's log.
  const bool segm = st.seg != nullptr;
  const int sr = segm ? seg_size(rows, st.seg_rows) : rows, nseg = segm ? seg_count(rows, st.seg_rows) : 1;
  float *y0 = st.y[0], *y1 = st.y[1], *ab0 = st.ab[0], *ab1 = st.ab[1];
  bf16 *wn0 = st.win[0], *wn1 = st.win[1];
  const float *yst = segm ? ystep : st.y[parity];
  const size_t sS = st.slot_S, sW = st.slot_win, sY = st.slot_y, sA = st.slot_ab;
  float *S = st.S;
  const int32_t *accept = st.accept, *rec = st.seg;
  const int hpar = parity;
  const bool commit_new = st.commit;
  const int seg_code = st.seg_rows;  // seg_het = unequal segments (records give each one's rows)
  const bf16 *conv = w.conv, *alog = w.a_log, *dtb = w.dt_bias, *nw = w.norm, *wa = w.a, *wb = w.b;
  float *treeS = st.tree_S;
  return q.parallel_for<ArcGdn686<VR, SWISH, NR, NP, ABI, KM, TREE>>(
      sycl::nd_range<2>({static_cast<size_t>(nseg), static_cast<size_t>(vh) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        static_assert(kSlm <= 65536);
        esimd::slm_init<kSlm>();
        // a (segment, value head) grid: the ids come from the launch, not from a division by the run-time head count in every item
        const int sg = static_cast<int>(it.get_group(0)), hv = static_cast<int>(it.get_group(1)), i = static_cast<int>(it.get_local_id(1)), kh = hv / rep;
        auto slm_off = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * sizeof(float)); };
        // the segment: rows [r0, r0 + srows) of the step; its slot's state and logs
        int r0 = sg * sr, srows = rows - r0 < sr ? rows - r0 : sr;
        if (segm && seg_code < 0) seg_span(seg_code, rows, sg, r0, srows);  // unequal segments
        const int32_t *sgr = rec + sg * kSegRec;
        const int acc0 = segm ? sgr[kSegAccept] : accept[0];
        const int par = segm ? (sgr[kSegParity] & 1) : hpar;
        const size_t slot = segm ? static_cast<size_t>(sgr[kSegSlot]) : 0;
        // the tree word and the previous step's accepted-row mask (0 / 0: a chain)
        const uint64_t tw = TREE ? rec_word(sgr, kSegTree, kSegTreeHi) : 0ull, pmask = TREE ? rec_word(sgr, kSegPath, kSegPathHi) : 0ull;
        auto prow = [&](int r) SYCL_ESIMD_FUNCTION { return TREE ? path_row(pmask, r) : r; };
        const float *ycur = yst + static_cast<size_t>(r0) * ldy;
        const float *yprev = (par ? y0 : y1) + slot * sY;
        float *ylog = (par ? y1 : y0) + slot * sY;  // this step's rows, for the sequence's next step
        const float *abprev = (par ? ab0 : ab1) + slot * sA;
        float *abcur = (par ? ab1 : ab0) + slot * sA;
        const bf16 *winR = (par ? wn0 : wn1) + slot * sW;
        bf16 *winW = (par ? wn1 : wn0) + slot * sW;
        // a current row j of the segment (rows past it repeat its last row: finite, never kept)
        auto crow = [&](int j) SYCL_ESIMD_FUNCTION { return static_cast<size_t>(j < srows ? j : srows - 1); };

        // ---- 0: every global load ----
        float *Sp = S + slot * sS + (static_cast<size_t>(hv) * kD + i * VR) * kD;
        esimd::simd<float, VR * kD> Sb;
#pragma unroll
        for (int j = 0; j < VR; ++j) Sb.template select<kD, 1>(j * kD) = esimd::block_load<float, kD>(Sp + j * kD);
        // Each work-item owns a disjoint group of state rows. Preserve
        // exactly the old FP32 bits before applying decay or updating S.
        if(backup){
          float* dst=backup+slot*sS+(static_cast<size_t>(hv)*kD+i*VR)*kD;
#pragma unroll
          for(int j=0;j<VR;++j)
#pragma unroll
            for(int h=0;h<kD;h+=64)
              esimd::block_store<float,64>(dst+j*kD+h,Sb.template select<64,1>(j*kD+h),kStateStore);
        }
        static_assert(KM==8 && VR==1 && !TREE && !SWISH && NR==8 && NP==8);
        // Only called for one full segment, eight current rows and at most eight prior rows.
        constexpr int E=8;
        static_assert(VR==1 && kItems*E==kM*kD && kD==128 && kM==8);
        const int er=i/16, ec=(i%16)*E;
        const esimd::simd<float,E> ez=esimd::block_load<float,E>(ycur+crow(er)*ldy+CC+hv*kD+ec);
        const esimd::simd<float,E> ew=esimd::block_load<bf16,E>(nw+ec);
        if (i >= 64 && i < 96) {
            const int aLane=i-64; // same 32 partial sums, no convolution owners
          esimd::simd<float, kAbW> acc[2 * kM];
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) acc[j] = 0.f;
          const bf16 *pwa = wa + static_cast<size_t>(hv) * H, *pwb = wb + static_cast<size_t>(hv) * H;
          if constexpr (ABI > 0) {  // every load first, then the FMAs in the loop's order
            esimd::simd<bf16, ABI * kAbW> la, lb, lx[NR];
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const int k0 = aLane * kAbW + j * 32 * kAbW;
              la.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwa + k0);
              lb.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) lx[r].template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
            }
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const esimd::simd<float, kAbW> va = la.template select<kAbW, 1>(j * kAbW), vb = lb.template select<kAbW, 1>(j * kAbW);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = lx[r].template select<kAbW, 1>(j * kAbW);
                acc[r] = xv * va + acc[r];
                acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          } else {
#pragma unroll 4
            for (int k0 = aLane * kAbW; k0 < H; k0 += 32 * kAbW) {
              const esimd::simd<float, kAbW> va = esimd::block_load<bf16, kAbW>(pwa + k0), vb = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
                acc[r] = xv * va + acc[r];
                acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          }
          esimd::simd<float, 2 * kM> part;
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) part[j] = esimd::reduce<float>(acc[j], std::plus<>());
          esimd::slm_block_store<float, 2 * kM>(slm_off(kAbBase + aLane * 2 * kM), part);
        }
        const int A = acc0 < 0 ? 0 : (acc0 > kM ? kM : acc0);
        const int T = A + srows;
        const int last = commit_new ? T - 1 : A - 1;  // the row after which S and the window are committed (-1: before any)

        if(i<64){ // each of 64 owners moves two convolution channels
        auto rne16 = [](esimd::simd<float,16> v) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t,16> u=v.bit_cast_view<uint32_t>();
          u=(u+0x7fffu+((u>>16)&1u))&0xffff0000u;
          return esimd::simd<float,16>(u.bit_cast_view<float>());
        };
        const esimd::simd<uint32_t,16> lanes(0,1);
        const esimd::simd<uint32_t,16> offsets=((lanes>>1)*uint32_t(ldy)+(lanes&1u))*4u;
        const esimd::simd<uint32_t,16> slane=((lanes>>1)*(3u*kD)+(lanes&1u))*4u;
        // Keep slots 0..7 for last step and slots 8..15 for the new rows. No overlap
        // when the previous step is rejected midway. The recurrence skips rejected slots.
#pragma unroll 1
        for (int G=0;G<3;G++) {
          const int c=(G==0?kh*kD:(G==1?KW+kh*kD:2*KW+hv*kD))+2*i;
          const bool owner=G==2||hv%rep==0;
          const esimd::simd<float,16> old=esimd::gather<float,16>(yprev+c,offsets);
          const esimd::simd<float,16> cur=esimd::gather<float,16>(ycur+c,offsets);
          const esimd::simd<float,8> w0=esimd::block_load<bf16,8>(conv+c*4);
          esimd::simd<float,16> wf[4];
#pragma unroll
          for(int k=0;k<4;k++){
            wf[k].select<8,2>(0)=w0[k];
            wf[k].select<8,2>(1)=w0[4+k];
          }
          esimd::simd<float, 24> u(0.f);
#pragma unroll
          for(int j=0;j<3;j++) u.select<2,1>(2*j)=esimd::simd<float,2>(esimd::block_load<bf16,2>(winR+j*CC+c,esimd::properties{esimd::alignment<4>}));
#pragma unroll
          for(int block=0;block<2;block++){
            u.select<16,1>(6)=rne16(block ? cur : old);
            esimd::simd<float,16> a=u.select<16,1>(0);
            esimd::simd<float,16> cv=wf[0]*a;
#pragma unroll
            for(int j=1;j<4;j++) {
              a=u.select<16,1>(j*2);
              cv=esimd::simd<float,16>(__builtin_elementwise_fma(wf[j].data(),a.data(),cv.data()));
            }
            const esimd::simd<float,16> values=rne16(cv*sigmoid_v<16>(cv));
            const esimd::simd<uint32_t,16> at=slane+slm_off(kConvBase+(block*8*3+G)*kD+2*i);
            esimd::slm_scatter<float,16>(at,values);
            if(block==0) {
              // Elements 2*A through 2*A+5 are the last three committed pairs.
              esimd::simd<float,6> tail=u.select<6,1>(2*A);
              u.select<6,1>(0)=tail;
              if(owner){
#pragma unroll
                for(int j=0;j<3;j++){
                  esimd::simd<float,2> v=tail.select<2,1>(j*2);
                  esimd::block_store<bf16,2>(winW+j*CC+c,esimd::simd<bf16,2>(v),esimd::properties{esimd::alignment<4>});
                }
              }
            }
          }
          if(owner) esimd::scatter<float,16>(ylog+c,offsets,cur);
        }
        }
        esimd::barrier();
        auto slot145 = [&](int t) SYCL_ESIMD_FUNCTION {return t<A?t:kM+t-A;};
        constexpr bool pre = true;
        if (pre) {
          const int nq = T - A;
          auto norm_row = [&](int u) SYCL_ESIMD_FUNCTION {
            const bool isk = u < T;
            const int t = isk ? u : A + (u - T);
            const uint32_t off = slm_off(kConvBase + (slot145(t) * 3 + (isk ? 1 : 0)) * kD);
            const esimd::simd<float, kD> r = esimd::slm_block_load<float, kD>(off);
            const float f = rsqrt_ieee(esimd::reduce<float>(r * r, std::plus<>()) + 1e-6f);
            esimd::slm_block_store<float, kD>(off, isk ? esimd::simd<float, kD>(r * f) : esimd::simd<float, kD>(r * (f * scale)));
          };
          // Item 32 is idle while rows 0..23 normalise q and k.
          // Reuse its idle time to reduce a and b in the original order.
          if(i==32){
        esimd::simd<float, kM> pa, pb;
        {
          esimd::simd<uint32_t, 2 * kM> off;
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            off[r] = static_cast<uint32_t>((prow(r) * ldab + hv) * sizeof(float));
            off[kM + r] = static_cast<uint32_t>((prow(r) * ldab + vh + hv) * sizeof(float));
          }
          esimd::simd<float, 2 * kM> pab = esimd::gather<float, 2 * kM>(abprev, off);
          pa = pab.template select<kM, 1>(0);
          pb = pab.template select<kM, 1>(kM);
        }
        const float al = static_cast<float>(alog[hv]), db = static_cast<float>(dtb[hv]);

        esimd::simd<float, 2 * kM> abn(0.f);  // new rows: a0..a3 | b0..b3 (bf16 values)
#pragma unroll
        for(int p=0;p<32;p+=4) {
                auto part4=esimd::slm_block_load<float,8*kM>(slm_off(kAbBase+p*2*kM));
                #pragma unroll
                for(int j=0;j<4;++j)abn+=part4.template select<2*kM,1>(j*2*kM);
            }
        abn = round_bf16<2 * kM>(abn);
                    // Lanes [0,8) for replay, [8,16) for verification. The unconsumed suffix is ignored.
            static_assert(kM==8 && kTMax==2*kM);
            esimd::simd<float,kTMax> av,bv;
            av.template select<kM,1>(0)=pa;
            bv.template select<kM,1>(0)=pb;
            av.template select<kM,1>(kM)=abn.template select<kM,1>(0);
            bv.template select<kM,1>(kM)=abn.template select<kM,1>(kM);
const esimd::simd<float, kTMax> xx = av + db;
        esimd::simd<float, kTMax> sp = esimd::log(esimd::simd<float, kTMax>(1.f) + esimd::exp(xx));
        sp.merge(xx, xx > 20.f);
        const float ea = esimd::exp(esimd::simd<float, 1>(al))[0];
        const esimd::simd<float, kTMax> decay = esimd::exp(sp * (-ea));
        const esimd::simd<float, kTMax> beta = sigmoid_v<kTMax>(bv);


            static_assert(2*kTMax<=kAbF);
            esimd::slm_block_store<float,kTMax>(slm_off(kAbBase),decay);
            esimd::slm_block_store<float,kTMax>(slm_off(kAbBase+kTMax),beta);

#pragma unroll
          for (int r = 0; r < kM; ++r) {
            abcur[static_cast<size_t>(r) * ldab + hv] = abn[r];
            abcur[static_cast<size_t>(r) * ldab + vh + hv] = abn[kM + r];
          }
        }
          if constexpr (2 * kTMax <= kItems) {  // one row per item
            if (i < T + nq) norm_row(i);
          } else {  // the 16-row instance's up to 64 rows, two per item
            for (int u = i; u < T + nq; u += kItems) norm_row(u);
          }
          esimd::barrier();
        }

        // Uniform work-group operation. Producer's stores precede the original barrier.
        const esimd::simd<float,kTMax> decay=esimd::slm_block_load<float,kTMax>(slm_off(kAbBase));
        const esimd::simd<float,kTMax> beta=esimd::slm_block_load<float,kTMax>(slm_off(kAbBase+kTMax));
        // ---- 3: state ----
        // TREE: row j's saved state (a branch row: a later row is its child) in tree_S, per (step row, head)
        auto tree_slot = [&](int j) SYCL_ESIMD_FUNCTION { return treeS + ((static_cast<size_t>(r0 + j) * vh + hv) * kD + i * VR) * kD; };
        const uint64_t aux = TREE ? rec_word(sgr, kSegTreeAux, kSegTreeAux2) : 0ull;  // side / save / restore rows (rows.hpp)
        esimd::simd<float, TREE ? VR * kD : 16> Shold;  // the holder's state around a side leaf
        const bool save_reg = kSaveSlm && ((aux >> 48) & 1u);  // a tree's only saved state: in SLM (kSaveBase)
        // A is the count of previously committed rows to replay.
        // This specialization is called only with !commit_new.
        // Replay has no Q, no parent restore, and no speculative saves.
#pragma unroll 1
        for(int t=0;t<A;++t){
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + (t * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + (t * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<4>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[t], bt = beta[t];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
        }
          if(A>0) {
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              // the committed S bypasses L2 (LSC hint stores take <= 64 elements): nothing reads it before the next
              // step, and the 1.5 MB per layer does not drain through L2 into the next GEMM's weight stream. Same bits.
#pragma unroll
              for (int h = 0; h < kD; h += 64)
                esimd::block_store<float, 64>(Sp + j * kD + h, Sb.template select<64, 1>(j * kD + h), kStateStore);
            }
          }
        for(int row280=0;row280<srows;row280++) {
          const int t=A+row280;
          bool side = false;  // a side leaf (its update in temporaries: the holder's state stays)
          if constexpr (TREE) {
            {
              const int j = t - A;
              if ((aux >> (32 + j)) & 1u) {  // the parent's saved state back
                if (save_reg) {
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::slm_block_load<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD));
                } else {
                  const float *src = tree_slot(tree_parent(tw, j));
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::block_load<float, kD>(src + jj * kD);
                }
              }
              side = (aux >> j) & 1u;
            }
          }
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + ((kM+row280) * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + ((kM+row280) * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<4>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[kM+row280], bt = beta[kM+row280];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          if constexpr (TREE) {
            if (side) Shold = Sb;
          }
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
          {
            const esimd::simd<float, kD> qr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + ((kM+row280) * 3 + 0) * kD));
            esimd::simd<float, kD> qn = qr;  // normalised and scaled in 1b
            if (!pre) qn = qr * (rsqrt_ieee(esimd::reduce<float>(qr * qr, std::plus<>()) + 1e-6f) * scale);
            esimd::simd<float, VR> ov;
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
              ov[j] = esimd::reduce<float>(row * qn, std::plus<>());
            }
            esimd::slm_block_store<float, VR>(slm_off(kOBase + (t - A) * kD + i * VR), round_bf16<VR>(ov),esimd::properties{esimd::alignment<4>});
          }
          if constexpr (TREE) {
            if (side) Sb = Shold;
          }
          if constexpr (TREE) {
            if (((aux >> (16 + t - A)) & 1u)) {  // a later in-place row's parent: its state for it
              const int j = t - A;
              if (save_reg) {
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::slm_block_store<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD), Sb.template select<kD, 1>(jj * kD));
              } else {
                float *dst = tree_slot(j);
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::block_store<float, kD>(dst + jj * kD, Sb.template select<kD, 1>(jj * kD));
              }
            }
          }
        }
        esimd::barrier();
        // One full reduction per output row instead of 64 identical copies.
        if(i<kM) {
          const auto o=esimd::slm_block_load<float,kD>(slm_off(kOBase+i*kD));
          const float rr=rsqrt_ieee(esimd::reduce<float>(o*o,std::plus<>())/static_cast<float>(kD)+eps);
          esimd::slm_block_store<float,1>(slm_off(kAbBase+i),esimd::simd<float,1>(rr),esimd::properties{esimd::alignment<4>});
        }
        esimd::barrier();
        const float rr=esimd::slm_block_load<float,1>(slm_off(kAbBase+er),esimd::properties{esimd::alignment<4>})[0];
        const esimd::simd<float,E> om=esimd::slm_block_load<float,E>(slm_off(kOBase+er*kD+ec));
        if(er<srows){
            esimd::simd<bf16,E> result;
            #pragma unroll
            for(int j=0;j<E;j++){
                const esimd::simd<float,1> one{float(ez[j])};
                const esimd::simd<float,1> w1{float(ew[j])};
                const esimd::simd<float,1> o1{float(om[j])};
                const auto gate=sigmoid_v<1>(round_bf16<1>(one));
                const esimd::simd<float,1> y=o1*rr*w1*gate;
                result[j]=bf16(float(round_bf16<1>(y)[0]));
            }
            esimd::block_store<bf16,E>(core_out+static_cast<size_t>(r0+er)*VW+hv*kD+ec,result);
        }
        // ---- 5: several sequences: this step's q | k | v rows into the slot's log (from the SLM stage;
        // last, so no store waits on a load) ----
      });
}
}

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
namespace xenithium::kernels::gdn_detail {
using bf=gdn_bf16;
template<bool SWISH> sycl::event core_launch8(sycl::queue&,const GdnShape&,int,const bf*,const GdnWeights&,const GdnState&,int,const float*,bf*);
template<> sycl::event core_launch8<false>(sycl::queue &q,const GdnShape &s,int rows,const bf *x,const GdnWeights &w,const GdnState &st,int parity,const float *ystep,bf *core_out){
 static auto orig=reinterpret_cast<decltype(&core_launch8<false>)>(s842_next_core_launch8());
 if(!orig) throw std::runtime_error("S107 GDN reference missing");
 const bool ok=rows==8&&s.hidden==2048&&s.vh()==16&&s.rep()==2&&s.val_w()==2048&&s.key_w()==1024&&w.qkvz.n==6144&&s.ab_n()==32&&
   !s.swish&&!st.tree&&st.seg&&!st.commit&&st.seg_rows>=0&&seg_size(rows,st.seg_rows)==8&&st.log_rows==8&&ystep&&s.cards==2;
 if(!ok) return orig(q,s,rows,x,w,st,parity,ystep,core_out);
 static bool hello=[](){std::fprintf(stderr,"Q4_CHAIN686 M8 no-tree GDN, single state-row mapping.\n");return true;}();
 return arcg686::core<1,false,8,8,0,8,false>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
}
}

// Local DG2 port: corrected native sqrt for positive norms.
#include "arc_sqrt.hpp"
// Xenithium · the GDN decode core (internal: gdn.cpp instantiates the 4-row segments, gdn_core8.cpp the 8-row ones, both
// at 128 GRF; gdn_core16.cpp the 16-row tree in the 256-GRF library). See gdn.hpp for the semantics and the row protocol.


#include <cmath>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels::arcg650 {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = gdn_bf16;

constexpr int kD = kGdnDim;  // 128
// Value rows of S per work-item (32 items per head).
constexpr int kVR = 4;
constexpr int kOutKSplit = 8;  // out_proj [hidden][val_w]: its k split
// The committed S's store: past L2, through L1 as a stream. Where device memory is compressed (the runtime's default
// on host kernel 7.2.7 at any card count; on 7.0 with one card visible) an L1- and L2-uncached store runs ~4x slower:
// the core at 16 x 1 on one TP4 card, 211 us a layer with both uncached against 58 with this pair (59-60 with either
// on uncompressed memory).
inline constexpr auto kStateStore = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::uncached>};

template <int VR, bool SWISH, int NR, int NP, int ABI, int KM, bool TREE, int VARIANT>
class ArcGdn650;

template <int N>
inline esimd::simd<float, N> round_bf16(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  // Avoid a truncating bf16 conversion for two lanes in the DG2 compiler.
  if constexpr (N == 2 || N == 1) {
    esimd::simd<uint32_t,N> b=v.template bit_cast_view<uint32_t>();
    b=(b+0x7fffu+((b>>16)&1u))&0xffff0000u;
    return b.template bit_cast_view<float>();
  } else return esimd::simd<float, N>(esimd::simd<bf16, N>(v));
}
template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}
inline float rsqrt_ieee(float v) SYCL_ESIMD_FUNCTION {
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), ::arc_dg2::sqrt_norm(esimd::simd<float, 1>(v)))[0];
}

// One work-group per value head of this card; item i owns value rows [i VR, i VR + VR) of S and
// conv channels [i VR, i VR + VR) of the head's q, k and v groups. Latency-bound (3 MB of state
// over 24 work-groups), so every global load is issued up front, before anything depends on
// `accept`: S rows, both steps' projection rows (staged in SLM, picked by accept afterwards),
// windows, conv taps, z, the previous a / b, the scalars; then the a / b dots.
// 1 conv: replayed rows (the previous step's projections) then this step's rows, through
// the channel window; bf16(silu) into SLM; the window after the replayed rows is the
// new committed one (written to win[parity] by its owner: the v group by its head,
// q/k by the first head of each key head).
// 2 gates: a / b of replayed rows from the previous step's log, of new rows from the SLM
// partials (summed in item order, bf16; item 0 logs them); g, beta per row.
// 3 state: per row: decay, delta update, output for new rows; the S after the replayed rows
// is written back (the committed state).
// 4 norm: gated RMSNorm of each new row's o (128 values from SLM), y -> core.
// The compile-time shape:
// NR rows of this step the code is unrolled for (1 or kM): a 1-row step loads and dots one x row, one z row and stages
// one current row instead of four clamped copies.
// NP previous-step rows staged (1 or kM): the host's bound on every accept word (GdnState:accept_max).
// ABI a / b dot iterations known at compile time (hidden / 512; 0 = the runtime loop): every weight and x load first,
// then the FMAs in the loop's order (one memory round trip instead of three).
// The previous step's a / b words come in one 8-lane gather instead of 8 scalar loads.
// commit (GdnState:commit): the step's rows are final (a 1-row step is never speculative), so S and the window are
// committed after the last row and the next step replays nothing (accept 0): one state update per row instead of
// two at 1-row decode.
// TREE (DDTree; records only): the segment's record may carry a draft tree (kSegTree) and the previous step's
// accepted rows as a path mask (kSegPath). The replayed rows are staged from the mask's rows; a current row's conv taps
// are its ancestors' inputs (then the window after the replay), and its state update starts from its parent's state:
// the row before it, or (a branch) the parent's state saved to GdnState:tree_S when its first child started. So row
// j's out / y are what a chain of its ancestors computes, bit for bit (the same expressions on the same values).
// The 4-tap conv is one explicit multiply and three fused multiply-adds (taps oldest first): under the project's fast
// floating point the compiler would otherwise choose the contraction per instance, and the tree instance's chain rows
// would come out of another form than the chain cores'.
template <int VR>
inline esimd::simd<float, VR> conv4(esimd::simd<float, VR * kGdnTaps> wt, const esimd::simd<float, VR> &a, const esimd::simd<float, VR> &b,
                                    const esimd::simd<float, VR> &c, const esimd::simd<float, VR> &u) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, VR> w0 = wt.template select<VR, kGdnTaps>(0), w1 = wt.template select<VR, kGdnTaps>(1), w2 = wt.template select<VR, kGdnTaps>(2),
                               w3 = wt.template select<VR, kGdnTaps>(3);
  esimd::simd<float, VR> r = w0 * a;
  r = esimd::simd<float, VR>(__builtin_elementwise_fma(w1.data(), b.data(), r.data()));
  r = esimd::simd<float, VR>(__builtin_elementwise_fma(w2.data(), c.data(), r.data()));
  return esimd::simd<float, VR>(__builtin_elementwise_fma(w3.data(), u.data(), r.data()));
}

template <int VR, bool SWISH, int NR, int NP, int ABI, int KM, bool TREE = false, int VARIANT=0>
sycl::event core(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                 bf16 *core_out, float *backup) {
  constexpr int kItems = kD / VR;
  // A/B reductions always use 32 items to keep the FMA/reduction order independent of VR.
  static_assert(VR == 1);
  constexpr int kM = KM, kTMax = 2 * KM;  // rows per segment this instance stages (4, or 8)
  constexpr int kAbW = 16;  // k elements per a / b load
  constexpr int kStageF = 0, kConvF = kTMax * 3 * kD, kOF = kM * kD, kAbF = 32 * 2 * kM;
  // TREE: + one saved state of the head (aux bit 48: a tree's only saved row) after the rest. Not
  // in the 16-row instance (its stage and conv rows fill the shared local memory: every saved state goes to tree_S)
  constexpr bool kSaveSlm = false;   // DG2: use tree_S for saved state; the state alone is 64 KiB.
  constexpr int kSaveF = kSaveSlm ? kD * kD : 0;
  constexpr int kSlm = (kStageF + kConvF + kOF + kAbF + kSaveF) * static_cast<int>(sizeof(float));
  constexpr int kConvBase = kStageF, kOBase = kStageF + kConvF, kAbBase = kStageF + kConvF + kOF, kSaveBase = kAbBase + kAbF;  // floats
  const int vh = s.vh(), rep = s.rep(), KW = s.key_w(), VW = s.val_w(), CC = s.conv_ch(), H = s.hidden, ldy = w.qkvz.n, ldab = s.ab_n();
  const float scale = 1.f / std::sqrt(static_cast<float>(s.k_dim)), eps = s.eps;
  // One sequence: host parity, slot 0, the projections are the log (y[parity]). Several: per work-group
  // (value head, segment) the segment's record gives accept / parity / slot; the step's projections
  // come from ystep and the core writes the segment's rows into its slot's log.
  const bool segm = st.seg != nullptr;
  const int sr = segm ? seg_size(rows, st.seg_rows) : rows, nseg = segm ? seg_count(rows, st.seg_rows) : 1;
  float *y0 = st.y[0], *y1 = st.y[1], *ab0 = st.ab[0], *ab1 = st.ab[1];
  bf16 *wn0 = st.win[0], *wn1 = st.win[1];
  const float *yst = segm ? ystep : st.y[parity];
  const size_t sS = st.slot_S, sW = st.slot_win, sY = st.slot_y, sA = st.slot_ab;
  float *S = st.S;
  const int32_t *accept = st.accept, *rec = st.seg;
  const int hpar = parity;
  const bool commit_new = st.commit;
  const int seg_code = st.seg_rows;  // seg_het = unequal segments (records give each one's rows)
  const bf16 *conv = w.conv, *alog = w.a_log, *dtb = w.dt_bias, *nw = w.norm, *wa = w.a, *wb = w.b;
  float *treeS = st.tree_S;
  return q.parallel_for<ArcGdn650<VR, SWISH, NR, NP, ABI, KM, TREE, VARIANT>>(
      sycl::nd_range<2>({static_cast<size_t>(nseg), static_cast<size_t>(vh) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        static_assert(kSlm <= 65536);
        esimd::slm_init<kSlm>();
        // a (segment, value head) grid: the ids come from the launch, not from a division by the run-time head count in every item
        const int sg = static_cast<int>(it.get_group(0)), hv = static_cast<int>(it.get_group(1)), i = static_cast<int>(it.get_local_id(1)), kh = hv / rep;
        auto slm_off = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * sizeof(float)); };
        // the segment: rows [r0, r0 + srows) of the step; its slot's state and logs
        int r0 = sg * sr, srows = rows - r0 < sr ? rows - r0 : sr;
        if (segm && seg_code < 0) seg_span(seg_code, rows, sg, r0, srows);  // unequal segments
        const int32_t *sgr = rec + sg * kSegRec;
        const int acc0 = segm ? sgr[kSegAccept] : accept[0];
        const int par = segm ? (sgr[kSegParity] & 1) : hpar;
        const size_t slot = segm ? static_cast<size_t>(sgr[kSegSlot]) : 0;
        // the tree word and the previous step's accepted-row mask (0 / 0: a chain)
        const uint64_t tw = TREE ? rec_word(sgr, kSegTree, kSegTreeHi) : 0ull, pmask = TREE ? rec_word(sgr, kSegPath, kSegPathHi) : 0ull;
        auto prow = [&](int r) SYCL_ESIMD_FUNCTION { return TREE ? path_row(pmask, r) : r; };
        const float *ycur = yst + static_cast<size_t>(r0) * ldy;
        const float *yprev = (par ? y0 : y1) + slot * sY;
        float *ylog = (par ? y1 : y0) + slot * sY;  // this step's rows, for the sequence's next step
        const float *abprev = (par ? ab0 : ab1) + slot * sA;
        float *abcur = (par ? ab1 : ab0) + slot * sA;
        const bf16 *winR = (par ? wn0 : wn1) + slot * sW;
        bf16 *winW = (par ? wn1 : wn0) + slot * sW;
        // a current row j of the segment (rows past it repeat its last row: finite, never kept)
        auto crow = [&](int j) SYCL_ESIMD_FUNCTION { return static_cast<size_t>(j < srows ? j : srows - 1); };

        // ---- 0: every global load ----
        float *Sp = S + slot * sS + (static_cast<size_t>(hv) * kD + i * VR) * kD;
        esimd::simd<float, VR * kD> Sb;
#pragma unroll
        for (int j = 0; j < VR; ++j) Sb.template select<kD, 1>(j * kD) = esimd::block_load<float, kD>(Sp + j * kD);
        // Each work-item owns a disjoint group of state rows. Preserve
        // exactly the old FP32 bits before applying decay or updating S.
        if(backup){
          float* dst=backup+slot*sS+(static_cast<size_t>(hv)*kD+i*VR)*kD;
#pragma unroll
          for(int j=0;j<VR;++j)
#pragma unroll
            for(int h=0;h<kD;h+=64)
              esimd::block_store<float,64>(dst+j*kD+h,Sb.template select<64,1>(j*kD+h),kStateStore);
        }
        static_assert(KM==8 && VR==1 && TREE && !SWISH && NR==8 && NP==8);
        // Only called for one full segment, eight current rows and at most eight prior rows.
        constexpr int E=8;
        static_assert(VR==1 && kItems*E==kM*kD && kD==128 && kM==8);
        const int er=i/16, ec=(i%16)*E;
        const esimd::simd<float,E> ez=esimd::block_load<float,E>(ycur+crow(er)*ldy+CC+hv*kD+ec);
        const esimd::simd<float,E> ew=esimd::block_load<bf16,E>(nw+ec);
        if (i >= 64 && i < 96) {
            const int aLane=i-64; // same 32 partial sums, no convolution owners
          esimd::simd<float, kAbW> acc[2 * kM];
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) acc[j] = 0.f;
          const bf16 *pwa = wa + static_cast<size_t>(hv) * H, *pwb = wb + static_cast<size_t>(hv) * H;
          if constexpr (ABI > 0) {  // every load first, then the FMAs in the loop's order
            esimd::simd<bf16, ABI * kAbW> la, lb, lx[NR];
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const int k0 = aLane * kAbW + j * 32 * kAbW;
              la.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwa + k0);
              lb.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) lx[r].template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
            }
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const esimd::simd<float, kAbW> va = la.template select<kAbW, 1>(j * kAbW), vb = lb.template select<kAbW, 1>(j * kAbW);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = lx[r].template select<kAbW, 1>(j * kAbW);
                if constexpr (VARIANT>=6) {
                  acc[r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),va.data(),acc[r].data()));
                } else acc[r] = xv * va + acc[r];
                if constexpr (VARIANT>=6) {
                  acc[kM + r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),vb.data(),acc[kM + r].data()));
                } else acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          } else {
#pragma unroll 4
            for (int k0 = aLane * kAbW; k0 < H; k0 += 32 * kAbW) {
              const esimd::simd<float, kAbW> va = esimd::block_load<bf16, kAbW>(pwa + k0), vb = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
                if constexpr (VARIANT>=6) {
                  acc[r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),va.data(),acc[r].data()));
                } else acc[r] = xv * va + acc[r];
                if constexpr (VARIANT>=6) {
                  acc[kM + r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),vb.data(),acc[kM + r].data()));
                } else acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          }
          esimd::simd<float, 2 * kM> part;
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) {
              if constexpr ((VARIANT>=7 && VARIANT<=8) || VARIANT>=12) {
                // Always the same pairwise reduction, descending halves.
                const esimd::simd<float,8> a8=acc[j].template select<8,1>(0);
                const esimd::simd<float,8> b8=acc[j].template select<8,1>(8);
                const esimd::simd<float,8> c8(1.f);
                esimd::simd<float,8> s8(__builtin_elementwise_fma(a8.data(),c8.data(),b8.data()));
                const esimd::simd<float,4> a4=s8.template select<4,1>(0);
                const esimd::simd<float,4> b4=s8.template select<4,1>(4);
                const esimd::simd<float,4> c4(1.f);
                esimd::simd<float,4> s4(__builtin_elementwise_fma(a4.data(),c4.data(),b4.data()));
                const esimd::simd<float,2> a2=s4.template select<2,1>(0);
                const esimd::simd<float,2> b2=s4.template select<2,1>(2);
                const esimd::simd<float,2> c2(1.f);
                esimd::simd<float,2> s2(__builtin_elementwise_fma(a2.data(),c2.data(),b2.data()));
                part[j]=s2[0]+s2[1];
              } else part[j] = esimd::reduce<float>(acc[j], std::plus<>());
            }
          esimd::slm_block_store<float, 2 * kM>(slm_off(kAbBase + aLane * 2 * kM), part);
        }
        const int A = acc0 < 0 ? 0 : (acc0 > kM ? kM : acc0);
        const int T = A + srows;
        const int last = commit_new ? T - 1 : A - 1;  // the row after which S and the window are committed (-1: before any)

        if(i<64){ // each of 64 owners moves two convolution channels
        auto rne16 = [](esimd::simd<float,16> v) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t,16> u=v.bit_cast_view<uint32_t>();
          u=(u+0x7fffu+((u>>16)&1u))&0xffff0000u;
          return esimd::simd<float,16>(u.bit_cast_view<float>());
        };
        const esimd::simd<uint32_t,16> lanes(0,1);
        const esimd::simd<uint32_t,16> offsets=((lanes>>1)*uint32_t(ldy)+(lanes&1u))*4u;
        // Gather the accepted previous path, independently of the next tree.
        esimd::simd<uint32_t,16> replay;
        esimd::simd<uint16_t,16> ancestor[3];
#pragma unroll
        for(int j=0;j<8;++j){
          int source=prow(j);
          replay[2*j]=uint32_t(source*ldy)*4u;
          replay[2*j+1]=uint32_t(source*ldy+1)*4u;
          // [0..2] three committed pairs, [3..10] current verification rows.
          int parent=j;
#pragma unroll
          for(int distance=1;distance<=3;++distance){
            parent=parent>=0?tree_parent(tw,parent):parent-1;
            ancestor[3-distance][2*j]=uint16_t(2*(parent+3));
            ancestor[3-distance][2*j+1]=uint16_t(2*(parent+3)+1);
          }
        }
        const esimd::simd<uint32_t,16> slane=((lanes>>1)*(3u*kD)+(lanes&1u))*4u;
        // Keep slots 0..7 for last step and slots 8..15 for the new rows. No overlap
        // when the previous step is rejected midway. The recurrence skips rejected slots.
#pragma unroll 1
        for (int G=0;G<3;G++) {
          const int c=(G==0?kh*kD:(G==1?KW+kh*kD:2*KW+hv*kD))+2*i;
          const bool owner=G==2||hv%rep==0;
          const esimd::simd<float,16> old=esimd::gather<float,16>(yprev+c,replay);
          const esimd::simd<float,16> cur=esimd::gather<float,16>(ycur+c,offsets);
          const esimd::simd<float,8> w0=esimd::block_load<bf16,8>(conv+c*4);
          esimd::simd<float,16> wf[4];
#pragma unroll
          for(int k=0;k<4;k++){
            wf[k].select<8,2>(0)=w0[k];
            wf[k].select<8,2>(1)=w0[4+k];
          }
          esimd::simd<float, 24> u(0.f);
#pragma unroll
          for(int j=0;j<3;j++) u.select<2,1>(2*j)=esimd::simd<float,2>(esimd::block_load<bf16,2>(winR+j*CC+c,esimd::properties{esimd::alignment<4>}));
#pragma unroll
          for(int block=0;block<2;block++){
            u.select<16,1>(6)=rne16(block ? cur : old);
            esimd::simd<float,16> a=u.select<16,1>(0);
            if(block==1) a=u.iselect(ancestor[0]);
            esimd::simd<float,16> cv=wf[0]*a;
#pragma unroll
            for(int j=1;j<4;j++) {
              a=u.select<16,1>(j*2);
              if(block==1 && j<3)a=u.iselect(ancestor[j]);
              cv=esimd::simd<float,16>(__builtin_elementwise_fma(wf[j].data(),a.data(),cv.data()));
            }
            const esimd::simd<float,16> values=rne16(cv*sigmoid_v<16>(cv));
            const esimd::simd<uint32_t,16> at=slane+slm_off(kConvBase+(block*8*3+G)*kD+2*i);
            esimd::slm_scatter<float,16>(at,values);
            if(block==0) {
              // Elements 2*A through 2*A+5 are the last three committed pairs.
              esimd::simd<float,6> tail=u.select<6,1>(2*A);
              u.select<6,1>(0)=tail;
              if(owner){
#pragma unroll
                for(int j=0;j<3;j++){
                  esimd::simd<float,2> v=tail.select<2,1>(j*2);
                  esimd::block_store<bf16,2>(winW+j*CC+c,esimd::simd<bf16,2>(v),esimd::properties{esimd::alignment<4>});
                }
              }
            }
          }
          if(owner) esimd::scatter<float,16>(ylog+c,offsets,cur);
        }
        }
        esimd::barrier();
        auto slot145 = [&](int t) SYCL_ESIMD_FUNCTION {return t<A?t:kM+t-A;};
        constexpr bool pre = true;
        if (pre) {
          const int nq = T - A;
          auto norm_row = [&](int u) SYCL_ESIMD_FUNCTION {
            const bool isk = u < T;
            const int t = isk ? u : A + (u - T);
            const uint32_t off = slm_off(kConvBase + (slot145(t) * 3 + (isk ? 1 : 0)) * kD);
            const esimd::simd<float, kD> r = esimd::slm_block_load<float, kD>(off);
            const float f = rsqrt_ieee(esimd::reduce<float>(r * r, std::plus<>()) + 1e-6f);
            esimd::slm_block_store<float, kD>(off, isk ? esimd::simd<float, kD>(r * f) : esimd::simd<float, kD>(r * (f * scale)));
          };
          // Item 32 is idle while rows 0..23 normalise q and k.
          // Reuse its idle time to reduce a and b in the original order.
          if(i==32){
        esimd::simd<float, kM> pa, pb;
        {
          esimd::simd<uint32_t, 2 * kM> off;
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            off[r] = static_cast<uint32_t>((prow(r) * ldab + hv) * sizeof(float));
            off[kM + r] = static_cast<uint32_t>((prow(r) * ldab + vh + hv) * sizeof(float));
          }
          esimd::simd<float, 2 * kM> pab = esimd::gather<float, 2 * kM>(abprev, off);
          pa = pab.template select<kM, 1>(0);
          pb = pab.template select<kM, 1>(kM);
        }
        const float al = static_cast<float>(alog[hv]), db = static_cast<float>(dtb[hv]);

        esimd::simd<float, 2 * kM> abn(0.f);  // new rows: a0..a3 | b0..b3 (bf16 values)
#pragma unroll
        for(int p=0;p<32;p+=4) {
                auto part4=esimd::slm_block_load<float,8*kM>(slm_off(kAbBase+p*2*kM));
                #pragma unroll
                for(int j=0;j<4;++j){
                  if constexpr((VARIANT>=7 && VARIANT<=8) || VARIANT>=12) {
                    const esimd::simd<float,2*kM> t842=part4.template select<2*kM,1>(j*2*kM);
                    const esimd::simd<float,2*kM> id842(1.f);
                    abn=esimd::simd<float,2*kM>(__builtin_elementwise_fma(t842.data(),id842.data(),abn.data()));
                  } else abn+=part4.template select<2*kM,1>(j*2*kM);
                }
            }
        if constexpr (VARIANT>=6) {
            esimd::simd<uint32_t,2*kM> bits=abn.template bit_cast_view<uint32_t>();
            bits=(bits+0x7fffu+((bits>>16)&1u))&0xffff0000u;
            abn=bits.template bit_cast_view<float>();
          } else abn = round_bf16<2 * kM>(abn);
                    // Lanes [0,8) for replay, [8,16) for verification. The unconsumed suffix is ignored.
            static_assert(kM==8 && kTMax==2*kM);
            esimd::simd<float,kTMax> av,bv;
            av.template select<kM,1>(0)=pa;
            bv.template select<kM,1>(0)=pb;
            av.template select<kM,1>(kM)=abn.template select<kM,1>(0);
            bv.template select<kM,1>(kM)=abn.template select<kM,1>(kM);
const esimd::simd<float, kTMax> xx = av + db;
        esimd::simd<float, kTMax> sp = esimd::log(esimd::simd<float, kTMax>(1.f) + esimd::exp(xx));
        sp.merge(xx, xx > 20.f);
        const float ea = esimd::exp(esimd::simd<float, 1>(al))[0];
        const esimd::simd<float, kTMax> decay = esimd::exp(sp * (-ea));
        const esimd::simd<float, kTMax> beta = sigmoid_v<kTMax>(bv);


            static_assert(2*kTMax<=kAbF);
            esimd::slm_block_store<float,kTMax>(slm_off(kAbBase),decay);
            esimd::slm_block_store<float,kTMax>(slm_off(kAbBase+kTMax),beta);

#pragma unroll
          for (int r = 0; r < kM; ++r) {
            abcur[static_cast<size_t>(r) * ldab + hv] = abn[r];
            abcur[static_cast<size_t>(r) * ldab + vh + hv] = abn[kM + r];
          }
        }
          if constexpr (2 * kTMax <= kItems) {  // one row per item
            if (i < T + nq) norm_row(i);
          } else {  // the 16-row instance's up to 64 rows, two per item
            for (int u = i; u < T + nq; u += kItems) norm_row(u);
          }
          esimd::barrier();
        }

        // Uniform work-group operation. Producer's stores precede the original barrier.
        const esimd::simd<float,kTMax> decay=esimd::slm_block_load<float,kTMax>(slm_off(kAbBase));
        const esimd::simd<float,kTMax> beta=esimd::slm_block_load<float,kTMax>(slm_off(kAbBase+kTMax));
        // ---- 3: state ----
        // TREE: row j's saved state (a branch row: a later row is its child) in tree_S, per (step row, head)
        auto tree_slot = [&](int j) SYCL_ESIMD_FUNCTION { return treeS + ((static_cast<size_t>(r0 + j) * vh + hv) * kD + i * VR) * kD; };
        const uint64_t aux = TREE ? rec_word(sgr, kSegTreeAux, kSegTreeAux2) : 0ull;  // side / save / restore rows (rows.hpp)
        esimd::simd<float, TREE ? VR * kD : 16> Shold;  // the holder's state around a side leaf
        const bool save_reg = kSaveSlm && ((aux >> 48) & 1u);  // a tree's only saved state: in SLM (kSaveBase)
        if constexpr (VARIANT==1 || VARIANT==3 || VARIANT==4 || VARIANT==8 || VARIANT==10 || VARIANT==12 || VARIANT==14) {
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
          bool side = false;  // a side leaf (its update in temporaries: the holder's state stays)
          if constexpr (TREE) {
            if (t >= A) {
              const int j = t - A;
              if ((aux >> (32 + j)) & 1u) {  // the parent's saved state back
                if (save_reg) {
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::slm_block_load<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD));
                } else {
                  const float *src = tree_slot(tree_parent(tw, j));
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::block_load<float, kD>(src + jj * kD);
                }
              }
              side = (aux >> j) & 1u;
            }
          }
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + (slot145(t) * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + (slot145(t) * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<4>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[slot145(t)], bt = beta[slot145(t)];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          if constexpr (TREE) {
            if (side) Shold = Sb;
          }
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
          if (t >= A) {
            const esimd::simd<float, kD> qr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + (slot145(t) * 3 + 0) * kD));
            esimd::simd<float, kD> qn = qr;  // normalised and scaled in 1b
            if (!pre) qn = qr * (rsqrt_ieee(esimd::reduce<float>(qr * qr, std::plus<>()) + 1e-6f) * scale);
            esimd::simd<float, VR> ov;
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
              ov[j] = esimd::reduce<float>(row * qn, std::plus<>());
            }
            esimd::slm_block_store<float, VR>(slm_off(kOBase + (t - A) * kD + i * VR), round_bf16<VR>(ov),esimd::properties{esimd::alignment<4>});
          }
          if (t == last) {
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              // the committed S bypasses L2 (LSC hint stores take <= 64 elements): nothing reads it before the next
              // step, and the 1.5 MB per layer does not drain through L2 into the next GEMM's weight stream. Same bits.
#pragma unroll
              for (int h = 0; h < kD; h += 64)
                esimd::block_store<float, 64>(Sp + j * kD + h, Sb.template select<64, 1>(j * kD + h), kStateStore);
            }
          }
          if constexpr (TREE) {
            if (side) Sb = Shold;
          }
          if constexpr (TREE) {
            if (t >= A && ((aux >> (16 + t - A)) & 1u)) {  // a later in-place row's parent: its state for it
              const int j = t - A;
              if (save_reg) {
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::slm_block_store<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD), Sb.template select<kD, 1>(jj * kD));
              } else {
                float *dst = tree_slot(j);
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::block_store<float, kD>(dst + jj * kD, Sb.template select<kD, 1>(jj * kD));
              }
            }
          }
        }
        } else {
        // A is the count of previously committed rows to replay.
        // This specialization is called only with !commit_new.
        // Replay has no Q, no parent restore, and no speculative saves.
#pragma unroll 1
        for(int t=0;t<A;++t){
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + (t * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + (t * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<4>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[t], bt = beta[t];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            if constexpr (VARIANT==2) {
              const esimd::simd<float,kD> delta842(d);
              Sb.template select<kD, 1>(j * kD) = esimd::simd<float,kD>(
                  __builtin_elementwise_fma(kn.data(),delta842.data(),row.data()));
            } else Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
        }
          if(A>0) {
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              // the committed S bypasses L2 (LSC hint stores take <= 64 elements): nothing reads it before the next
              // step, and the 1.5 MB per layer does not drain through L2 into the next GEMM's weight stream. Same bits.
#pragma unroll
              for (int h = 0; h < kD; h += 64)
                esimd::block_store<float, 64>(Sp + j * kD + h, Sb.template select<64, 1>(j * kD + h), kStateStore);
            }
          }
        for(int row280=0;row280<srows;row280++) {
          const int t=A+row280;
          bool side = false;  // a side leaf (its update in temporaries: the holder's state stays)
          if constexpr (TREE) {
            {
              const int j = t - A;
              if ((aux >> (32 + j)) & 1u) {  // the parent's saved state back
                if (save_reg) {
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::slm_block_load<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD));
                } else {
                  const float *src = tree_slot(tree_parent(tw, j));
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::block_load<float, kD>(src + jj * kD);
                }
              }
              side = (aux >> j) & 1u;
            }
          }
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + ((kM+row280) * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + ((kM+row280) * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<4>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[kM+row280], bt = beta[kM+row280];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          if constexpr (TREE) {
            if (side) Shold = Sb;
          }
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            if constexpr (VARIANT==2) {
              const esimd::simd<float,kD> delta842(d);
              Sb.template select<kD, 1>(j * kD) = esimd::simd<float,kD>(
                  __builtin_elementwise_fma(kn.data(),delta842.data(),row.data()));
            } else Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
          {
            const esimd::simd<float, kD> qr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + ((kM+row280) * 3 + 0) * kD));
            esimd::simd<float, kD> qn = qr;  // normalised and scaled in 1b
            if (!pre) qn = qr * (rsqrt_ieee(esimd::reduce<float>(qr * qr, std::plus<>()) + 1e-6f) * scale);
            esimd::simd<float, VR> ov;
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
              ov[j] = esimd::reduce<float>(row * qn, std::plus<>());
            }
            esimd::slm_block_store<float, VR>(slm_off(kOBase + (t - A) * kD + i * VR), round_bf16<VR>(ov),esimd::properties{esimd::alignment<4>});
          }
          if constexpr (TREE) {
            if (side) Sb = Shold;
          }
          if constexpr (TREE) {
            if (((aux >> (16 + t - A)) & 1u)) {  // a later in-place row's parent: its state for it
              const int j = t - A;
              if (save_reg) {
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::slm_block_store<float, kD>(slm_off(kSaveBase + (i * VR + jj) * kD), Sb.template select<kD, 1>(jj * kD));
              } else {
                float *dst = tree_slot(j);
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::block_store<float, kD>(dst + jj * kD, Sb.template select<kD, 1>(jj * kD));
              }
            }
          }
        }
        }
        esimd::barrier();
        // One full reduction per output row instead of 64 identical copies.
        if(i<kM) {
          const auto o=esimd::slm_block_load<float,kD>(slm_off(kOBase+i*kD));
          const float rr=rsqrt_ieee(esimd::reduce<float>(o*o,std::plus<>())/static_cast<float>(kD)+eps);
          esimd::slm_block_store<float,1>(slm_off(kAbBase+i),esimd::simd<float,1>(rr),esimd::properties{esimd::alignment<4>});
        }
        esimd::barrier();
        const float rr=esimd::slm_block_load<float,1>(slm_off(kAbBase+er),esimd::properties{esimd::alignment<4>})[0];
        const esimd::simd<float,E> om=esimd::slm_block_load<float,E>(slm_off(kOBase+er*kD+ec));
        if(er<srows){
            esimd::simd<bf16,E> result;
            if constexpr ((VARIANT>=3 && VARIANT<=5) || VARIANT>=9) {
                const auto gate842=sigmoid_v<E>(round_bf16<E>(ez));
                const auto y842=esimd::simd<float,E>(om*rr*ew*gate842);
                result=esimd::simd<bf16,E>(round_bf16<E>(y842));
            } else {
            #pragma unroll
            for(int j=0;j<E;j++){
                const esimd::simd<float,1> one{float(ez[j])};
                const esimd::simd<float,1> w1{float(ew[j])};
                const esimd::simd<float,1> o1{float(om[j])};
                const auto gate=sigmoid_v<1>(round_bf16<1>(one));
                const esimd::simd<float,1> y=o1*rr*w1*gate;
                result[j]=bf16(float(round_bf16<1>(y)[0]));
            }
            }
            esimd::block_store<bf16,E>(core_out+static_cast<size_t>(r0+er)*VW+hv*kD+ec,result);
        }
        // ---- 5: several sequences: this step's q | k | v rows into the slot's log (from the SLM stage;
        // last, so no store waits on a load) ----
      });
}
template<int Mode>class ArcGdnLive;
template<int Mode,int VARIANT=6,int VR=1,bool SWISH=false,int NR=8,int NP=8,int ABI=0,int KM=8,bool TREE=true>
sycl::event live(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                 bf16 *core_out, float *backup) {
  static_assert(VARIANT==6 && KM==8 && VR==1 && TREE && !SWISH && NR==8 && NP==8);
  if(rows!=8||s.vh()!=16||s.rep()!=2||s.val_w()!=2048||s.hidden!=2048||s.key_w()!=1024||
     s.cards!=2||!st.seg||st.commit||!st.tree||!st.tree_S||st.log_rows!=8||st.seg_rows<0||
     seg_size(rows,st.seg_rows)!=8||!ystep||!core_out||s.swish||w.qkvz.n!=6144||!backup||!q.is_in_order())
      throw std::invalid_argument("GDN live requires the standard backed-up DG2 decode shape");
  constexpr int kItems = kD / VR;
  // A/B reductions always use 32 items to keep the FMA/reduction order independent of VR.
  static_assert(VR == 1);
  constexpr int kM = KM, kTMax = 2 * KM;  // rows per segment this instance stages (4, or 8)
  constexpr int kAbW = 16;  // k elements per a / b load
  constexpr int kStageF = 0, kConvF = kTMax * 3 * kD, kOF = kM * kD, kAbF = 32 * 2 * kM;
  // TREE: + one saved state of the head (aux bit 48: a tree's only saved row) after the rest. Not
  // in the 16-row instance (its stage and conv rows fill the shared local memory: every saved state goes to tree_S)
  constexpr bool kSaveSlm = false;   // DG2: use tree_S for saved state; the state alone is 64 KiB.
  constexpr int kSaveF = kSaveSlm ? kD * kD : 0;
  constexpr int kSlm = (kStageF + kConvF + kOF + kAbF + kSaveF) * static_cast<int>(sizeof(float));
  constexpr int kConvBase = kStageF, kOBase = kStageF + kConvF, kAbBase = kStageF + kConvF + kOF, kSaveBase = kAbBase + kAbF;  // floats
  const int vh = s.vh(), rep = s.rep(), KW = s.key_w(), VW = s.val_w(), CC = s.conv_ch(), H = s.hidden, ldy = w.qkvz.n, ldab = s.ab_n();
  const float scale = 1.f / std::sqrt(static_cast<float>(s.k_dim)), eps = s.eps;
  // One sequence: host parity, slot 0, the projections are the log (y[parity]). Several: per work-group
  // (value head, segment) the segment's record gives accept / parity / slot; the step's projections
  // come from ystep and the core writes the segment's rows into its slot's log.
  const bool segm = st.seg != nullptr;
  const int sr = segm ? seg_size(rows, st.seg_rows) : rows, nseg = segm ? seg_count(rows, st.seg_rows) : 1;
  float *y0 = st.y[0], *y1 = st.y[1], *ab0 = st.ab[0], *ab1 = st.ab[1];
  bf16 *wn0 = st.win[0], *wn1 = st.win[1];
  const float *yst = segm ? ystep : st.y[parity];
  const size_t sS = st.slot_S, sW = st.slot_win, sY = st.slot_y, sA = st.slot_ab;
  float *S = st.S;
  const int32_t *accept = st.accept, *rec = st.seg;
  const int hpar = parity;
  const bool commit_new = st.commit;
  const int seg_code = st.seg_rows;  // seg_het = unequal segments (records give each one's rows)
  const bf16 *conv = w.conv, *alog = w.a_log, *dtb = w.dt_bias, *nw = w.norm, *wa = w.a, *wb = w.b;
  float *treeS = st.tree_S;
  return q.parallel_for<ArcGdnLive<Mode>>(
      sycl::nd_range<2>({static_cast<size_t>(nseg), static_cast<size_t>(vh) * kItems}, {1, kItems}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        static_assert(kSlm <= 65536);
        esimd::slm_init<kSlm>();
        // a (segment, value head) grid: the ids come from the launch, not from a division by the run-time head count in every item
        const int sg = static_cast<int>(it.get_group(0)), hv = static_cast<int>(it.get_group(1)), i = static_cast<int>(it.get_local_id(1)), kh = hv / rep;
        auto slm_off = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * sizeof(float)); };
        // the segment: rows [r0, r0 + srows) of the step; its slot's state and logs
        int r0 = sg * sr, srows = rows - r0 < sr ? rows - r0 : sr;
        if (segm && seg_code < 0) seg_span(seg_code, rows, sg, r0, srows);  // unequal segments
        const int32_t *sgr = rec + sg * kSegRec;
        const int acc0 = segm ? sgr[kSegAccept] : accept[0];
        const int par = segm ? (sgr[kSegParity] & 1) : hpar;
        const size_t slot = segm ? static_cast<size_t>(sgr[kSegSlot]) : 0;
        // the tree word and the previous step's accepted-row mask (0 / 0: a chain)
        const uint64_t tw = TREE ? rec_word(sgr, kSegTree, kSegTreeHi) : 0ull, pmask = TREE ? rec_word(sgr, kSegPath, kSegPathHi) : 0ull;
        auto prow = [&](int r) SYCL_ESIMD_FUNCTION { return TREE ? path_row(pmask, r) : r; };
        const float *ycur = yst + static_cast<size_t>(r0) * ldy;
        const float *yprev = (par ? y0 : y1) + slot * sY;
        float *ylog = (par ? y1 : y0) + slot * sY;  // this step's rows, for the sequence's next step
        const float *abprev = (par ? ab0 : ab1) + slot * sA;
        float *abcur = (par ? ab1 : ab0) + slot * sA;
        const bf16 *winR = (par ? wn0 : wn1) + slot * sW;
        bf16 *winW = (par ? wn1 : wn0) + slot * sW;
        // a current row j of the segment (rows past it repeat its last row: finite, never kept)
        auto crow = [&](int j) SYCL_ESIMD_FUNCTION { return static_cast<size_t>(j < srows ? j : srows - 1); };

        // ---- 0: every global load ----
        float *Sp = S + slot * sS + (static_cast<size_t>(hv) * kD + i * VR) * kD;
        esimd::simd<float, VR * kD> Sb;
        auto state_load=[&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int j = 0; j < VR; ++j) Sb.template select<kD, 1>(j * kD) = esimd::block_load<float, kD>(Sp + j * kD);
        // Each work-item owns a disjoint group of state rows. Preserve
        // exactly the old FP32 bits before applying decay or updating S.
        if(backup){
          float* dst=backup+slot*sS+(static_cast<size_t>(hv)*kD+i*VR)*kD;
#pragma unroll
          for(int j=0;j<VR;++j)
#pragma unroll
            for(int h=0;h<kD;h+=64)
              esimd::block_store<float,64>(dst+j*kD+h,Sb.template select<64,1>(j*kD+h),kStateStore);
        }
        };
        if constexpr((Mode&1)==0 && (Mode&32)==0)state_load();
        static_assert(KM==8 && VR==1 && TREE && !SWISH && NR==8 && NP==8);
        // Only called for one full segment, eight current rows and at most eight prior rows.
        constexpr int E=8;
        static_assert(VR==1 && kItems*E==kM*kD && kD==128 && kM==8);
        const int er=i/16, ec=(i%16)*E;
        const esimd::simd<float,E> ez=esimd::block_load<float,E>(ycur+crow(er)*ldy+CC+hv*kD+ec);
        const esimd::simd<float,E> ew=esimd::block_load<bf16,E>(nw+ec);
        auto rne842=[](esimd::simd<float,E> x) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t,E> v=x.template bit_cast_view<uint32_t>();
          v=(v+0x7fffu+((v>>16)&1u))&0xffff0000u;
          return esimd::simd<float,E>(v.template bit_cast_view<float>());
        };
        esimd::simd<float,E> zgate;
        if constexpr((Mode&16)!=0) zgate=sigmoid_v<E>(rne842(ez));
        if (i >= 64 && i < 96) {
            const int aLane=i-64; // same 32 partial sums, no convolution owners
          esimd::simd<float, kAbW> acc[2 * kM];
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) acc[j] = 0.f;
          const bf16 *pwa = wa + static_cast<size_t>(hv) * H, *pwb = wb + static_cast<size_t>(hv) * H;
          if constexpr (ABI > 0) {  // every load first, then the FMAs in the loop's order
            esimd::simd<bf16, ABI * kAbW> la, lb, lx[NR];
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const int k0 = aLane * kAbW + j * 32 * kAbW;
              la.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwa + k0);
              lb.template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) lx[r].template select<kAbW, 1>(j * kAbW) = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
            }
#pragma unroll
            for (int j = 0; j < ABI; ++j) {
              const esimd::simd<float, kAbW> va = la.template select<kAbW, 1>(j * kAbW), vb = lb.template select<kAbW, 1>(j * kAbW);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = lx[r].template select<kAbW, 1>(j * kAbW);
                if constexpr (VARIANT>=6) {
                  acc[r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),va.data(),acc[r].data()));
                } else acc[r] = xv * va + acc[r];
                if constexpr (VARIANT>=6) {
                  acc[kM + r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),vb.data(),acc[kM + r].data()));
                } else acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          } else {
#pragma unroll 4
            for (int k0 = aLane * kAbW; k0 < H; k0 += 32 * kAbW) {
              const esimd::simd<float, kAbW> va = esimd::block_load<bf16, kAbW>(pwa + k0), vb = esimd::block_load<bf16, kAbW>(pwb + k0);
#pragma unroll
              for (int r = 0; r < NR; ++r) {
                const esimd::simd<float, kAbW> xv = esimd::block_load<bf16, kAbW>(x + (r0 + crow(r)) * H + k0);
                if constexpr (VARIANT>=6) {
                  acc[r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),va.data(),acc[r].data()));
                } else acc[r] = xv * va + acc[r];
                if constexpr (VARIANT>=6) {
                  acc[kM + r] = esimd::simd<float,kAbW>(__builtin_elementwise_fma(xv.data(),vb.data(),acc[kM + r].data()));
                } else acc[kM + r] = xv * vb + acc[kM + r];
              }
            }
          }
          esimd::simd<float, 2 * kM> part;
#pragma unroll
          for (int j = 0; j < 2 * kM; ++j) {
              if constexpr ((VARIANT>=7 && VARIANT<=8) || VARIANT>=12) {
                // Always the same pairwise reduction, descending halves.
                const esimd::simd<float,8> a8=acc[j].template select<8,1>(0);
                const esimd::simd<float,8> b8=acc[j].template select<8,1>(8);
                const esimd::simd<float,8> c8(1.f);
                esimd::simd<float,8> s8(__builtin_elementwise_fma(a8.data(),c8.data(),b8.data()));
                const esimd::simd<float,4> a4=s8.template select<4,1>(0);
                const esimd::simd<float,4> b4=s8.template select<4,1>(4);
                const esimd::simd<float,4> c4(1.f);
                esimd::simd<float,4> s4(__builtin_elementwise_fma(a4.data(),c4.data(),b4.data()));
                const esimd::simd<float,2> a2=s4.template select<2,1>(0);
                const esimd::simd<float,2> b2=s4.template select<2,1>(2);
                const esimd::simd<float,2> c2(1.f);
                esimd::simd<float,2> s2(__builtin_elementwise_fma(a2.data(),c2.data(),b2.data()));
                part[j]=s2[0]+s2[1];
              } else part[j] = esimd::reduce<float>(acc[j], std::plus<>());
            }
          esimd::slm_block_store<float, 2 * kM>(slm_off(kAbBase + aLane * 2 * kM), part);
        }
        const int A = acc0 < 0 ? 0 : (acc0 > kM ? kM : acc0);
        const int T = A + srows;
        const int last = commit_new ? T - 1 : A - 1;  // the row after which S and the window are committed (-1: before any)

        if(i<64){ // each of 64 owners moves two convolution channels
        auto rne16 = [](esimd::simd<float,16> v) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t,16> u=v.bit_cast_view<uint32_t>();
          u=(u+0x7fffu+((u>>16)&1u))&0xffff0000u;
          return esimd::simd<float,16>(u.bit_cast_view<float>());
        };
        const esimd::simd<uint32_t,16> lanes(0,1);
        const esimd::simd<uint32_t,16> offsets=((lanes>>1)*uint32_t(ldy)+(lanes&1u))*4u;
        // Gather the accepted previous path, independently of the next tree.
        esimd::simd<uint32_t,16> replay;
        esimd::simd<uint16_t,16> ancestor[3];
#pragma unroll
        for(int j=0;j<8;++j){
          int source=prow(j);
          replay[2*j]=uint32_t(source*ldy)*4u;
          replay[2*j+1]=uint32_t(source*ldy+1)*4u;
          // [0..2] three committed pairs, [3..10] current verification rows.
          int parent=j;
#pragma unroll
          for(int distance=1;distance<=3;++distance){
            parent=parent>=0?tree_parent(tw,parent):parent-1;
            ancestor[3-distance][2*j]=uint16_t(2*(parent+3));
            ancestor[3-distance][2*j+1]=uint16_t(2*(parent+3)+1);
          }
        }
        const esimd::simd<uint32_t,16> slane=((lanes>>1)*(3u*kD)+(lanes&1u))*4u;
        // Keep slots 0..7 for last step and slots 8..15 for the new rows. No overlap
        // when the previous step is rejected midway. The recurrence skips rejected slots.
#pragma unroll 1
        for (int G=0;G<3;G++) {
          const int c=(G==0?kh*kD:(G==1?KW+kh*kD:2*KW+hv*kD))+2*i;
          const bool owner=G==2||hv%rep==0;
          const esimd::simd<float,16> old=esimd::gather<float,16>(yprev+c,replay);
          const esimd::simd<float,16> cur=esimd::gather<float,16>(ycur+c,offsets);
          const esimd::simd<float,8> w0=esimd::block_load<bf16,8>(conv+c*4);
          esimd::simd<float,16> wf[4];
#pragma unroll
          for(int k=0;k<4;k++){
            wf[k].select<8,2>(0)=w0[k];
            wf[k].select<8,2>(1)=w0[4+k];
          }
          esimd::simd<float, 24> u(0.f);
#pragma unroll
          for(int j=0;j<3;j++) u.select<2,1>(2*j)=esimd::simd<float,2>(esimd::block_load<bf16,2>(winR+j*CC+c,esimd::properties{esimd::alignment<4>}));
#pragma unroll
          for(int block=0;block<2;block++){
            u.select<16,1>(6)=rne16(block ? cur : old);
            esimd::simd<float,16> a=u.select<16,1>(0);
            if(block==1) a=u.iselect(ancestor[0]);
            esimd::simd<float,16> cv=wf[0]*a;
#pragma unroll
            for(int j=1;j<4;j++) {
              a=u.select<16,1>(j*2);
              if(block==1 && j<3)a=u.iselect(ancestor[j]);
              cv=esimd::simd<float,16>(__builtin_elementwise_fma(wf[j].data(),a.data(),cv.data()));
            }
            const esimd::simd<float,16> values=rne16(cv*sigmoid_v<16>(cv));
            const esimd::simd<uint32_t,16> at=slane+slm_off(kConvBase+(block*8*3+G)*kD+2*i);
            esimd::slm_scatter<float,16>(at,values);
            if(block==0) {
              // Elements 2*A through 2*A+5 are the last three committed pairs.
              esimd::simd<float,6> tail=u.select<6,1>(2*A);
              u.select<6,1>(0)=tail;
              if(owner){
#pragma unroll
                for(int j=0;j<3;j++){
                  esimd::simd<float,2> v=tail.select<2,1>(j*2);
                  esimd::block_store<bf16,2>(winW+j*CC+c,esimd::simd<bf16,2>(v),esimd::properties{esimd::alignment<4>});
                }
              }
            }
          }
          if(owner) esimd::scatter<float,16>(ylog+c,offsets,cur);
        }
        }
        esimd::barrier();
        auto slot145 = [&](int t) SYCL_ESIMD_FUNCTION {return t<A?t:kM+t-A;};
        if constexpr((Mode&1)!=0)state_load();
        constexpr bool pre = true;
        if (pre) {
          const int nq = T - A;
          auto norm_row = [&](int u) SYCL_ESIMD_FUNCTION {
            const bool isk = u < T;
            const int t = isk ? u : A + (u - T);
            const uint32_t off = slm_off(kConvBase + (slot145(t) * 3 + (isk ? 1 : 0)) * kD);
            const esimd::simd<float, kD> r = esimd::slm_block_load<float, kD>(off);
            const float f = rsqrt_ieee(esimd::reduce<float>(r * r, std::plus<>()) + 1e-6f);
            esimd::slm_block_store<float, kD>(off, isk ? esimd::simd<float, kD>(r * f) : esimd::simd<float, kD>(r * (f * scale)));
          };
          // Item 32 is idle while rows 0..23 normalise q and k.
          // Reuse its idle time to reduce a and b in the original order.
          if(i==32){
        esimd::simd<float, kM> pa, pb;
        {
          esimd::simd<uint32_t, 2 * kM> off;
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            off[r] = static_cast<uint32_t>((prow(r) * ldab + hv) * sizeof(float));
            off[kM + r] = static_cast<uint32_t>((prow(r) * ldab + vh + hv) * sizeof(float));
          }
          esimd::simd<float, 2 * kM> pab = esimd::gather<float, 2 * kM>(abprev, off);
          pa = pab.template select<kM, 1>(0);
          pb = pab.template select<kM, 1>(kM);
        }
        const float al = static_cast<float>(alog[hv]), db = static_cast<float>(dtb[hv]);

        esimd::simd<float, 2 * kM> abn(0.f);  // new rows: a0..a3 | b0..b3 (bf16 values)
#pragma unroll
        for(int p=0;p<32;p+=4) {
                auto part4=esimd::slm_block_load<float,8*kM>(slm_off(kAbBase+p*2*kM));
                #pragma unroll
                for(int j=0;j<4;++j){
                  if constexpr((VARIANT>=7 && VARIANT<=8) || VARIANT>=12) {
                    const esimd::simd<float,2*kM> t842=part4.template select<2*kM,1>(j*2*kM);
                    const esimd::simd<float,2*kM> id842(1.f);
                    abn=esimd::simd<float,2*kM>(__builtin_elementwise_fma(t842.data(),id842.data(),abn.data()));
                  } else abn+=part4.template select<2*kM,1>(j*2*kM);
                }
            }
        if constexpr (VARIANT>=6) {
            esimd::simd<uint32_t,2*kM> bits=abn.template bit_cast_view<uint32_t>();
            bits=(bits+0x7fffu+((bits>>16)&1u))&0xffff0000u;
            abn=bits.template bit_cast_view<float>();
          } else abn = round_bf16<2 * kM>(abn);
                    // Lanes [0,8) for replay, [8,16) for verification. The unconsumed suffix is ignored.
            static_assert(kM==8 && kTMax==2*kM);
            esimd::simd<float,kTMax> av,bv;
            av.template select<kM,1>(0)=pa;
            bv.template select<kM,1>(0)=pb;
            av.template select<kM,1>(kM)=abn.template select<kM,1>(0);
            bv.template select<kM,1>(kM)=abn.template select<kM,1>(kM);
const esimd::simd<float, kTMax> xx = av + db;
        esimd::simd<float, kTMax> sp = esimd::log(esimd::simd<float, kTMax>(1.f) + esimd::exp(xx));
        sp.merge(xx, xx > 20.f);
        const float ea = esimd::exp(esimd::simd<float, 1>(al))[0];
        const esimd::simd<float, kTMax> decay = esimd::exp(sp * (-ea));
        const esimd::simd<float, kTMax> beta = sigmoid_v<kTMax>(bv);


            static_assert(2*kTMax<=kAbF);
            esimd::slm_block_store<float,kTMax>(slm_off(kAbBase),decay);
            esimd::slm_block_store<float,kTMax>(slm_off(kAbBase+kTMax),beta);

#pragma unroll
          for (int r = 0; r < kM; ++r) {
            abcur[static_cast<size_t>(r) * ldab + hv] = abn[r];
            abcur[static_cast<size_t>(r) * ldab + vh + hv] = abn[kM + r];
          }
        }
          if constexpr (2 * kTMax <= kItems) {  // one row per item
            if (i < T + nq) norm_row(i);
          } else {  // the 16-row instance's up to 64 rows, two per item
            for (int u = i; u < T + nq; u += kItems) norm_row(u);
          }
          esimd::barrier();
        }

        // Uniform work-group operation. Producer's stores precede the original barrier.
        const esimd::simd<float,kTMax> decay=esimd::slm_block_load<float,kTMax>(slm_off(kAbBase));
        const esimd::simd<float,kTMax> beta=esimd::slm_block_load<float,kTMax>(slm_off(kAbBase+kTMax));
        if constexpr((Mode&1)==0 && (Mode&32)!=0)state_load();
        // ---- 3: state ----
        // TREE: row j's saved state (a branch row: a later row is its child) in tree_S, per (step row, head)
        auto tree_slot = [&](int j) SYCL_ESIMD_FUNCTION { return treeS + ((static_cast<size_t>(r0 + j) * vh + hv) * kD + i * VR) * kD; };
        const uint64_t aux = TREE ? rec_word(sgr, kSegTreeAux, kSegTreeAux2) : 0ull;  // side / save / restore rows (rows.hpp)
        esimd::simd<float, TREE ? VR * kD : 16> Shold;  // the holder's state around a side leaf
        esimd::simd<float,kD> single;
        const bool save_reg = ((Mode&2)!=0) && ((aux >> 48) & 1u);  // a tree's only saved state: in SLM (kSaveBase)
        {
        // A is the count of previously committed rows to replay.
        // This specialization is called only with !commit_new.
        // Replay has no Q, no parent restore, and no speculative saves.
#pragma unroll 1
        for(int t=0;t<A;++t){
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + (t * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + (t * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<4>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[t], bt = beta[t];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            if constexpr (VARIANT==2) {
              const esimd::simd<float,kD> delta842(d);
              Sb.template select<kD, 1>(j * kD) = esimd::simd<float,kD>(
                  __builtin_elementwise_fma(kn.data(),delta842.data(),row.data()));
            } else Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
        }
          if(A>0) {
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              // the committed S bypasses L2 (LSC hint stores take <= 64 elements): nothing reads it before the next
              // step, and the 1.5 MB per layer does not drain through L2 into the next GEMM's weight stream. Same bits.
#pragma unroll
              for (int h = 0; h < kD; h += 64)
                esimd::block_store<float, 64>(Sp + j * kD + h, Sb.template select<64, 1>(j * kD + h), kStateStore);
            }
          }
        for(int row280=0;row280<srows;row280++) {
          const int t=A+row280;
          bool side = false;  // a side leaf (its update in temporaries: the holder's state stays)
          if constexpr (TREE) {
            {
              const int j = t - A;
              if ((aux >> (32 + j)) & 1u) {  // the parent's saved state back
                if (save_reg) { Sb=single; } else {
                  const float *src = tree_slot(tree_parent(tw, j));
#pragma unroll
                  for (int jj = 0; jj < VR; ++jj) Sb.template select<kD, 1>(jj * kD) = esimd::block_load<float, kD>(src + jj * kD);
                }
              }
              side = (aux >> j) & 1u;
            }
          }
          const esimd::simd<float, kD> kr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + ((kM+row280) * 3 + 1) * kD));
          const esimd::simd<float, VR> vv = esimd::slm_block_load<float, VR>(slm_off(kConvBase + ((kM+row280) * 3 + 2) * kD + i * VR),esimd::properties{esimd::alignment<4>});
          esimd::simd<float, kD> kn = kr;  // normalised in 1b
          if (!pre) kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + 1e-6f);
          const float dc = decay[kM+row280], bt = beta[kM+row280];
          // a side leaf runs the in-place code below (the same instructions: the loop is not unrolled, so its bits are the
          // chain's; a separate expression of the same math rounded differently under fast math) and puts the holder back
          if constexpr((Mode&8)!=0) {
            esimd::simd<float,kD> next842=Sb;
          next842 *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = next842.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            if constexpr (VARIANT==2) {
              const esimd::simd<float,kD> delta842(d);
              next842.template select<kD, 1>(j * kD) = esimd::simd<float,kD>(
                  __builtin_elementwise_fma(kn.data(),delta842.data(),row.data()));
            } else next842.template select<kD, 1>(j * kD) = kn * d + row;
          }
          {
            const esimd::simd<float, kD> qr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + ((kM+row280) * 3 + 0) * kD));
            esimd::simd<float, kD> qn = qr;  // normalised and scaled in 1b
            if (!pre) qn = qr * (rsqrt_ieee(esimd::reduce<float>(qr * qr, std::plus<>()) + 1e-6f) * scale);
            esimd::simd<float, VR> ov;
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              esimd::simd<float, kD> row = next842.template select<kD, 1>(j * kD);
              ov[j] = esimd::reduce<float>(row * qn, std::plus<>());
            }
            esimd::slm_block_store<float, VR>(slm_off(kOBase + (t - A) * kD + i * VR), round_bf16<VR>(ov),esimd::properties{esimd::alignment<4>});
          }
            if(!side) Sb=next842;
          }else{
          if constexpr (TREE) {
            if (side) Shold = Sb;
          }
          Sb *= dc;
#pragma unroll
          for (int j = 0; j < VR; ++j) {
            esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
            const float d = (vv[j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
            if constexpr (VARIANT==2) {
              const esimd::simd<float,kD> delta842(d);
              Sb.template select<kD, 1>(j * kD) = esimd::simd<float,kD>(
                  __builtin_elementwise_fma(kn.data(),delta842.data(),row.data()));
            } else Sb.template select<kD, 1>(j * kD) = kn * d + row;
          }
          {
            const esimd::simd<float, kD> qr = esimd::slm_block_load<float, kD>(slm_off(kConvBase + ((kM+row280) * 3 + 0) * kD));
            esimd::simd<float, kD> qn = qr;  // normalised and scaled in 1b
            if (!pre) qn = qr * (rsqrt_ieee(esimd::reduce<float>(qr * qr, std::plus<>()) + 1e-6f) * scale);
            esimd::simd<float, VR> ov;
#pragma unroll
            for (int j = 0; j < VR; ++j) {
              esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD);
              ov[j] = esimd::reduce<float>(row * qn, std::plus<>());
            }
            esimd::slm_block_store<float, VR>(slm_off(kOBase + (t - A) * kD + i * VR), round_bf16<VR>(ov),esimd::properties{esimd::alignment<4>});
          }
          if constexpr (TREE) {
            if (side) Sb = Shold;
          }
          }
          if constexpr (TREE) {
            if (((aux >> (16 + t - A)) & 1u)) {  // a later in-place row's parent: its state for it
              const int j = t - A;
              if (save_reg) { single=Sb; } else {
                float *dst = tree_slot(j);
#pragma unroll
                for (int jj = 0; jj < VR; ++jj) esimd::block_store<float, kD>(dst + jj * kD, Sb.template select<kD, 1>(jj * kD));
              }
            }
          }
        }
        }
        esimd::barrier();
        // One full reduction per output row instead of 64 identical copies.
        if(i<kM) {
          const auto o=esimd::slm_block_load<float,kD>(slm_off(kOBase+i*kD));
          const float rr=rsqrt_ieee(esimd::reduce<float>(o*o,std::plus<>())/static_cast<float>(kD)+eps);
          esimd::slm_block_store<float,1>(slm_off(kAbBase+i),esimd::simd<float,1>(rr),esimd::properties{esimd::alignment<4>});
        }
        esimd::barrier();
        const float rr=esimd::slm_block_load<float,1>(slm_off(kAbBase+er),esimd::properties{esimd::alignment<4>})[0];
        const esimd::simd<float,E> om=esimd::slm_block_load<float,E>(slm_off(kOBase+er*kD+ec));
        if(er<srows){
            esimd::simd<bf16,E> result;
            if constexpr((Mode&4)!=0){
                if constexpr((Mode&16)==0) zgate=sigmoid_v<E>(rne842(ez));
                esimd::simd<float,E> v;
                if constexpr((Mode&64)!=0) v=(om*rr)*(ew*zgate);
                else if constexpr((Mode&128)!=0) v=(om*ew)*(zgate*rr);
                else v=om*rr*ew*zgate;
                auto rounded842=rne842(v);
                result=rounded842.template bit_cast_view<bf16>().template select<E,2>(1);
            }else{
            #pragma unroll
            for(int j=0;j<E;j++){
                const esimd::simd<float,1> one{float(ez[j])};
                const esimd::simd<float,1> w1{float(ew[j])};
                const esimd::simd<float,1> o1{float(om[j])};
                const auto gate=sigmoid_v<1>(round_bf16<1>(one));
                const esimd::simd<float,1> y=o1*rr*w1*gate;
                result[j]=bf16(float(round_bf16<1>(y)[0]));
            }
            }
            esimd::block_store<bf16,E>(core_out+static_cast<size_t>(r0+er)*VW+hv*kD+ec,result);
        }
        // ---- 5: several sequences: this step's q | k | v rows into the slot's log (from the SLM stage;
        // last, so no store waits on a load) ----
      });
}
}

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
namespace xenithium::kernels::gdn_detail {
using bf=gdn_bf16;
template<bool SWISH> sycl::event core_launch8_tree(sycl::queue&,const GdnShape&,int,const bf*,const GdnWeights&,const GdnState&,int,const float*,bf*);
template<> sycl::event core_launch8_tree<false>(sycl::queue &q,const GdnShape &s,int rows,const bf *x,const GdnWeights &w,const GdnState &st,int parity,const float *ystep,bf *core_out){
 static auto orig=reinterpret_cast<decltype(&core_launch8_tree<false>)>(s842_next_core_launch8_tree());
 if(!orig) throw std::runtime_error("S145 GDN reference missing");
 const bool ok=rows==8&&s.hidden==2048&&s.vh()==16&&s.rep()==2&&s.val_w()==2048&&s.key_w()==1024&&w.qkvz.n==6144&&s.ab_n()==32&&
   !s.swish&&st.tree&&st.tree_S&&st.seg&&!st.commit&&st.seg_rows>=0&&seg_size(rows,st.seg_rows)==8&&st.log_rows==8&&ystep&&s.cards==2;
 if(!ok) return orig(q,s,rows,x,w,st,parity,ystep,core_out);
 static bool hello=[](){std::fprintf(stderr,"Q4_GD650 tuned GDN 8 rows, vectorized replay and parent gathers, original gate and output order.\n");return true;}();
 static const int policy=[](){
    const char* p=std::getenv("S842_GDN_CORE");
    if(!p || !*p) return 0;
    int id=0;
    for(const char *a=p;*a;++a){
      if(*a<'0'||*a>'9'||a-p>1)throw std::invalid_argument("S842_GDN_CORE expects 0..15");
      id=id*10+int(*a-'0');
    }
    if(id>15)throw std::invalid_argument("S842_GDN_CORE expects 0..15");
    std::fprintf(stderr,"S842_GDN_CORE %d (M8 tree)\n",id);
    return id;
 }();
 switch(policy){
 case 1: return arcg650::core<1,false,8,8,0,8,true,1>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 2: return arcg650::core<1,false,8,8,0,8,true,2>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 3: return arcg650::core<1,false,8,8,0,8,true,3>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 4: return arcg650::core<1,false,8,8,4,8,true,4>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 5: return arcg650::core<1,false,8,8,0,8,true,5>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 15: return arcg650::live<20>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 6: return arcg650::core<1,false,8,8,0,8,true,6>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 7: return arcg650::core<1,false,8,8,0,8,true,7>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 8: return arcg650::core<1,false,8,8,0,8,true,8>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 9: return arcg650::core<1,false,8,8,0,8,true,9>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 10: return arcg650::core<1,false,8,8,0,8,true,10>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 11: return arcg650::core<1,false,8,8,4,8,true,11>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 12: return arcg650::core<1,false,8,8,0,8,true,12>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 13: return arcg650::core<1,false,8,8,4,8,true,13>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 case 14: return arcg650::core<1,false,8,8,4,8,true,14>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 default: return arcg650::core<1,false,8,8,0,8,true>(q,s,rows,x,w,st,parity,ystep,core_out,backup170::take(st.S));
 }
}
}

