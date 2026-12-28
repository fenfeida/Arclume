// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <cstdio>
#include <cstdlib>
// Local DG2: tile fence on the single-tile GPU, uncached host mailboxes.
// Local DG2 port: bounded polling, including when device timestamps are paused.
// Modified locally in 2026 for Intel DG2: split DPAS and row-based loads.
#include "arc_dg2.hpp"
// Xenithium · the DFlash 2 drafter's own kernels (see dflash.hpp for the semantics).
#include "xenithium/kernels/drafter/dflash.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/gumbel.hpp"
#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {
namespace {

using bf16 = df_bf16;

inline float bfr(float v) { return static_cast<float>(bf16(v)); }

class DfCopyCols;
class DfMeanCols;
class DfCtxStashK;
class DfRowsGatherK;
class DfRecSetK;
class DfConvK;
class DfPrepK;
class DfAttnK;
class DfAttnE;
class DfAttnMergeK;
class DfTopkChunks;
class DfTopkRows;
class DfTopkMerge;
class DfTopkMerge2;
class DfTopkMergeLists2;
class DfTopkMergeLists;
class DfSelectK;
class DfTreeK;

constexpr int kTopkItems = 256;
constexpr int kTopkChunk = 4096;  // columns per stage-1 work-group (16 per item)
constexpr int kTopkPer = kTopkChunk / kTopkItems;
constexpr int kPartStride = kDfDim + 2;  // o[128] | max | sum

// greedy_pick's key (head.cpp): order-preserving 16-bit image of the bf16 logit, ties to the lower index
inline uint32_t ordered_bf16(uint16_t b) {
  if ((b & 0x7fff) > 0x7f80) return 0;
  if (b == 0x8000) b = 0;
  return (b & 0x8000) ? static_cast<uint32_t>(~b & 0xffff) : static_cast<uint32_t>(b | 0x8000);
}
inline uint64_t make_key(float logit, uint32_t index) {
  const bf16 h(logit);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return (static_cast<uint64_t>(ordered_bf16(b)) << 32) | (0xFFFFFFFEu - index);
}

int ctx_chunks(int window) { return (window - 1 + kDfChunk - 1) / kDfChunk; }

}  // namespace

// ---- features -------------------------------------------------------------------------------------
sycl::event df_copy_cols(sycl::queue &q, int rows, const df_bf16 *src, int lds, int src_col, df_bf16 *dst, int ldd, int dst_col, int n) {
  if (rows < 1 || n < 1) throw std::invalid_argument("df_copy_cols: rows / columns");
  return q.parallel_for<DfCopyCols>(sycl::range<1>(static_cast<size_t>(rows) * n), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0]) / n, i = static_cast<int>(id[0]) % n;
    dst[static_cast<size_t>(r) * ldd + dst_col + i] = src[static_cast<size_t>(r) * lds + src_col + i];
  });
}

sycl::event df_mean_cols(sycl::queue &q, int rows, const df_bf16 *src, int streams, int hidden, int src_col, df_bf16 *dst, int ldd, int dst_col, int n) {
  if (rows < 1 || n < 1 || streams < 1 || src_col < 0 || src_col + n > hidden) throw std::invalid_argument("df_mean_cols: rows / columns");
  const float inv = 1.f / static_cast<float>(streams);  // exact for 4 (a power of two); the division's rounding otherwise
  const bool pow2 = (streams & (streams - 1)) == 0;
  return q.parallel_for<DfMeanCols>(sycl::range<1>(static_cast<size_t>(rows) * n), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0]) / n, i = static_cast<int>(id[0]) % n;
    const df_bf16 *p = src + static_cast<size_t>(r) * streams * hidden + src_col + i;
    float acc = 0.f;
    for (int s = 0; s < streams; ++s) acc += static_cast<float>(p[static_cast<size_t>(s) * hidden]);
    dst[static_cast<size_t>(r) * ldd + dst_col + i] = df_bf16(pow2 ? acc * inv : acc / static_cast<float>(streams));
  });
}

// ---- conv -----------------------------------------------------------------------------------------

namespace pass270 {
namespace vx=sycl::ext::intel::esimd;
template<int Width,int Rows>class GroupConv;
template<int Width,int Rows>
sycl::event run(sycl::queue& q,const df_bf16* in,const df_bf16 *base,
                const float* coeff,df_bf16* dest) {
    constexpr int blocks=2048/Width, groups=Width/16, n=blocks*(8/Rows);
    static_assert(Width%16==0 && 2048%Width==0 && 8%Rows==0 && n%8==0);
    return q.parallel_for<GroupConv<Width,Rows>>(sycl::nd_range<1>(n,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        using B=df_bf16;
        using VF=vx::simd<float,Width>;
        using VB=vx::simd<B,Width>;
        int flat=it.get_global_id(0);
        int col=(flat%blocks)*Width;
        int row0=(flat/blocks)*Rows;
        const VF curBase=vx::block_load<B,Width>(base+col);
        const VF prevBase=vx::block_load<B,Width>(base+2048+col);
        VF previous(0.f);
        if(row0)previous=vx::block_load<B,Width>(in+(row0-1)*2048+col);
        auto bfround=[](VF x) SYCL_ESIMD_FUNCTION {return VF(VB(x));};
#pragma unroll
        for(int j=0;j<Rows;++j){
            int offset=(row0+j)*2048+col;
            const float *p=coeff+(row0+j)*512+col/16;
            VF a,b;
#pragma unroll
            for(int g=0;g<groups;++g){
                const B v0=B(p[g]);
                const B v1=B(p[128+g]);
                a.template select<16,1>(16*g)=float(v0);
                b.template select<16,1>(16*g)=float(v1);
            }
            const VF input=vx::block_load<B,Width>(in+offset);
            auto mid=bfround(curBase*input);
            mid=bfround(a*input+mid);
            mid=bfround(mid+bfround(prevBase*previous));
            vx::block_store<B,Width>(dest+offset,VB(b*previous+mid));
            previous=input;
        }
    });
}
}

sycl::event df_conv(sycl::queue &q, int rows, int seg_rows, int hidden, int group, const df_bf16 *x, const float *dyn, int ld_dyn, int which,
                    const df_bf16 *base, df_bf16 *out) {
  if (rows < 1 || hidden < 1 || group < 1 || hidden % group || (which != 0 && which != 1) || seg_rows < 0)
    throw std::invalid_argument("df_conv: shape");
  const int G = hidden / group, sr = seg_rows > 0 ? seg_rows : rows;
  if(rows==8 && sr==8 && hidden==2048 && group==16 && ld_dyn==512 && out!=x){
    static const int tile270=[](){
      const char* v=std::getenv("S842_DF_TILE");
      if(!v || !*v)return 0;
      if(v[0]<'0'||v[0]>'6'||v[1])throw std::invalid_argument("S842_DF_TILE expects 0..6");
      std::fprintf(stderr,"S842 draft convolution=%c rows=8\n",v[0]);
      return v[0]-'0';
    }();
    switch(tile270) {
      case 1:return pass270::run<16,1>(q,x,base,dyn+which*256,out);
      case 2:return pass270::run<32,1>(q,x,base,dyn+which*256,out);
      case 3:return pass270::run<64,1>(q,x,base,dyn+which*256,out);
      case 4:return pass270::run<32,2>(q,x,base,dyn+which*256,out);
      case 5:return pass270::run<64,2>(q,x,base,dyn+which*256,out);
      case 6:return pass270::run<128,1>(q,x,base,dyn+which*256,out);
    }
  }
  return q.parallel_for<DfConvK>(sycl::range<1>(static_cast<size_t>(rows) * hidden), [=](sycl::id<1> id) {
    const int t = static_cast<int>(id[0]) / hidden, c = static_cast<int>(id[0]) % hidden, g = c / group;
    const int t0 = t / sr * sr;
    const float x0 = static_cast<float>(x[static_cast<size_t>(t) * hidden + c]);
    const float x1 = t > t0 ? static_cast<float>(x[static_cast<size_t>(t - 1) * hidden + c]) : 0.f;
    const float *dr = dyn + static_cast<size_t>(t) * ld_dyn;
    const float d0 = bfr(dr[(which * 2 + 0) * G + g]), d1 = bfr(dr[(which * 2 + 1) * G + g]);
    const float b0 = static_cast<float>(base[c]), b1 = static_cast<float>(base[hidden + c]);
    float o = bfr(b0 * x0);
    o = bfr(o + d0 * x0);
    o = bfr(o + bfr(b1 * x1));
    o = bfr(o + d1 * x1);
    out[static_cast<size_t>(t) * hidden + c] = bf16(o);
  });
}

void df_conv_ref(int rows, int seg_rows, int hidden, int group, const uint16_t *x, const float *dyn, int ld_dyn, int which, const uint16_t *base,
                 uint16_t *out) {
  const int G = hidden / group, sr = seg_rows > 0 ? seg_rows : rows;
  auto r16 = [](double v) { return bf16_value(bf16_bits(static_cast<float>(v))); };
  for (int t = 0; t < rows; ++t)
    for (int c = 0; c < hidden; ++c) {
      const int t0 = t / sr * sr, g = c / group;
      const float x0 = bf16_value(x[static_cast<size_t>(t) * hidden + c]);
      const float x1 = t > t0 ? bf16_value(x[static_cast<size_t>(t - 1) * hidden + c]) : 0.f;
      const float d0 = r16(dyn[static_cast<size_t>(t) * ld_dyn + (which * 2 + 0) * G + g]);
      const float d1 = r16(dyn[static_cast<size_t>(t) * ld_dyn + (which * 2 + 1) * G + g]);
      float o = r16(static_cast<double>(bf16_value(base[c])) * x0);
      o = r16(static_cast<double>(o) + static_cast<double>(d0) * x0);
      o = r16(static_cast<double>(o) + r16(static_cast<double>(bf16_value(base[hidden + c])) * x1));
      o = r16(static_cast<double>(o) + static_cast<double>(d1) * x1);
      out[static_cast<size_t>(t) * hidden + c] = bf16_bits(o);
    }
}

// ---- q / k / v prep -------------------------------------------------------------------------------
sycl::event df_prep(sycl::queue &q, int rows, int seg_rows, const int32_t *rec, int hq, int hkv, const float *yq, const float *ykv, const df_bf16 *qn,
                    const df_bf16 *kn, float eps, const DfRope &rope, df_bf16 *qo, df_bf16 *kb, df_bf16 *vb, const DfRing &ring) {
  const bool block = yq != nullptr;
  if (rows < 1 || hkv < 1 || (block && (hq < hkv || !qo || !kb || !vb)) || (!block && (!ring.k || !ring.v || ring.ring < 1 || ring.hkv != hkv)) || !ykv ||
      !rope.cos)
    throw std::invalid_argument("df_prep: shape / buffers");
  const int sr = seg_rows > 0 ? seg_rows : rows, heads = (block ? hq : 0) + 2 * hkv, D = kDfDim, R = ring.ring;
  const int ldq = hq * D, ldkv = 2 * hkv * D;
  const bf16 *cs = rope.cos, *sn = rope.sin;
  bf16 *rk = ring.k, *rv = ring.v;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sh(sycl::range<1>(D), h);
    h.parallel_for<DfPrepK>(sycl::nd_range<1>(static_cast<size_t>(rows) * heads * D, D), [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
      const int r = g / heads, hs = g % heads, seg = r / sr, j = r % sr;
      const int32_t *w = rec + seg * kSegRec;
      const int pos = (block ? w[kDfRecStart] : w[kDfRecCtx]) + j;
      const int slot = w[kDfRecSlot];
      // which head: q heads [0, hq) (block only), k heads, v heads
      const int qh = block ? hq : 0;
      const bool isq = hs < qh, isk = !isq && hs < qh + hkv;
      const int hh = isq ? hs : (isk ? hs - qh : hs - qh - hkv);
      const float xv = isq ? bfr(yq[static_cast<size_t>(r) * ldq + hh * D + d]) : bfr(ykv[static_cast<size_t>(r) * ldkv + (isk ? hh : hkv + hh) * D + d]);
      float o = xv;
      if (isq || isk) {
        const float ss = sycl::reduce_over_group(it.get_group(), xv * xv, sycl::plus<float>());
        const float rr = 1.f / sycl::sqrt(ss / static_cast<float>(D) + eps);
        const float wv = static_cast<float>((isq ? qn : kn)[d]);
        o = bfr(wv * bfr(xv * rr));
        sh[d] = o;
        sycl::group_barrier(it.get_group());
        const int i = d % (D / 2);
        const float c = static_cast<float>(cs[static_cast<size_t>(pos) * (D / 2) + i]), s = static_cast<float>(sn[static_cast<size_t>(pos) * (D / 2) + i]);
        const float rot = d < D / 2 ? -sh[d + D / 2] : sh[d - D / 2];
        o = bfr(bfr(o * c) + bfr(rot * s));
      }
      if (block) {
        if (isq) qo[(static_cast<size_t>(r) * hq + hh) * D + d] = bf16(o);
        else if (isk) kb[(static_cast<size_t>(r) * hkv + hh) * D + d] = bf16(o);
        else vb[(static_cast<size_t>(r) * hkv + hh) * D + d] = bf16(o);
      } else {
        const size_t at = ((static_cast<size_t>(slot) * R + static_cast<size_t>(pos % R)) * hkv + hh) * D + d;
        if (isk) rk[at] = bf16(o);
        else rv[at] = bf16(o);
      }
    });
  });
}

// ---- attention, the ESIMD form ---------------------------------------------------------------------
// One launch, a work-group per (segment, kv head, 8 queries = block rows x q heads of the group), its items = (key chunk,
// half of the 128 dims): 14 chunks of the window's 16-key blocks + the block's own keys.
//   scores  S[8 q][16 keys]: bf16 DPAS, A = the queries (copied to SLM once), B = K^T of 16 keys x 16 dims by one
//           transposed u32 2D load (a u32 = a pair of dims: the DPAS operand's layout as it comes off the load)
//   softmax online over the blocks (row max / sum by stride-2 folds; fp32, the running max rescales O and the sum)
//   P . V   O[8 q][16 d] += bf16 DPAS, A = P split in bf16 hi + lo (two chains: P to 16 bits), B = V of 16 keys x 16
//           dims by one "transformed" 2D load (row pairs interleaved: the operand's layout again)
//   merge   the chunks' (O, max, sum) meet in SLM (4 KB per chunk); one item per query writes its bf16 row
// An item takes half of the dims because one item per chunk over all 128 dims spills. Against the work-group form
// below (a group per 32-key chunk, 3 barriers, fp32 dots over SLM, then a merge launch) output words may differ by an
// ulp: both are fp32 sums in their own order. Needs the ring a multiple of 16 keys and K / V bases 64-byte aligned
// (the 2D loads).
namespace {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
constexpr int kD = kDfDim, kQ = 8, kCtxChunks = 14, kNC = kCtxChunks + 1, kHalves = 2, kAeItems = kNC * kHalves;
constexpr int kTiles = kD / 16 / kHalves;                  // d tiles per item
constexpr uint32_t kSlmQ = 0;                               // [call 8][q 8][16 d] bf16: 2 KB
constexpr uint32_t kSlmO = 2048;                            // [chunk][d tile 8][q 8][16 d] fp32: 4 KB per chunk
constexpr uint32_t kSlmML = kSlmO + kNC * 4096;             // [chunk][max 8 | sum 8] fp32
constexpr uint32_t kSlmBytes = kSlmML + kNC * 64;

template <int N>
inline esimd::simd<float, N / 2> fold_max(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  return esimd::max<float, N / 2>(v.template select<N / 2, 2>(0).read(), v.template select<N / 2, 2>(1).read());
}
template <int N>
inline esimd::simd<float, N / 2> fold_sum(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, N / 2> a = v.template select<N / 2, 2>(0), b = v.template select<N / 2, 2>(1);
  return a + b;
}

sycl::event attn_e(sycl::queue &q, int rows, int sr, const int32_t *rec, int hq, int hkv, const bf16 *qb, const bf16 *kb, const bf16 *vb, const DfRing &ring, int window,
                   bf16 *out, bool causal) {
  const int segs = (rows + sr - 1) / sr, grp = hq / hkv, Q = sr * grp, QC = (Q + kQ - 1) / kQ, R = ring.ring;
  const float scale = 1.f / std::sqrt(static_cast<float>(kD));
  const bf16 *rk = ring.k, *rv = ring.v;
  const float ninf = -std::numeric_limits<float>::infinity();
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DfAttnE>(sycl::nd_range<1>(static_cast<size_t>(segs) * hkv * QC * kAeItems, kAeItems), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      esimd::slm_init<kSlmBytes>();
      const int g0 = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int qc = g0 % QC, kvh = (g0 / QC) % hkv, seg = g0 / QC / hkv;
      const int32_t *w = rec + seg * kSegRec;
      const int start = w[kDfRecStart], slot = w[kDfRecSlot];
      const int nr = std::min(sr, rows - seg * sr);
      // the queries of this group into SLM, [call][q][16 d]
      if (lid < kQ) {
        const int qi = qc * kQ + lid, j = qi / grp, hh = qi % grp;
        esimd::simd<uint16_t, kD> v(0);
        if (j < nr) v = esimd::block_load<uint16_t, kD>(reinterpret_cast<const uint16_t *>(qb) + ((static_cast<size_t>(seg) * sr + j) * hq + kvh * grp + hh) * kD);
#pragma unroll
        for (int c = 0; c < 8; ++c) esimd::slm_block_store<uint16_t, 16>(kSlmQ + static_cast<uint32_t>((c * kQ + lid) * 32), v.template select<16, 1>(c * 16).read());
      }
      esimd::barrier();
      {
        const int c = lid / kHalves, dh = lid % kHalves;
        const bool blk = c == kCtxChunks;
        // per-query bounds of the visible key positions [lo, hi]
        esimd::simd<int, kQ> jq;
#pragma unroll
        for (int i = 0; i < kQ; ++i) jq[i] = (qc * kQ + i) / grp;
        esimd::simd<int, kQ> lo, hi;
        int b0, nb;
        if (blk) {
          lo = 0;
          if (causal) hi = esimd::min<int, kQ>(jq, esimd::simd<int, kQ>(nr - 1));
          else hi = nr - 1;
          b0 = 0;
          nb = (nr + 15) / 16;
        } else {
          lo = jq + (start - window + 1);
          hi = start - 1;
          // the segment's visible 16-key blocks split over the chunk items (by the blocks it has, not by the window's, so
          // a context shorter than the window still spreads over every item)
          const int base = std::max(0, start - window + 1), first0 = base / 16, last = (start - 1) / 16;
          const int nblk = start > 0 ? last - first0 + 1 : 0, bpc = (nblk + kCtxChunks - 1) / kCtxChunks, first = first0 + c * bpc;
          b0 = first;
          nb = std::max(0, std::min(bpc, last - first + 1));
        }
        const esimd::simd<int, kQ * 16> lov = lo.template replicate_vs_w_hs<kQ, 1, 16, 0>(0), hiv = hi.template replicate_vs_w_hs<kQ, 1, 16, 0>(0);
        const esimd::simd<int, 16> iota(0, 1);
        esimd::simd<float, kQ> M(ninf), L(0.f);
        esimd::simd<float, kTiles * kQ * 16> O(0.f);
        const size_t hp = static_cast<size_t>(hkv) * kD;  // words per key row
        for (int bi = 0; bi < nb; ++bi) {
          const int b = b0 + bi;
          const uint16_t *kp, *vp;
          int sh;  // surface rows - 1
          if (blk) {
            const size_t o = (static_cast<size_t>(seg) * sr + b * 16) * hp + static_cast<size_t>(kvh) * kD;
            kp = reinterpret_cast<const uint16_t *>(kb) + o;
            vp = reinterpret_cast<const uint16_t *>(vb) + o;
            sh = nr - b * 16 - 1;
          } else {
            const size_t o = (static_cast<size_t>(slot) * R + static_cast<size_t>((b * 16) % R)) * hp + static_cast<size_t>(kvh) * kD;
            kp = reinterpret_cast<const uint16_t *>(rk) + o;
            vp = reinterpret_cast<const uint16_t *>(rv) + o;
            sh = 15;
          }
          const unsigned pitch = static_cast<unsigned>(hp * 2 - 1);
          esimd::simd<float, kQ * 16> S(0.f);
#pragma unroll
          for (int cl = 0; cl < 8; ++cl) {
            esimd::simd<uint32_t, 128> kt = ::arc_dg2::load_2d<uint32_t, 8, 16, 1, true>(reinterpret_cast<const uint32_t *>(kp), kD * 2 - 1, sh, pitch, cl * 8, 0);
            esimd::simd<bf16, 256> bk = kt.template bit_cast_view<bf16>().read();
            const esimd::simd<bf16, kQ * 16> aq = esimd::slm_block_load<bf16, kQ * 16>(kSlmQ + static_cast<uint32_t>(cl * kQ * 32));
            S = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(S, bk, aq);
          }
          S *= scale;
          const esimd::simd<int, kQ * 16> pos = (iota + b * 16).template replicate_w<kQ, 16>(0);
          const esimd::simd_mask<kQ * 16> vis = (pos >= lov) & (pos <= hiv);
          S.merge(esimd::simd<float, kQ * 16>(ninf), !vis);
          const esimd::simd<float, kQ> mb = fold_max<16>(fold_max<32>(fold_max<64>(fold_max<128>(S))));
          const esimd::simd<float, kQ> Mn = esimd::max<float, kQ>(M, mb);
          if ((Mn > M).any()) {
            esimd::simd<float, kQ> f = esimd::exp(M - Mn);
            f.merge(esimd::simd<float, kQ>(0.f), M == ninf);
            L *= f;
            const esimd::simd<float, kQ * 16> fv = f.template replicate_vs_w_hs<kQ, 1, 16, 0>(0);
#pragma unroll
            for (int t = 0; t < kTiles; ++t) O.template select<kQ * 16, 1>(t * kQ * 16) *= fv;
            M = Mn;
          }
          esimd::simd<float, kQ> Ms = M;
          Ms.merge(esimd::simd<float, kQ>(0.f), M == ninf);
          esimd::simd<float, kQ * 16> P = esimd::exp(S - Ms.template replicate_vs_w_hs<kQ, 1, 16, 0>(0));
          P.merge(esimd::simd<float, kQ * 16>(0.f), !vis);
          L += fold_sum<16>(fold_sum<32>(fold_sum<64>(fold_sum<128>(P))));
          const esimd::simd<bf16, kQ * 16> ph = P;
          const esimd::simd<float, kQ * 16> phf = ph;
          const esimd::simd<bf16, kQ * 16> pl = P - phf;
#pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            esimd::simd<uint16_t, 256> vt = ::arc_dg2::load_2d<uint16_t, 16, 16, 1, false, true>(vp, kD * 2 - 1, sh, pitch, (dh * kTiles + t) * 16, 0);
            esimd::simd<bf16, 256> bv = vt.template bit_cast_view<bf16>().read();
            esimd::simd<float, kQ * 16> o = O.template select<kQ * 16, 1>(t * kQ * 16);
            o = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o, bv, ph);
            o = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o, bv, pl);
            O.template select<kQ * 16, 1>(t * kQ * 16) = o;
          }
        }
#pragma unroll
        for (int t = 0; t < kTiles; ++t)
          esimd::slm_block_store<float, kQ * 16>(kSlmO + static_cast<uint32_t>(c * 4096 + (dh * kTiles + t) * 512), O.template select<kQ * 16, 1>(t * kQ * 16).read());
        if (dh == 0) {
          esimd::slm_block_store<float, kQ>(kSlmML + static_cast<uint32_t>(c * 64), M);
          esimd::slm_block_store<float, kQ>(kSlmML + static_cast<uint32_t>(c * 64 + 32), L);
        }
      }
      esimd::barrier();
      if (lid < kQ) {  // merge: query lid
        const int qi = qc * kQ + lid, j = qi / grp, hh = qi % grp;
        if (j < nr) {
          float Mx = ninf;
          for (int c = 0; c < kNC; ++c) Mx = std::max(Mx, esimd::slm_scalar_load<float>(kSlmML + static_cast<uint32_t>(c * 64 + lid * 4)));
          esimd::simd<float, kD> acc(0.f);
          float Ls = 0.f;
          for (int c = 0; c < kNC; ++c) {
            const float m = esimd::slm_scalar_load<float>(kSlmML + static_cast<uint32_t>(c * 64 + lid * 4));
            if (m == ninf) continue;
            const float e = esimd::exp(esimd::simd<float, 1>(m - Mx))[0];
            Ls += e * esimd::slm_scalar_load<float>(kSlmML + static_cast<uint32_t>(c * 64 + 32 + lid * 4));
#pragma unroll
            for (int t = 0; t < 8; ++t)
              acc.template select<16, 1>(t * 16) += esimd::slm_block_load<float, 16>(kSlmO + static_cast<uint32_t>(c * 4096 + t * 512 + lid * 64)) * e;
          }
          const float inv = Ls > 0.f ? 1.f / Ls : 0.f;
          const esimd::simd<bf16, kD> ov = acc * inv;
          ov.copy_to(out + ((static_cast<size_t>(seg) * sr + j) * hq + kvh * grp + hh) * kD);
        }
      }
    });
  });
}

inline bool attn_al64(const void *p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; }
}  // namespace

// ---- attention ------------------------------------------------------------------------------------
// DG2: 65 independent groups instead of 8 large serial groups.
// Pack K and V into native 8-column DPAS tiles on chip. Each ring row
// is read once. P*V uses a two-term BF16 expansion in an FP32 accumulator.
namespace dg2_df {
namespace e=sycl::ext::intel::esimd;
namespace mx=sycl::ext::intel::esimd::xmx;
using bf=df_bf16;
using e::simd;
using e::simd_mask;
template<int R> class DfPartial;
template<int R> class DfMerge;
template<int R>
sycl::event tiled(sycl::queue&q,const int32_t *rec,const bf*qb,const bf*kb,const bf*vb,const DfRing&ring,float*part,bf*out,bool causal) {
  constexpr int NC=65,D=128,Q=R*8,W=64;
  constexpr uint32_t SQ=0,SK=16384,SV=24576,SS=32768,SP=40960,SZ=49152;
  static_assert(R==8 || R==4);
  const bf *rk=ring.k,*rv=ring.v;
  const int cap=ring.ring;
  constexpr float neg=-std::numeric_limits<float>::infinity();
  float *ml=part+Q*NC*D;
  q.parallel_for<DfPartial<R>>(sycl::nd_range<1>(size_t(NC)*W,W),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<SZ>();
    const int c=int(it.get_group(0)),t=int(it.get_local_id(0));
    const int start=rec[kDfRecStart],slot=rec[kDfRecSlot];
    const bool blk=c==NC-1;
    const int k0=(start>2047?start-2047:0)+c*32;
    const int cnt=blk?R:((start-k0)<32?(start-k0):32);
    if(cnt<=0) {
      if(t<Q){ml[(c*Q+t)*2]=neg;ml[(c*Q+t)*2+1]=0.f;}
      return;
    }
    if(t<Q){
      auto a=e::block_load<uint16_t,D>(reinterpret_cast<const uint16_t*>(qb)+t*D);
#pragma unroll
      for(int p=0;p<8;p++)e::slm_block_store<uint16_t,16>(SQ+(p*Q+t)*32,a.template select<16,1>(p*16).read());
    }
    if(t<32){
      simd<uint32_t,64> k(0u);
      if(t<cnt){
        const bf *src=blk?kb+t*D:rk+(size_t(slot)*cap+size_t((k0+t)%cap))*D;
        k=e::block_load<uint32_t,64>(reinterpret_cast<const uint32_t*>(src));
      }
      // SLM [key block][dimension pair][8 keys].
#pragma unroll
      for(int b=0;b<4;b++){
        simd<uint32_t,16> addr(SK+(t/8)*2048+(t%8)*4+b*512,32);
        e::slm_scatter<uint32_t,16>(addr,k.template select<16,1>(16*b).read());
      }
    }
    if(t<16){
      simd<uint16_t,D> lo(0),hi(0);
      int j=2*t;
      if(j<cnt){
        const bf* v=blk?vb+j*D:rv+(size_t(slot)*cap+size_t((k0+j)%cap))*D;
        lo=e::block_load<uint16_t,D>(reinterpret_cast<const uint16_t*>(v));
      }
      if(j+1<cnt){
        const bf* v=blk?vb+(j+1)*D:rv+(size_t(slot)*cap+size_t((k0+j+1)%cap))*D;
        hi=e::block_load<uint16_t,D>(reinterpret_cast<const uint16_t*>(v));
      }
#pragma unroll
      for(int b=0;b<16;b++){
        simd<uint16_t,16> pair;
        pair.template select<8,2>(0)=lo.template select<8,1>(8*b);
        pair.template select<8,2>(1)=hi.template select<8,1>(8*b);
        e::slm_block_store<uint16_t,16>(SV+(b*16+t)*32,pair);
      }
    }
    e::barrier();
    // 8 heads (one new row) by 8 keys.
    if(t<R*4){
      int j=t/4,kb8=t%4;
      simd<float,64> scores(0.f);
#pragma unroll
      for(int b=0;b<8;b++){
        auto a=e::slm_block_load<bf,128>(SQ+(b*Q+j*8)*32);
        auto k=e::slm_block_load<bf,128>(SK+kb8*2048+b*256);
        scores=mx::dpas<8,8,float,float,bf,bf>(scores,k,a);
      }
      scores*=0.08838834764831845f;
#pragma unroll
      for(int r=0;r<8;r++)
        e::slm_block_store<float,8>(SS+((j*8+r)*32+8*kb8)*4,scores.template select<8,1>(r*8).read());
    }
    e::barrier();
    if(t<Q){
      int j=t/8;
      simd<float,32> s=e::slm_block_load<float,32>(SS+t*128);
      simd<int,32> key(0,1);
      simd_mask<32> valid=key<cnt;
      if(blk){if(causal)valid &= key<=j;}
      else valid &= key+k0>=start+j-2047;
      s.merge(simd<float,32>(neg),!valid);
      float m=e::hmax<float>(s);
      simd<float,32> p=e::exp(s-(m==neg?0.f:m));
      p.merge(simd<float,32>(0.f),!valid);
      ml[(c*Q+t)*2]=m;
      ml[(c*Q+t)*2+1]=e::reduce<float>(p,std::plus<>());
      simd<bf,32> hi=p;
      simd<bf,32> lo=p-simd<float,32>(hi);
#pragma unroll
      for(int b=0;b<2;b++){
        uint32_t off=SP+((j*2+b)*8+t%8)*32;
        e::slm_block_store<bf,16>(off,hi.template select<16,1>(16*b).read());
        e::slm_block_store<bf,16>(off+4096,lo.template select<16,1>(16*b).read());
      }
    }
    e::barrier();
    if(t<Q){
      int j=t/8,dim=(t%8)*2;
      simd<float,64> a(0.f),b(0.f);
#pragma unroll
      for(int k=0;k<2;k++){
        uint32_t off=SP+(j*2+k)*256;
        simd<bf,128> ph=e::slm_block_load<bf,128>(off);
        simd<bf,128> pl=e::slm_block_load<bf,128>(off+4096);
        simd<bf,128> v0=e::slm_block_load<bf,128>(SV+dim*512+256*k);
        simd<bf,128> v1=e::slm_block_load<bf,128>(SV+(dim+1)*512+256*k);
        a=mx::dpas<8,8,float,float,bf,bf>(a,v0,ph);
        b=mx::dpas<8,8,float,float,bf,bf>(b,v1,ph);
        a=mx::dpas<8,8,float,float,bf,bf>(a,v0,pl);
        b=mx::dpas<8,8,float,float,bf,bf>(b,v1,pl);
      }
#pragma unroll
      for(int r=0;r<8;r++){
         simd<float,16> u;
         u.template select<8,1>(0)=a.template select<8,1>(r*8);
         u.template select<8,1>(8)=b.template select<8,1>(r*8);
         e::block_store<float,16>(part+((c*Q+j*8+r)*D+dim*8),u);
      }
    }
  });
  return q.submit([&](sycl::handler &h){
    sycl::local_accessor<float,1> f(sycl::range<1>(NC),h);
    h.parallel_for<DfMerge<R>>(sycl::nd_range<1>(size_t(Q)*D,D),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]]{
      int n=int(it.get_group(0)),d=int(it.get_local_id(0));
      auto g=it.get_group();
      float m=d<NC?ml[(d*Q+n)*2]:neg;
      float l=d<NC?ml[(d*Q+n)*2+1]:0.f;
      float top=sycl::reduce_over_group(g,m,sycl::maximum<float>());
      float a=(l>0.f)?sycl::exp(m-top):0.f;
      float den=sycl::reduce_over_group(g,a*l,sycl::plus<float>());
      if(d<NC)f[d]=a;
      sycl::group_barrier(g);
      float o=0.f;
#pragma unroll 4
      for(int c=0;c<NC;c++) if(f[c]!=0.f) o+=f[c]*part[(c*Q+n)*D+d];
      out[n*D+d]=bf(den>0.f?o/den:0.f);
    });
  });
}
} // namespace dg2_df



size_t df_attn_part_floats(int rows, int seg_rows, int hq, int window) {
  const int sr = seg_rows > 0 ? seg_rows : rows, segs = (rows + sr - 1) / sr;
  return static_cast<size_t>(segs) * hq * sr * (ctx_chunks(window) + 1) * kPartStride;
}

sycl::event df_attn(sycl::queue &q, int rows, int seg_rows, const int32_t *rec, int hq, int hkv, const df_bf16 *qb, const df_bf16 *kb, const df_bf16 *vb,
                    const DfRing &ring, int window, float *part, df_bf16 *out, bool causal) {
  const int sr = seg_rows > 0 ? seg_rows : rows, segs = (rows + sr - 1) / sr, grp = hq / hkv;
  if (rows < 1 || hkv < 1 || hq % hkv || grp > kDfMaxGroup || sr > kMaxRows || window < 2 || ring.ring < window + sr || ring.hkv != hkv)
    throw std::invalid_argument("df_attn: shape");
  static const bool use_tiles=[](){const char *v=std::getenv("XEN_DG2_DFLASH");return v && *v=='1';}();
  if (use_tiles && rows==sr && hkv==1 && hq==8 && window==2048 && part) {
    if(rows==8)return dg2_df::tiled<8>(q,rec,qb,kb,vb,ring,part,out,causal);
    if(rows==4)return dg2_df::tiled<4>(q,rec,qb,kb,vb,ring,part,out,causal);
  }
  if (ring.ring % 16 == 0 && attn_al64(kb) && attn_al64(vb) && attn_al64(ring.k) && attn_al64(ring.v))
    return attn_e(q, rows, sr, rec, hq, hkv, qb, kb, vb, ring, window, out, causal);
  const int D = kDfDim, NC = ctx_chunks(window) + 1, Q = sr * grp, R = ring.ring;
  // DSpine's 16-row block: queries past 32 per kv head go to further work-groups of 32 (query tiles)
  const int QT = (Q + kDfMaxQ - 1) / kDfMaxQ;
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const bf16 *rk = ring.k, *rv = ring.v;
  // A work-group per (segment, kv head, 32-key chunk), 128 items in three phases with short serial chains -
  //   scores   item = (key, quarter of the queries): 8 dots of 128 over the key row (bf16 x 8 loads), q broadcast from SLM
  //   softmax  item = (query, quarter of the keys): 8 keys, max / sum over the 4 lanes by sub-group xor shuffles
  //   P . V    item = dim: every query over the chunk's keys (V rows coalesced across the items, P broadcast)
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> qs(sycl::range<1>(static_cast<size_t>(kDfMaxQ) * D), h);
    sycl::local_accessor<float, 1> sc(sycl::range<1>(static_cast<size_t>(kDfMaxQ) * kDfChunk), h);
    h.parallel_for<DfAttnK>(sycl::nd_range<1>(static_cast<size_t>(segs) * hkv * NC * QT * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g0 = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int qt = g0 % QT, g = g0 / QT;
      const int c = g % NC, kvh = (g / NC) % hkv, seg = g / NC / hkv;
      const int qb0 = qt * kDfMaxQ, Qt = sycl::min(kDfMaxQ, Q - qb0);  // this tile's queries [qb0, qb0 + Qt)
      const int32_t *w = rec + seg * kSegRec;
      const int start = w[kDfRecStart], slot = w[kDfRecSlot];
      const int nr = sycl::min(sr, rows - seg * sr);  // live rows of this segment
      const bool blk = c == NC - 1;
      const int base = sycl::max(0, start - window + 1);
      const int k0 = base + c * kDfChunk;  // ctx chunk: first key position
      const int nk = blk ? nr : sycl::max(0, sycl::min(kDfChunk, start - k0));
      float *pp = part + ((static_cast<size_t>(seg) * hkv + kvh) * NC + c) * static_cast<size_t>(Q) * kPartStride + static_cast<size_t>(qb0) * kPartStride;
      if (nk == 0) {  // empty chunk: max -inf, sum 0 (the merge skips it)
        if (lid < Qt) {
          pp[static_cast<size_t>(lid) * kPartStride + D] = -std::numeric_limits<float>::infinity();
          pp[static_cast<size_t>(lid) * kPartStride + D + 1] = 0.f;
        }
        return;
      }
      // queries: (row j, head hh of the group) -> qi = j * grp + hh
      for (int e = lid; e < Qt * D; e += 128) {
        const int qi = e / D, d = e % D, j = (qb0 + qi) / grp, hh = (qb0 + qi) % grp;
        qs[e] = j < nr ? static_cast<float>(qb[((static_cast<size_t>(seg) * sr + j) * hq + kvh * grp + hh) * D + d]) : 0.f;
      }
      sycl::group_barrier(it.get_group());
      {  // scores
        const int kk = lid % kDfChunk, q0 = (lid / kDfChunk) * 8;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (kk < nk && q0 < Qt) {
          const bf16 *kr = blk ? kb + ((static_cast<size_t>(seg) * sr + kk) * hkv + kvh) * D
                               : rk + ((static_cast<size_t>(slot) * R + static_cast<size_t>((k0 + kk) % R)) * hkv + kvh) * D;
          for (int d0 = 0; d0 < D; d0 += 8) {
            const sycl::vec<uint16_t, 8> raw = *reinterpret_cast<const sycl::vec<uint16_t, 8> *>(reinterpret_cast<const uint16_t *>(kr) + d0);
            float kv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) kv[i] = sycl::bit_cast<float>(static_cast<uint32_t>(raw[i]) << 16);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
              float sacc = acc[u];
#pragma unroll
              for (int i = 0; i < 8; ++i) sacc += qs[(q0 + u) * D + d0 + i] * kv[i];
              acc[u] = sacc;
            }
          }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int qi = q0 + u, j = (qb0 + qi) / grp;
          if (qi < Qt) {
            const bool vis = kk < nk && (blk ? !causal || kk <= j : k0 + kk > start + j - window);
            sc[qi * kDfChunk + kk] = vis ? acc[u] * scale : -std::numeric_limits<float>::infinity();
          }
        }
      }
      sycl::group_barrier(it.get_group());
      {  // softmax partials: 4 lanes per query, 8 keys each
        auto sg = it.get_sub_group();
        const int qi = lid / 4, part4 = lid % 4;
        float m = -std::numeric_limits<float>::infinity();
        if (qi < Qt)
#pragma unroll
          for (int i = 0; i < 8; ++i) m = sycl::fmax(m, sc[qi * kDfChunk + part4 * 8 + i]);
        m = sycl::fmax(m, sycl::permute_group_by_xor(sg, m, 1));
        m = sycl::fmax(m, sycl::permute_group_by_xor(sg, m, 2));
        float l = 0.f;
        if (qi < Qt)
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int at = qi * kDfChunk + part4 * 8 + i;
            const float sv = sc[at];
            const float pv = sv == -std::numeric_limits<float>::infinity() ? 0.f : sycl::exp(sv - m);
            sc[at] = pv;
            l += pv;
          }
        l += sycl::permute_group_by_xor(sg, l, 1);
        l += sycl::permute_group_by_xor(sg, l, 2);
        if (qi < Qt && part4 == 0) {
          pp[static_cast<size_t>(qi) * kPartStride + D] = m;
          pp[static_cast<size_t>(qi) * kPartStride + D + 1] = l;
        }
      }
      sycl::group_barrier(it.get_group());
      {  // P . V: item = dim
        const int d = lid;
        float o[kDfMaxQ];
#pragma unroll
        for (int i = 0; i < kDfMaxQ; ++i) o[i] = 0.f;
        for (int k = 0; k < nk; ++k) {
          const bf16 *vr = blk ? vb + ((static_cast<size_t>(seg) * sr + k) * hkv + kvh) * D
                               : rv + ((static_cast<size_t>(slot) * R + static_cast<size_t>((k0 + k) % R)) * hkv + kvh) * D;
          const float v = static_cast<float>(vr[d]);
#pragma unroll
          for (int qi = 0; qi < kDfMaxQ; ++qi)
            if (qi < Qt) o[qi] += sc[qi * kDfChunk + k] * v;
        }
#pragma unroll
        for (int qi = 0; qi < kDfMaxQ; ++qi)
          if (qi < Qt) pp[static_cast<size_t>(qi) * kPartStride + d] = o[qi];
      }
    });
  });
  return q.parallel_for<DfAttnMergeK>(sycl::nd_range<1>(static_cast<size_t>(rows) * hq * D, D), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
    const int r = g / hq, h = g % hq, seg = r / sr, j = r % sr, kvh = h / grp, qi = j * grp + h % grp;
    const float *pb = part + (static_cast<size_t>(seg) * hkv + kvh) * NC * static_cast<size_t>(Q) * kPartStride + static_cast<size_t>(qi) * kPartStride;
    const size_t cs = static_cast<size_t>(Q) * kPartStride;
    float M = -std::numeric_limits<float>::infinity();
    for (int c = 0; c < NC; ++c) M = sycl::fmax(M, pb[c * cs + D]);
    float L = 0.f, O = 0.f;
    for (int c = 0; c < NC; ++c) {
      const float m = pb[c * cs + D];
      if (m == -std::numeric_limits<float>::infinity()) continue;
      const float e = sycl::exp(m - M);
      L += e * pb[c * cs + D + 1];
      O += e * pb[c * cs + d];
    }
    out[(static_cast<size_t>(r) * hq + h) * D + d] = bf16(L > 0.f ? O / L : 0.f);
  });
}

void df_attn_ref(int seg_rows, int start, int hq, int hkv, const uint16_t *q, const uint16_t *kb, const uint16_t *vb, const uint16_t *ring_k,
                 const uint16_t *ring_v, int ring, int window, uint16_t *out, bool causal) {
  const int D = kDfDim, grp = hq / hkv;
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  std::vector<double> s;
  for (int j = 0; j < seg_rows; ++j)
    for (int h = 0; h < hq; ++h) {
      const int kvh = h / grp;
      const uint16_t *qr = q + (static_cast<size_t>(j) * hq + h) * D;
      std::vector<const uint16_t *> ks, vs;
      for (int kp = std::max(0, start + j - window + 1); kp < start; ++kp) {
        ks.push_back(ring_k + (static_cast<size_t>(kp % ring) * hkv + kvh) * D);
        vs.push_back(ring_v + (static_cast<size_t>(kp % ring) * hkv + kvh) * D);
      }
      for (int b = 0; b < (causal ? j + 1 : seg_rows); ++b) {
        ks.push_back(kb + (static_cast<size_t>(b) * hkv + kvh) * D);
        vs.push_back(vb + (static_cast<size_t>(b) * hkv + kvh) * D);
      }
      s.assign(ks.size(), 0.0);
      double m = -1e300;
      for (size_t i = 0; i < ks.size(); ++i) {
        double a = 0;
        for (int d = 0; d < D; ++d) a += static_cast<double>(bf16_value(qr[d])) * bf16_value(ks[i][d]);
        s[i] = a * scale;
        m = std::max(m, s[i]);
      }
      double l = 0;
      for (auto &v : s) l += (v = std::exp(v - m));
      for (int d = 0; d < D; ++d) {
        double o = 0;
        for (size_t i = 0; i < ks.size(); ++i) o += s[i] * bf16_value(vs[i][d]);
        out[(static_cast<size_t>(j) * hq + h) * D + d] = bf16_bits(static_cast<float>(o / l));
      }
    }
}

// ---- top-k ----------------------------------------------------------------------------------------
uint64_t df_key(float logit, int64_t index) { return make_key(logit, static_cast<uint32_t>(index)); }

float df_key_value(uint64_t key) {
  const uint32_t o = static_cast<uint32_t>(key >> 32);
  const uint16_t b = (o & 0x8000) ? static_cast<uint16_t>(o & 0x7fff) : static_cast<uint16_t>(~o & 0xffff);
  return bf16_value(b);
}

sycl::event df_topk_wire_init(sycl::queue &q, uint32_t *inbox, size_t words) { return q.fill(inbox, kMailEmpty, words); }

size_t df_topk_scratch_bytes(int n) {
  const int chunks = (n + kTopkChunk - 1) / kTopkChunk;
  return (static_cast<size_t>(kMaxRows) * chunks * kDfTopK + 3 * static_cast<size_t>(kMaxRows) * kDfTopK) * sizeof(uint64_t);  // + hop 1's merge (four cards)
}

// df_topk's mailbox hop: this card's [rows][16] list (src) out to the peer's inbox, the peer's into dst (zero + error
// bit on a timeout). bump: the step counter moves after this hop (the last hop of a call).
// Capped at 64 threads/work-group (Xe2 ESIMD hardware limit); 128-row steps loop 2 passes per thread.
template <class Name>
void topk_exchange(sycl::queue &q, const DfTopkWire &w, int rows, const uint64_t *src, uint64_t *dst, uint32_t *inbox, uint32_t *peer_inbox, bool bump,
                   uint32_t spin_backoff) {
  namespace esimd = sycl::ext::intel::esimd;
  constexpr int kExchGroup = kStepRows64;
  int32_t *step = w.step;
  uint32_t *error = w.error;
  const uint64_t wait_cycles = w.wait_cycles;
  q.parallel_for<Name>(sycl::nd_range<1>(kExchGroup, kExchGroup), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int lid = static_cast<int>(it.get_local_id(0));
    constexpr int W = 2 * kDfTopK;
    const int parity = step[0] & 1;
    for (int r = lid; r < rows; r += kExchGroup) {
      const esimd::simd<uint32_t, W> mine = esimd::block_load<uint32_t, W>(reinterpret_cast<const uint32_t *>(src + static_cast<size_t>(r) * kDfTopK));
      constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                            esimd::alignment<16>};
      const size_t slot = (static_cast<size_t>(parity) * kMaxRows + r) * W;
      esimd::block_store<uint32_t, W>(peer_inbox + slot, mine, uc);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
      esimd::simd<uint32_t, W> got = esimd::block_load<uint32_t, W>(inbox + slot, uc);
      bool ok = (got != kMailEmpty).all();
      if (!ok) {
        const uint64_t t0 = esimd::rdtsc();
        uint32_t dg2_polls = 0;
        uint32_t delay = 0;
        while (!ok) {
          mail::spin_pause(delay, spin_backoff);
          esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
          got = esimd::block_load<uint32_t, W>(inbox + slot, uc);
          ok = (got != kMailEmpty).all();
          if (!ok && (++dg2_polls >= 32768u || esimd::rdtsc() - t0 > wait_cycles)) break;
        }
      }
      if (ok) {
        esimd::block_store<uint32_t, W>(inbox + slot, esimd::simd<uint32_t, W>(kMailEmpty), uc);
      } else {
        got = 0u;
        error[0] = 1u;
      }
      esimd::block_store<uint32_t, W>(reinterpret_cast<uint32_t *>(dst + static_cast<size_t>(r) * kDfTopK), got);
    }
    esimd::barrier();
    if (bump && lid == 0) step[0] = step[0] + 1;
  });
}

// 4: merge two descending lists into the 16 best (every card: the same bits); b unread when !wired
template <class Name>
sycl::event topk_merge_lists(sycl::queue &q, int rows, const uint64_t *a0, const uint64_t *b0, bool wired, uint64_t *keys) {
  return q.parallel_for<Name>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0]);
    const uint64_t *a = a0 + static_cast<size_t>(r) * kDfTopK, *b = b0 + static_cast<size_t>(r) * kDfTopK;
    int ia = 0, ib = 0;
    for (int i = 0; i < kDfTopK; ++i) {
      const uint64_t x = a[ia];  // ia + ib = i < 16: both indexes stay in range
      const uint64_t y = wired ? b[ib] : 0ull;
      if (x >= y) {
        keys[static_cast<size_t>(r) * kDfTopK + i] = x;
        ++ia;
      } else {
        keys[static_cast<size_t>(r) * kDfTopK + i] = y;
        ++ib;
      }
    }
  });
}

namespace {
// Exact local top-16 for two-card DFlash2. The host wire still carries
// the original ordered 64-bit keys. A shorter key exists only while
// reducing at most 4096 consecutive logits or chunk-local winners.
template<int W,int Per,int Second,int End> class DraftChunks842;
template<int W,int Per,int Second,int End> class DraftRows842;
template<int W>inline uint32_t max842(sycl::nd_item<1> it,uint32_t val){
    if constexpr(W==32)return sycl::reduce_over_group(it.get_sub_group(),val,sycl::maximum<uint32_t>());
    return sycl::reduce_over_group(it.get_group(),val,sycl::maximum<uint32_t>());
}
template<int W,int Per,int Second,int End>
sycl::event compact842(sycl::queue& q,const float* logits,int ld,int rows,int n,int col_base,uint64_t* ck,uint64_t* rk) {
    constexpr int work=W*Per;
    static_assert(work>=256&&work<=4096 && kDfTopK==16 && W%32==0 && Second%32==0 && Second*End<65535);
    const int parts=(n+work-1)/work;
    if(n<16||n>124160||ld<n||rows<1||rows>8||!q.is_in_order()||parts*16>Second*End||
       size_t(parts)*rows*kDfTopK>size_t(rk-ck)*2||col_base<0||col_base+n>248320)
       throw std::invalid_argument("compact draft top-k shape");
    auto* half=reinterpret_cast<uint32_t*>(ck);
    q.parallel_for<DraftChunks842<W,Per,Second,End>>(
      sycl::nd_range<1>(static_cast<size_t>(rows)*parts*W,W),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int g=it.get_group(0),row=g/parts,ch=g%parts,lane=it.get_local_id(0);
        uint32_t val[Per];
        #pragma unroll
        for(int j=0;j<Per;j++){
            const int rel=j*W+lane;
            const int index=ch*work+rel;
            const uint32_t score=index<n?static_cast<uint32_t>(make_key(logits[size_t(row)*ld+index],0)>>32):0u;
            // All valid entries have a positive low word, including a NaN.
            val[j]=index<n?((score<<16)|(65535u-rel)):0u;
        }
        #pragma unroll 1
        for(int k=0;k<16;k++){
            uint32_t mine=0;
            #pragma unroll
            for(int j=0;j<Per;j++)mine=sycl::max(mine,val[j]);
            const auto best=max842<W>(it,mine);
            #pragma unroll
            for(int j=0;j<Per;j++)if(val[j]==best)val[j]=0;
            if(lane==0)half[g*16+k]=best;
        }
    });
    return q.parallel_for<DraftRows842<W,Per,Second,End>>(
      sycl::nd_range<1>(size_t(rows)*Second,Second),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int row=it.get_group(0),lane=it.get_local_id(0);
        auto candidates=half+size_t(row)*parts*16;
        uint32_t val[End];
        #pragma unroll
        for(int j=0;j<End;j++){
            const int index=j*Second+lane;
            const uint32_t raw=index<parts*16?candidates[index]:0u;
            // Equal scores in earlier chunks always refer to lower IDs.
            // Each chunk's equal scores are already in increasing ID order.
            val[j]=raw?((raw&0xffff0000u)|(65535u-index)):0u;
        }
        #pragma unroll 1
        for(int k=0;k<16;k++){
            uint32_t mine=0;
            #pragma unroll
            for(int j=0;j<End;j++)mine=sycl::max(mine,val[j]);
            const uint32_t best=max842<Second>(it,mine);
            #pragma unroll
            for(int j=0;j<End;j++)if(val[j]==best)val[j]=0;
            if(lane==0){
                const int selected=65535u-(best&65535u);
                const int original=col_base+(selected/16)*work+65535u-(candidates[selected]&65535u);
                rk[row*16+k]=(uint64_t(best>>16)<<32)|(0xfffffffeu-uint32_t(original));
            }
        }
    });
}

}

sycl::event df_topk(sycl::queue &q, const float *logits, int ld, int rows, int n, int col_base, void *scratch, const DfTopkWire *wire, uint64_t *keys) {
  if (rows < 1 || rows > kMaxRows || n < kDfTopK || ld < n) throw std::invalid_argument("df_topk: shape");
  const int chunks = (n + kTopkChunk - 1) / kTopkChunk;
  if (chunks * kDfTopK > kTopkItems * 8) throw std::invalid_argument("df_topk: too many columns");
  auto *ck = static_cast<uint64_t *>(scratch);                                // [rows][chunks][16]
  uint64_t *rk = ck + static_cast<size_t>(kMaxRows) * chunks * kDfTopK;       // [rows][16] this card's best
  static const int mode842=[](){
    const char *p=std::getenv("S842_DF_RANK");
    if(!p || !*p)return 0;
    char *end=nullptr;
    const long v=std::strtol(p,&end,10);
    if(!end || end==p || *end || v<0 || v>19)throw std::invalid_argument("S842_DF_RANK");
    if(!v)return 0;
    for(const int opt:{1, 14, 19})if(v==opt)return opt;
    throw std::invalid_argument("S842_DF_RANK untested configuration");
  }();
  const bool use842=mode842 && rows==8 && wire && !wire->peer2_inbox && n<=124160 &&
    col_base>=0 && col_base<=248320-n && q.is_in_order();
  if(use842) {
    static const bool show=[](int opt,int size){
      std::fprintf(stderr,"S842 draft rank=%d columns=%d TP2\n",opt,size);return true;
    }(mode842,n); (void)show;
    switch(mode842) {
    case 1:compact842<32,8,512,16>(q,logits,ld,rows,n,col_base,ck,rk);break;
    case 14:compact842<256,8,256,4>(q,logits,ld,rows,n,col_base,ck,rk);break;
    case 19:compact842<512,8,128,4>(q,logits,ld,rows,n,col_base,ck,rk);break;
    default:throw std::logic_error("S842_DF_RANK dispatch");
    }
  } else {
  // 1: per (row, chunk) the 16 best keys
  q.parallel_for<DfTopkChunks>(sycl::nd_range<1>(static_cast<size_t>(rows) * chunks * kTopkItems, kTopkItems), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), r = g / chunks, ch = g % chunks, lid = static_cast<int>(it.get_local_id(0));
    uint64_t v[kTopkPer];
#pragma unroll
    for (int i = 0; i < kTopkPer; ++i) {
      const int c = ch * kTopkChunk + i * kTopkItems + lid;
      v[i] = c < n ? make_key(logits[static_cast<size_t>(r) * ld + c], static_cast<uint32_t>(col_base + c)) : 0ull;
    }
    for (int k = 0; k < kDfTopK; ++k) {
      uint64_t mine = 0;
#pragma unroll
      for (int i = 0; i < kTopkPer; ++i) mine = v[i] > mine ? v[i] : mine;
      const uint64_t best = sycl::reduce_over_group(it.get_group(), mine, sycl::maximum<uint64_t>());
#pragma unroll
      for (int i = 0; i < kTopkPer; ++i)
        if (v[i] == best) v[i] = 0;  // keys are unique (the index part), zero never wins over a real key
      if (lid == 0) ck[(static_cast<size_t>(r) * chunks + ch) * kDfTopK + k] = best;
    }
  });
  // 2: per row the 16 best of its chunks' keys
  q.parallel_for<DfTopkRows>(sycl::nd_range<1>(static_cast<size_t>(rows) * kTopkItems, kTopkItems), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
    const int cand = chunks * kDfTopK;
    uint64_t v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = i * kTopkItems + lid;
      v[i] = e < cand ? ck[static_cast<size_t>(r) * cand + e] : 0ull;
    }
    for (int k = 0; k < kDfTopK; ++k) {
      uint64_t mine = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) mine = v[i] > mine ? v[i] : mine;
      const uint64_t best = sycl::reduce_over_group(it.get_group(), mine, sycl::maximum<uint64_t>());
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (v[i] == best) v[i] = 0;
      if (lid == 0) rk[static_cast<size_t>(r) * kDfTopK + k] = best;
    }
  });
  }
  // 3: the peer card's list through the mailbox (uncached, every word its own flag: head.cpp's pick merge) into pk
  uint64_t *pk = rk + static_cast<size_t>(kMaxRows) * kDfTopK;  // [rows][16] the peer's best (zero without a wire)
  const bool wired = wire != nullptr;
  if (!wired) return topk_merge_lists<DfTopkMergeLists>(q, rows, rk, pk, false, keys);
  const DfTopkWire w = *wire;
  if (!w.peer2_inbox) {  // two cards
    topk_exchange<DfTopkMerge>(q, w, rows, rk, pk, w.inbox, w.peer_inbox, true, w.spin_backoff);
    return topk_merge_lists<DfTopkMergeLists>(q, rows, rk, pk, true, keys);
  }
  // four cards: hop 1 with card ^ 1 into m1 (direct local VRAM with 0 backoff when hop1_inbox is set), hop 2 with
  // card ^ 2 (its own slots, the same parity: the step counter moves after hop 2)
  uint64_t *m1 = pk + static_cast<size_t>(kMaxRows) * kDfTopK;
  uint32_t *const h1_in = w.hop1_inbox ? w.hop1_inbox : w.inbox;
  topk_exchange<DfTopkMerge>(q, w, rows, rk, pk, h1_in, w.peer_inbox, false, w.hop1_inbox ? 0u : w.spin_backoff);
  topk_merge_lists<DfTopkMergeLists>(q, rows, rk, pk, true, m1);
  topk_exchange<DfTopkMerge2>(q, w, rows, m1, pk, w.inbox + kDfTopkWireWords, w.peer2_inbox + kDfTopkWireWords, true, w.spin_backoff);
  return topk_merge_lists<DfTopkMergeLists2>(q, rows, m1, pk, true, keys);
}

void df_topk_ref(const float *row, int n, int col_base, uint64_t *keys) {
  std::vector<uint64_t> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = make_key(row[i], static_cast<uint32_t>(col_base + i));
  std::partial_sort(v.begin(), v.begin() + kDfTopK, v.end(), std::greater<uint64_t>());
  std::copy(v.begin(), v.begin() + kDfTopK, keys);
}

// ---- selector -------------------------------------------------------------------------------------
sycl::event df_select(sycl::queue &q, int segs, int seg_rows, const uint64_t *keys, const float *hp, int rank, const df_bf16 *pred_cb, const df_bf16 *succ_cb,
                      const int32_t *anchors, int sub_k, int sub_s0, int32_t *drafts, const DraftNoiseRec *noise) {
  constexpr int kParts = 16, kItems = kDfTopK * kParts;
  if (segs < 1 || seg_rows < 2 || segs * seg_rows > kMaxRows || rank % kParts) throw std::invalid_argument("df_select: shape");
  const int per = rank / kParts;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(kItems), h);
    sycl::local_accessor<float, 1> score(sycl::range<1>(kDfTopK), h);
    sycl::local_accessor<int32_t, 1> pred(sycl::range<1>(1), h);
    h.parallel_for<DfSelectK>(sycl::nd_range<1>(static_cast<size_t>(segs) * kItems, kItems), [=](sycl::nd_item<1> it) {
      const int s = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int b = lid / kParts, p = lid % kParts;
      const DraftNoiseRec nz = noise ? noise[s] : DraftNoiseRec{};  // coupled drafts (inv_t > 0)
      if (lid == 0) pred[0] = anchors[s];
      sycl::group_barrier(it.get_group());
      for (int j = 1; j < seg_rows; ++j) {
        const int row = s * seg_rows + j;
        const uint64_t key = keys[static_cast<size_t>(row) * kDfTopK + b];
        const int32_t v = static_cast<int32_t>(0xFFFFFFFEu - static_cast<uint32_t>(key));
        const int32_t tok = sub_k > 0 && v >= sub_k ? v - sub_k + sub_s0 : v;
        const int32_t pr = pred[0];
        const bf16 *P = pred_cb + static_cast<size_t>(pr) * rank, *S = succ_cb + static_cast<size_t>(tok) * rank;
        const float *hr = hp + static_cast<size_t>(row) * rank;
        float acc = 0.f;
        for (int i = p * per; i < (p + 1) * per; ++i) acc += bfr(static_cast<float>(P[i]) * bfr(hr[i])) * static_cast<float>(S[i]);
        part[lid] = acc;
        sycl::group_barrier(it.get_group());
        if (lid < kDfTopK) {
          float t = 0.f;
          for (int i = 0; i < kParts; ++i) t += part[lid * kParts + i];
          const uint64_t kl = keys[static_cast<size_t>(row) * kDfTopK + lid];
          const uint32_t o = static_cast<uint32_t>(kl >> 32);
          const uint16_t bb = (o & 0x8000) ? static_cast<uint16_t>(o & 0x7fff) : static_cast<uint16_t>(~o & 0xffff);
          float sc = sycl::bit_cast<float>(static_cast<uint32_t>(bb) << 16) + t;
          if (nz.inv_t > 0.0f) {
            const int32_t vl = static_cast<int32_t>(0xFFFFFFFEu - static_cast<uint32_t>(kl));
            const int32_t tl = sub_k > 0 && vl >= sub_k ? vl - sub_k + sub_s0 : vl;
            sc = sc * nz.inv_t + util::gumbel(nz.key, nz.pos + static_cast<uint64_t>(j - 1), tl);
          }
          score[lid] = sc;
        }
        sycl::group_barrier(it.get_group());
        if (lid == 0) {
          int best = 0;
          for (int i = 1; i < kDfTopK; ++i)
            if (score[i] > score[best]) best = i;
          const uint64_t kb = keys[static_cast<size_t>(row) * kDfTopK + best];
          const int32_t vb = static_cast<int32_t>(0xFFFFFFFEu - static_cast<uint32_t>(kb));
          const int32_t tb = sub_k > 0 && vb >= sub_k ? vb - sub_k + sub_s0 : vb;
          pred[0] = tb;
          drafts[s * (seg_rows - 1) + j - 1] = tb;
        }
        sycl::group_barrier(it.get_group());
      }
    });
  });
}

void df_select_ref(int seg_rows, const uint64_t *keys, const float *hp, int rank, const uint16_t *pred_cb, const uint16_t *succ_cb, int32_t anchor, int sub_k,
                   int sub_s0, int32_t *drafts, const DraftNoiseRec *noise) {
  auto tok_of = [&](uint64_t key) {
    const auto v = static_cast<int32_t>(df_key_index(key));
    return sub_k > 0 && v >= sub_k ? v - sub_k + sub_s0 : v;
  };
  int32_t pred = anchor;
  for (int j = 1; j < seg_rows; ++j) {
    const uint64_t *kr = keys + static_cast<size_t>(j) * kDfTopK;
    const float *hr = hp + static_cast<size_t>(j) * rank;
    double best = -1e300;
    int32_t bt = -1;
    for (int b = 0; b < kDfTopK; ++b) {
      const int32_t t = tok_of(kr[b]);
      double a = 0;
      for (int i = 0; i < rank; ++i)
        a += static_cast<double>(bf16_value(bf16_bits(bf16_value(pred_cb[static_cast<size_t>(pred) * rank + i]) * bf16_value(bf16_bits(hr[i]))))) *
             bf16_value(succ_cb[static_cast<size_t>(t) * rank + i]);
      double sc = df_key_value(kr[b]) + a;
      if (noise && noise->inv_t > 0.0f)  // the device's fp32 form (score x inv_t + noise)
        sc = static_cast<float>(static_cast<float>(sc) * noise->inv_t) + util::gumbel(noise->key, noise->pos + static_cast<uint64_t>(j - 1), t);
      if (sc > best) best = sc, bt = t;
    }
    drafts[j - 1] = pred = bt;
  }
}

// ---- DDTree: the best-first draft tree ----
sycl::event df_tree(sycl::queue &q, int segs, int seg_rows, const uint64_t *keys, const float *hp, int rank, const bf16 *pred_cb, const bf16 *succ_cb,
                    const int32_t *anchors, int sub_k, int sub_s0, int budget, float cut, int32_t *tree, float inv_temp) {
  constexpr int kParts = 16, kItems = kDfTopK * kParts, kN = kTreeRows;
  if (segs < 1 || seg_rows < 2 || segs * seg_rows > kMaxRows || rank % kParts || budget < 1 || budget >= kN) throw std::invalid_argument("df_tree: shape");
  const int per = rank / kParts, D = seg_rows - 1;
  const float lcut = cut > 0.f ? sycl::log(cut) : -std::numeric_limits<float>::infinity();
  const float tscale = inv_temp;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(kItems), h);
    sycl::local_accessor<float, 1> score(sycl::range<1>(kDfTopK), h);
    sycl::local_accessor<int32_t, 1> ctok(sycl::range<1>(kN * kDfTopK), h);  // node i's candidates, best first
    sycl::local_accessor<float, 1> clp(sycl::range<1>(kN * kDfTopK), h);
    sycl::local_accessor<float, 1> clp1(sycl::range<1>(kN * kDfTopK), h);  // the cut's lp (temperature 1)
    sycl::local_accessor<float, 1> score1(sycl::range<1>(kDfTopK), h);
    sycl::local_accessor<int32_t, 1> ntok(sycl::range<1>(kN), h), npar(sycl::range<1>(kN), h), ndep(sycl::range<1>(kN), h), nnext(sycl::range<1>(kN), h);
    sycl::local_accessor<float, 1> nw(sycl::range<1>(kN), h), nw1(sycl::range<1>(kN), h);
    sycl::local_accessor<int32_t, 1> ctl(sycl::range<1>(2), h);  // [0] the node whose candidates come next (-1 none), [1] nodes
    h.parallel_for<DfTreeK>(sycl::nd_range<1>(static_cast<size_t>(segs) * kItems, kItems), [=](sycl::nd_item<1> it) {
      const int s = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int b = lid / kParts, p = lid % kParts;
      auto tok_of = [&](uint64_t key) {
        const int32_t v = static_cast<int32_t>(0xFFFFFFFEu - static_cast<uint32_t>(key));
        return sub_k > 0 && v >= sub_k ? v - sub_k + sub_s0 : v;
      };
      auto val_of = [&](uint64_t key) {
        const uint32_t o = static_cast<uint32_t>(key >> 32);
        const uint16_t bb = (o & 0x8000) ? static_cast<uint16_t>(o & 0x7fff) : static_cast<uint16_t>(~o & 0xffff);
        return sycl::bit_cast<float>(static_cast<uint32_t>(bb) << 16);
      };
      if (lid == 0) ntok[0] = anchors[s], npar[0] = -1, ndep[0] = 0, nnext[0] = 0, nw[0] = 0.f, nw1[0] = 0.f, ctl[0] = 0, ctl[1] = 1;
      sycl::group_barrier(it.get_group());
      for (;;) {
        const int node = ctl[0];
        sycl::group_barrier(it.get_group());  // every item read the word before item 0 rewrites it
        if (node >= 0) {  // node's 16 candidates (df_select's score, bit for bit), log-softmax, best first
          const int row = s * seg_rows + ndep[node] + 1;
          const uint64_t key = keys[static_cast<size_t>(row) * kDfTopK + b];
          const int32_t tok = tok_of(key), pr = ntok[node];
          const bf16 *P = pred_cb + static_cast<size_t>(pr) * rank, *S = succ_cb + static_cast<size_t>(tok) * rank;
          const float *hr = hp + static_cast<size_t>(row) * rank;
          float acc = 0.f;
          for (int i = p * per; i < (p + 1) * per; ++i) acc += bfr(static_cast<float>(P[i]) * bfr(hr[i])) * static_cast<float>(S[i]);
          part[lid] = acc;
          sycl::group_barrier(it.get_group());
          if (lid < kDfTopK) {
            float t = 0.f;
            for (int i = 0; i < kParts; ++i) t += part[lid * kParts + i];
            score1[lid] = val_of(keys[static_cast<size_t>(row) * kDfTopK + lid]) + t;
            score[lid] = score1[lid] * tscale;  // the tree's temperature
          }
          sycl::group_barrier(it.get_group());
          if (lid < kDfTopK) {
            float mx = score[0];
            for (int i = 1; i < kDfTopK; ++i) mx = sycl::fmax(mx, score[i]);
            float se = 0.f;
            for (int i = 0; i < kDfTopK; ++i) se += sycl::exp(score[i] - mx);
            const float me = score[lid];
            int rk = 0;
            for (int i = 0; i < kDfTopK; ++i) rk += score[i] > me || (score[i] == me && i < lid);
            ctok[node * kDfTopK + rk] = tok_of(keys[static_cast<size_t>(row) * kDfTopK + lid]);
            clp[node * kDfTopK + rk] = me - mx - sycl::log(se);
            if (cut > 0.f) {  // the cut's weights at temperature 1 (the same order: rk)
              float mx1 = score1[0];
              for (int i = 1; i < kDfTopK; ++i) mx1 = sycl::fmax(mx1, score1[i]);
              float se1 = 0.f;
              for (int i = 0; i < kDfTopK; ++i) se1 += sycl::exp(score1[i] - mx1);
              clp1[node * kDfTopK + rk] = score1[lid] - mx1 - sycl::log(se1);
            }
          }
          sycl::group_barrier(it.get_group());
        }
        if (lid == 0) {  // the frontier's best joins the tree
          const int n = ctl[1];
          int bi = -1;
          float bw = 0.f;
          float bw1 = 0.f;
          if (n - 1 < budget)
            for (int i = 0; i < n; ++i)
              if (ndep[i] < D && nnext[i] < kDfTopK) {
                const float w = nw[i] + clp[i * kDfTopK + nnext[i]];
                const float w1 = cut > 0.f ? nw1[i] + clp1[i * kDfTopK + nnext[i]] : 0.f;
                if (w1 >= lcut && (bi < 0 || w > bw)) bi = i, bw = w, bw1 = w1;  // the cut filters the frontier
              }
          if (bi < 0) {
            ctl[0] = -2;
          } else {
            ntok[n] = ctok[bi * kDfTopK + nnext[bi]], npar[n] = bi, ndep[n] = ndep[bi] + 1, nnext[n] = 0, nw[n] = bw, nw1[n] = bw1;
            ++nnext[bi];
            ctl[0] = ndep[n] < D ? n : -1;
            ctl[1] = n + 1;
          }
        }
        sycl::group_barrier(it.get_group());
        if (ctl[0] == -2) break;
      }
      if (lid < kN) {
        const int n = ctl[1] - 1;
        int32_t *o = tree + static_cast<size_t>(s) * kDfTreeInts;
        if (lid == 0) o[0] = n;
        o[1 + lid] = lid < n ? ntok[lid + 1] : 0;
        o[1 + kN + lid] = lid < n ? npar[lid + 1] : 0;
      }
    });
  });
}

class DfCoupled842;
// The successor distribution depends only on (depth, predecessor).
// Seven proposals therefore need at most 1 + 6*16 conditional distributions.
// Keep the original 16x16 summation order, arithmetic and strict tie breaks.
namespace spread270 {
constexpr int Heads=97, Width=16, Slots=8, Rank=256;
static_assert(kDfTopK==Width && kTreeRows>=8);
inline int token(uint64_t key,int sub_k,int sub_s0){
    int v=int(0xfffffffeu-uint32_t(key));
    return sub_k>0 && v>=sub_k?v-sub_k+sub_s0:v;
}
inline float value(uint64_t key){
    uint32_t o=uint32_t(key>>32);
    return sycl::bit_cast<float>(((o&0x8000)?(o&0x7fffu):(~o&0xffffu))<<16);
}
template<int M>class Matrix;
template<bool Stage,bool Trim>class Select;
template<int Mode>
sycl::event prepare(sycl::queue &q,const uint64_t* keys,const float *hp,
                   const bf16* pred,const bf16* succ,const int32_t* anchor,
                   int sub_k,int sub_s0,float inv_temp,float *buf) {
    constexpr int stride=(Mode&1)?17:16;
    constexpr bool warp=Mode&2;
    return q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> part(sycl::range<1>(warp?1:stride*16),h);
        sycl::local_accessor<float,1> scores(sycl::range<1>(16),h);
        h.parallel_for<Matrix<Mode>>(sycl::nd_range<1>(Heads*256,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int g=it.get_group(0),i=it.get_local_id(0),b=i/16,p=i%16;
            const int d=g?1+(g-1)/16:0;
            int prev=g?token(keys[16+g-1],sub_k,sub_s0):*anchor;
            uint64_t key=keys[(d+1)*16+b];
            const int t=token(key,sub_k,sub_s0);
            const bf16* P=pred+prev*Rank+p*16;
            const bf16* S=succ+t*Rank+p*16;
            const float* H=hp+(d+1)*Rank+p*16;
            float a=0.f;
            if constexpr(Mode&8){
                #pragma unroll
                for(int j=0;j<16;++j)a+=bfr(float(P[j])*bfr(H[j]))*float(S[j]);
            }else{
                #pragma unroll 4
                for(int j=0;j<16;++j)a+=bfr(float(P[j])*bfr(H[j]))*float(S[j]);
            }
            if constexpr(warp){
                float z=0.f;
                #pragma unroll
                for(int j=0;j<16;++j)z+=sycl::select_from_group(it.get_sub_group(),a,j);
                if(!p)scores[b]=(value(key)+z)*inv_temp;
            }else{
                part[b*stride+p]=a;
                sycl::group_barrier(it.get_group());
                if(i<16){
                    float z=0.f;
                    #pragma unroll
                    for(int j=0;j<16;++j)z+=part[i*stride+j];
                    scores[i]=(value(keys[(d+1)*16+i])+z)*inv_temp;
                }
            }
            sycl::group_barrier(it.get_group());
            if constexpr(Mode&16) {
                if(i<16) {
                    auto sg=it.get_sub_group();
                    float mine=scores[i];
                    buf[2048+g*16+i]=mine;
                    float mx=sycl::reduce_over_group(sg,mine,sycl::maximum<float>());
                    int first=sycl::reduce_over_group(sg,mine==mx?i:16,sycl::minimum<int>());
                    float next=sycl::reduce_over_group(sg,i==first?-1.e30f:mine,sycl::maximum<float>());
                    float prior=value(keys[(d+1)*16+i]),best=value(keys[(d+1)*16]);
                    float after=sycl::reduce_over_group(sg,sycl::exp(.8f*(mine-mx)),sycl::plus<float>());
                    float before=sycl::reduce_over_group(sg,sycl::exp(.8f*(prior-best)),sycl::plus<float>());
                    if(!i){
                        buf[4000+4*g]=mx;
                        buf[4001+4*g]=sycl::clamp(mx-next,0.f,8.f);
                        buf[4002+4*g]=float(first);
                        buf[4003+4*g]=sycl::log(before/after);
                    }
                }
                return;
            }
            if(i<16) {
                const float me=scores[i];
                int rank=0;
                float mx=scores[0];
                #pragma unroll
                for(int c=0;c<16;++c) {
                    const float v=scores[c];
                    rank+=v>me || (v==me && c<i);
                    mx=sycl::fmax(mx,v);
                }
                float norm=0.f;
                #pragma unroll
                for(int c=0;c<16;++c)norm+=sycl::exp(scores[c]-mx);
                if(rank<Slots) {
                    buf[g*Slots+rank]=me-mx-sycl::log(norm);
                    buf[Heads*Slots+g*Slots+rank]=float(i);
                }
            }
        });
    });
}

template<bool Stage,bool Trim=false>
sycl::event select_tree(sycl::queue& q,const uint64_t* keys,const float* buf,
                        int sub_k,int sub_s0,int32_t* out,float cutoff=0.f){
    constexpr int G=Stage?128:16,H=Heads*Slots;
    return q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> local(sycl::range<1>(Stage?H*2:1),h);
        sycl::local_accessor<int32_t,1> word(sycl::range<1>(Stage?112:1),h);
        h.parallel_for<Select<Stage,Trim>>(sycl::nd_range<1>(G,G),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int lane=it.get_local_id(0);
            auto sg=it.get_sub_group();
            if constexpr(Stage){
                for(int j=lane;j<2*H;j+=G)local[j]=buf[j];
                if(lane<112)word[lane]=token(keys[lane+16],sub_k,sub_s0);
                sycl::group_barrier(it.get_group());
                if(lane>=16)return;
            }
            int row=0,index=0,depth=0,col=0,parent=0;
            int real270=Trim?2:7;
            float prob=0.f;
            #pragma unroll 1
            for(int count=1;count<=7;++count) {
                const int j=row*Slots+index;
                const float lp=Stage?local[j]:buf[j];
                const int k=int(Stage?local[j+H]:buf[j+H]);
                const float p=lane<count?prob+lp:-std::numeric_limits<float>::infinity();
                const float best=sycl::reduce_over_group(sg,p,sycl::maximum<float>());
                const int id=sycl::reduce_over_group(sg,p==best?lane:16,sycl::minimum<int>());
                if constexpr(Trim)if(best>=cutoff&&count==real270+1)++real270;
                const int pos=sycl::select_from_group(sg,depth*16+k,id);
                if(lane==id)++index;
                if(lane==count){
                    parent=id;
                    col=pos;
                    depth=1+pos/16;
                    // The seventh child will never be expanded.
                    row=count==7?0:1+pos;
                    prob=best;
                }
            }
            if(!lane)out[0]=real270;
            for(int j=lane;j<kTreeRows;j+=16){
                const int tok=Stage?word[col]:token(keys[16+col],sub_k,sub_s0);
                if(j>=1&&j<=7) {
                    out[j]=j<=real270?tok:0;
                    out[kTreeRows+j]=j<=real270?parent:0;
                }
                if(j>=7){
                    out[1+j]=0;
                    out[1+kTreeRows+j]=0;
                }
            }
        });
    });
}
template<int Mode>
sycl::event plan(sycl::queue& q,const uint64_t* keys,const float* hp,const bf16* pred,
                 const bf16* succ,const int32_t* anchor,int sub_k,int sub_s0,
                 int32_t* out,float inv_temp,float* buf) {
    prepare<Mode&~4>(q,keys,hp,pred,succ,anchor,sub_k,sub_s0,inv_temp,buf);
    return select_tree<bool(Mode&4)>(q,keys,buf,sub_k,sub_s0,out);
}
}

// Conditional proposal calibration. These scores determine the proposed
// tree only. Sampling and verification are performed by the target model.
namespace spread270 {
// Coefficients from the 72 synthetic U prompts only. Source logs/win316.look.json
// SHA256 01ba0f79e47e2a8846d60a3fe826e57faa32684d844a9d63fc050dbc53a336c0
constexpr float local_policy[6][32]={
    {8.3562428138e-01f,6.2390589752e-01f,0.0000000000e+00f,-3.9187172510e-02f,-1.4732936366e-01f,1.5060833650e+00f,1.0062829106e+00f,-2.4735850547e-01f,6.8878466544e-02f,1.2751658660e-01f,2.3647211759e-02f,0.0000000000e+00f,0.0000000000e+00f,0.0000000000e+00f,0.0000000000e+00f,0.0000000000e+00f,-5.3248227450e-02f,-1.5617604792e-01f,3.9986448559e-02f,2.6170777743e-02f,5.5230953294e-02f,-1.3058746881e-01f,-9.7539470719e-02f,-1.4301135013e-01f,1.6625857366e-02f,0.0000000000e+00f,1.9127487990e-02f,0.0000000000e+00f,2.7781443893e-01f,-1.0161901200e-01f,0.0000000000e+00f,-1.0121667301e+00f},
    {6.0064111016e-01f,5.5711725655e-01f,0.0000000000e+00f,2.4689014906e-02f,-1.1232708672e-01f,1.9309884501e+00f,7.9106557116e-01f,-2.1489176742e-01f,-1.2190821790e-01f,3.6221153083e-01f,8.9704384954e-02f,0.0000000000e+00f,0.0000000000e+00f,0.0000000000e+00f,-1.1735162982e-01f,-5.9173524052e-02f,9.1195251893e-02f,-1.9544487363e-01f,-2.4233021125e-02f,2.7684559692e-02f,7.4454752446e-02f,-1.1972478073e-01f,-1.0791641162e-01f,-2.2058682469e-01f,-1.6040011543e-01f,-6.1982528359e-02f,1.0866345925e-01f,0.0000000000e+00f,8.1107389765e-02f,-3.1315903089e-01f,-2.3177667990e-01f,-9.3098845009e-01f},
    {4.0890758346e-01f,3.8073721304e-01f,0.0000000000e+00f,8.6806393549e-02f,-1.5179746477e-01f,2.9772624719e+00f,8.7189671939e-01f,-3.1632133163e-01f,-1.4439983111e-01f,5.0265394822e-01f,8.4801186022e-02f,0.0000000000e+00f,0.0000000000e+00f,0.0000000000e+00f,-1.3872455670e-01f,5.8610763407e-02f,-9.2632706539e-03f,2.7117207331e-02f,-1.8148149462e-02f,6.4706194333e-03f,4.4647126035e-02f,-1.2878206118e-01f,5.8590854346e-02f,-1.7446930851e-01f,-1.8282251010e-01f,6.7713279039e-02f,1.3874425312e-01f,0.0000000000e+00f,-2.6158052023e-02f,-2.9540634988e-01f,-3.3390240629e-01f,-1.6541416643e-02f},
    {8.5684395270e-01f,7.0121146025e-01f,1.3519585197e-01f,4.1197425729e-03f,-3.2390558867e-02f,1.4699267097e+00f,9.3221230111e-01f,-2.3216621833e-01f,-1.4500976529e-01f,1.1652671167e-01f,2.1319168379e-02f,2.5825459277e-01f,3.0817608656e-02f,1.0097256430e-01f,0.0000000000e+00f,0.0000000000e+00f,1.0900398714e-01f,-2.1849968542e-01f,6.0289486752e-02f,2.0423358123e-02f,5.7391494155e-03f,-6.8623230532e-02f,-8.5790890790e-02f,-1.8007090978e-01f,1.1700244347e-01f,0.0000000000e+00f,1.7479006750e-02f,4.3455809560e-02f,2.3882192755e-01f,-1.5080928669e-01f,0.0000000000e+00f,-9.3985341933e-01f},
    {6.5037184243e-01f,5.4893774435e-01f,4.1753935342e-02f,2.0802071668e-02f,-8.4587167105e-02f,2.1244801106e+00f,8.8975941314e-01f,-3.3651576523e-01f,-1.0425463911e-01f,3.0782930800e-01f,3.6441166698e-02f,2.4616967649e-01f,1.2263802746e-01f,1.1701513992e-01f,-6.9338342241e-02f,-3.6998697369e-02f,-4.7982505279e-03f,-9.1183196651e-02f,6.3875641697e-03f,6.5955546674e-03f,1.0523421216e-01f,-2.7055424729e-01f,-2.4949195497e-02f,-9.3024896670e-02f,-1.5125013181e-01f,7.0708806108e-03f,9.2348792401e-02f,2.6841815577e-02f,1.8688441871e-01f,-2.9005873210e-01f,-2.5212801637e-01f,-1.1244801106e+00f},
    {3.9704779105e-01f,4.1230549504e-01f,4.8858086590e-02f,7.5958582912e-02f,-2.1043964992e-01f,2.8831497218e+00f,7.6287024980e-01f,-1.6967838245e-01f,-6.4133421669e-02f,5.6097339173e-01f,8.9955786381e-02f,2.5858516838e-01f,-1.4180745238e-01f,-3.4392884577e-02f,-9.8355891787e-02f,4.6254874983e-02f,-5.8105139420e-02f,9.7354824044e-02f,-2.2310697421e-02f,1.2021444739e-02f,8.1455591969e-02f,-1.6620838634e-01f,-1.9019148289e-04f,-1.7350545594e-01f,-2.1548797737e-01f,1.6849050811e-02f,6.3150600023e-02f,-8.9983216732e-02f,-3.7308984042e-02f,-3.4207739577e-01f,-2.8202013972e-01f,2.5199590501e-02f},
};

class Estimate;
inline sycl::event score_tree(sycl::queue& q,const uint64_t* keys,int sub_k,int sub_s0,
                             float* buf,const DraftNoiseRec* noise,int policy) {
    return q.submit([&](sycl::handler &h){
        h.parallel_for<Estimate>(sycl::nd_range<1>(16*Heads,16),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg=it.get_sub_group();
            const int row=it.get_group(0),j=it.get_local_id(0);
            const int d=row?2+(row-1)/16:1;
            const auto nz=*noise;
            bool sampled=nz.inv_t>0.f;
            bool apply=sampled?((policy&1)&&nz.inv_t>=1.f&&nz.inv_t<=2.f):bool(policy&2);
            auto* prior=keys+16*d;
            const float raw=buf[2048+16*row+j];
            const auto key=prior[j];
            const float best=value(prior[0]),b=value(key);
            float score=.8f*raw,miss=0.f,blend=(policy&4)?.55f:1.f;
            if(apply) {
                int parent=row?(row-1)%16:0;
                const auto* pc=prior-16;
                const float delta=d>1?sycl::clamp(value(pc[parent])-value(pc[0]),-6.f,0.f):0.f;
                const float margin=d>1?sycl::clamp(value(pc[0])-value(pc[1]),0.f,8.f):0.f;
                const float gap=sycl::clamp(best-value(prior[1]),0.f,8.f);
                const float top=buf[4000+row*4],clead=buf[4001+row*4];
                const float x=b-best,v=raw-b,r=sycl::clamp(raw-top,-10.f,0.f);
                const float a=j==0,p=j==int(buf[4002+row*4]);
                const int tok=token(key,sub_k,sub_s0);
                const float g=sampled?sycl::clamp(util::gumbel(nz.key,nz.pos+uint64_t(d-1),tok),-17.f,17.f)/nz.inv_t:0.f;
                float evidence=0.f,link=0.f,npeak=0.f,nmass=0.f;
                if(d<7) {
                    int next=1+(d-1)*16+j;
                    float nn=buf[4000+next*4],xx=value(prior[16]);
                    npeak=buf[4001+next*4];
                    nmass=buf[4003+next*4];
                    evidence=sycl::clamp(nn-xx-1.25f*nmass,-6.f,6.f);
                    link=sycl::clamp(buf[2048+16*next]-xx,-6.f,6.f);
                }
                const float* w=local_policy[(sampled?3:0)+(d<3?d-1:2)];
                float z=w[0]*x+w[1]*v+w[2]*g+w[3]*sycl::clamp(x,-2.f,0.f)+w[4]*a+
                      w[8]*p+w[9]*r+w[10]*sycl::clamp(r,-2.f,0.f)+w[11]*sycl::clamp(g,-1.f,1.5f)+
                      .25f*(w[12]*r*g+w[13]*g*clead+w[14]*delta*v+w[15]*margin*v+w[16]*gap*p+w[17]*clead*a)+
                      w[18]*evidence+w[19]*link+w[20]*npeak+w[21]*nmass+w[22]*nmass*r*.25f+
                      w[23]*sycl::clamp(v,-2.f,2.f)+w[24]*sycl::fabs(v)+w[25]*delta*r*.25f+
                      (w[26]*r+w[27]*g)*(d*.15f);
                score=(1.f-blend)*.8f*(x+v)+blend*z;
                miss=w[5]+w[6]*sycl::fmax(-9.f,value(prior[15])-best)+w[7]*sycl::fmax(-4.f,value(prior[1])-best)+
                     w[28]*sycl::clamp(top-best,-4.f,4.f)+w[29]*clead+w[30]*delta+w[31]*(d-3.f);
            }
            float mx=sycl::reduce_over_group(sg,score,sycl::maximum<float>());
            float e=sycl::exp(score-mx),norm=0.f;
            int n=0;
            #pragma unroll
            for(int k=0;k<16;++k){
                float y=sycl::select_from_group(sg,score,k);
                n+=(y>score || (y==score && k<j));
                norm+=sycl::select_from_group(sg,e,k);
            }
            if(apply)norm+=blend*sycl::exp(miss-mx);
            if(n<Slots){
                buf[row*Slots+n]=score-mx-sycl::log(norm);
                buf[Heads*Slots+row*Slots+n]=float(j);
            }
        });
    });
}
inline sycl::event calibrated(sycl::queue& q,const uint64_t* keys,const float* hp,const bf16* pred,
                 const bf16* succ,const int32_t* anchor,int sub_k,int sub_s0,
                 int32_t* out,float* buf,const DraftNoiseRec* nz,int policy,float cutoff) {
    prepare<26>(q,keys,hp,pred,succ,anchor,sub_k,sub_s0,1.f,buf);
    score_tree(q,keys,sub_k,sub_s0,buf,nz,policy);
    if(cutoff<0.f)return select_tree<false,true>(q,keys,buf,sub_k,sub_s0,out,cutoff);
    return select_tree<false>(q,keys,buf,sub_k,sub_s0,out);
}
}

sycl::event df_tree842(sycl::queue &q, int segs, int seg_rows, const uint64_t *keys, const float *hp, int rank, const bf16 *pred_cb, const bf16 *succ_cb,
                    const int32_t *anchors, int sub_k, int sub_s0, int budget, float cut, int32_t *tree, float inv_temp, const DraftNoiseRec *noise, float *buffer270) {
  struct Tuning{float amount,sampled,depth,calG,calS;};
  static const Tuning opts=[](){
    auto read=[](const char*name,float lo,float hi){
      const char *s=std::getenv(name);
      if(!s)return 0.f;
      char* end=nullptr;
      const float v=std::strtof(s,&end);
      if(!end || end==s || *end || !(v>=lo && v<=hi))
        throw std::invalid_argument(name);
      return v;
    };
    const float amount=read("S842_DF_COUPLING",0.f,1.5f);
    const float sampled=read("S842_DF_SAMPLED_TEMP",0.f,4.f);
    const float depth=read("S842_DF_TREE_STEP",-.25f,.25f);
    std::fprintf(stderr,"S842 tree coupling=%.3f sampled_temp=%.3f depth_step=%.3f\n",amount,sampled,depth);
    const float g=read("S842_CAL_GREEDY",0.f,1.f);
    const float a=read("S842_CAL_SAMPLED",0.f,1.f);
    if((g>0.f||a>0.f)&&(amount!=0.f||sampled!=0.f||depth!=0.f))
      throw std::invalid_argument("S842 conditional calibration conflicts with manual tree parameters");
    return Tuning{amount,sampled,depth,g,a};
  }();
  const auto tune=opts;
  static const bool fast270=[](){
      const char* a=std::getenv("S842_DF_MATRIX");
      if(!a||!*a||(a[0]=='0'&&!a[1]))return false;
      if(a[0]!='1'||a[1])throw std::invalid_argument("S842_DF_MATRIX expects 0 or 1");
      return true;
  }();
  if(fast270 && buffer270 && segs==1 && seg_rows==8 && budget==7 &&
     rank==256 && cut==0.f && tune.amount==0.f && tune.sampled==0.f &&
     tune.depth==0.f && tune.calG==0.f && tune.calS==0.f){
      if(!q.is_in_order())throw std::logic_error("tree matrix requires ordered queue");
      static const bool flag=[](){std::fprintf(stderr,"S842_DF_MATRIX=1 distributions=97 slots=7\n");return true;}();
      (void)flag;
      static const int policy270=[](){
          const char* v=std::getenv("S842_POLICY");
          if(!v||!*v)return 0;
          if(v[1]||v[0]<'0'||v[0]>'7'||*v=='4')throw std::invalid_argument("S842_POLICY=0..3 or 5..7");
          if(*v!='0')std::fprintf(stderr,"S842_POLICY=%s U72 conditional proposal\n",v);
          return int(*v-'0');
      }();
      if(policy270){
          if(!noise||sycl::fabs(inv_temp-.8f)>1e-6f)throw std::invalid_argument("policy needs draft noise + 1.25");
          static const float clip270=[](){
              const char* v=std::getenv("S842_MIN_MASS");
              if(!v||!*v)return 0.f;
              char* end=nullptr;
              long cut=std::strtol(v,&end,10);
              if(!end||*end||cut<0||cut>250)throw std::invalid_argument("S842_MIN_MASS expects 0..250 per thousand");
              if(!cut)return 0.f;
              std::fprintf(stderr,"S842_MIN_MASS=%ld minimum=2\n",cut);
              return std::log(float(cut)*.001f);
          }();
          return spread270::calibrated(q,keys,hp,pred_cb,succ_cb,anchors,sub_k,sub_s0,tree,buffer270,noise,policy270,clip270);
      }
      return spread270::plan<10>(q,keys,hp,pred_cb,succ_cb,anchors,sub_k,sub_s0,tree,inv_temp,buffer270);
  }
  if((tune.amount==0.f && tune.sampled==0.f && tune.depth==0.f && tune.calG==0.f && tune.calS==0.f) ||
     seg_rows!=8 || budget!=7 || rank!=256 || !noise || cut!=0.f)
    return df_tree(q,segs,seg_rows,keys,hp,rank,pred_cb,succ_cb,anchors,sub_k,sub_s0,budget,cut,tree,inv_temp);
  if(tune.calG>0.f || tune.calS>0.f){
    static bool once842=[](float g,float a) {
      std::fprintf(stderr,"S842 conditional tree G=%.4f S=%.4f split=U\n",g,a);
      return true;
    }(tune.calG,tune.calS);(void)once842;
  }
  constexpr int kParts = 16, kItems = kDfTopK * kParts, kN = kTreeRows;
  if (segs < 1 || seg_rows < 2 || segs * seg_rows > kMaxRows || rank % kParts || budget < 1 || budget >= kN) throw std::invalid_argument("df_tree: shape");
  const int per = rank / kParts, D = seg_rows - 1;
  const float lcut = cut > 0.f ? sycl::log(cut) : -std::numeric_limits<float>::infinity();
  const float tscale = inv_temp;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(kItems), h);
    sycl::local_accessor<float, 1> offset842(sycl::range<1>(7*kDfTopK),h);
    sycl::local_accessor<float, 1> missing842(sycl::range<1>(7),h);
    sycl::local_accessor<float, 1> slope842(sycl::range<1>(7),h);
    sycl::local_accessor<float, 1> score(sycl::range<1>(kDfTopK), h);
    sycl::local_accessor<int32_t, 1> ctok(sycl::range<1>(kN * kDfTopK), h);  // node i's candidates, best first
    sycl::local_accessor<float, 1> clp(sycl::range<1>(kN * kDfTopK), h);
    sycl::local_accessor<float, 1> clp1(sycl::range<1>(kN * kDfTopK), h);  // the cut's lp (temperature 1)
    sycl::local_accessor<float, 1> score1(sycl::range<1>(kDfTopK), h);
    sycl::local_accessor<int32_t, 1> ntok(sycl::range<1>(kN), h), npar(sycl::range<1>(kN), h), ndep(sycl::range<1>(kN), h), nnext(sycl::range<1>(kN), h);
    sycl::local_accessor<float, 1> nw(sycl::range<1>(kN), h), nw1(sycl::range<1>(kN), h);
    sycl::local_accessor<int32_t, 1> ctl(sycl::range<1>(2), h);  // [0] the node whose candidates come next (-1 none), [1] nodes
    h.parallel_for<DfCoupled842>(sycl::nd_range<1>(static_cast<size_t>(segs) * kItems, kItems), [=](sycl::nd_item<1> it) {
      const int s = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int b = lid / kParts, p = lid % kParts;
      auto tok_of = [&](uint64_t key) {
        const int32_t v = static_cast<int32_t>(0xFFFFFFFEu - static_cast<uint32_t>(key));
        return sub_k > 0 && v >= sub_k ? v - sub_k + sub_s0 : v;
      };
      auto val_of = [&](uint64_t key) {
        const uint32_t o = static_cast<uint32_t>(key >> 32);
        const uint16_t bb = (o & 0x8000) ? static_cast<uint16_t>(o & 0x7fff) : static_cast<uint16_t>(~o & 0xffff);
        return sycl::bit_cast<float>(static_cast<uint32_t>(bb) << 16);
      };
      // Each position uses its target sampler counter. A branch's
      // candidate ID is independent of the proposed parent at this depth.
      const auto nz=noise[s];
      const bool sampled=nz.inv_t>0.f;
      const float blend842=sampled?((nz.inv_t>=1.f&&nz.inv_t<=2.f)?tune.calS:0.f):tune.calG;
      const float baseTemp=(sampled && tune.sampled>0.f)?tune.sampled:1.f/tscale;
      if(lid<7*kDfTopK) {
        float extra=0.f;
        if(sampled && tune.amount>0.f){
          const int candidate=tok_of(keys[static_cast<size_t>(s*seg_rows+1)*kDfTopK+lid]);
          const auto z=util::gumbel(nz.key,nz.pos+static_cast<uint64_t>(lid/kDfTopK),candidate);
          extra=(tune.amount/nz.inv_t)*sycl::clamp(z,-17.f,17.f);
        }
        if(blend842>0.f) {
          const float table[6][8]={
            {9.166152816e-01f,5.504598840e-01f,0.000000000e+00f,1.275310484e-01f,-2.697532977e-01f,2.772817467e+00f,9.198868652e-01f,-7.421327022e-02f},
            {8.860113477e-01f,5.648023224e-01f,0.000000000e+00f,2.309354560e-01f,-2.856228085e-01f,3.087010963e+00f,7.743103984e-01f,7.443486003e-02f},
            {8.459801123e-01f,5.530068272e-01f,0.000000000e+00f,2.391893301e-01f,-2.614297445e-01f,4.460135069e+00f,9.964372511e-01f,-3.091994442e-02f},
            {9.366681788e-01f,5.650455039e-01f,3.129518383e-01f,1.034812710e-01f,-1.959641376e-01f,2.647754293e+00f,8.535423137e-01f,-9.906991717e-03f},
            {8.746222082e-01f,5.472427266e-01f,1.845099773e-01f,2.036496775e-01f,-2.537843661e-01f,3.351295792e+00f,8.651296714e-01f,-4.470354958e-02f},
            {8.532050703e-01f,5.596867682e-01f,1.820437485e-01f,2.303672432e-01f,-2.840801589e-01f,4.393116048e+00f,9.188963602e-01f,1.232913787e-01f}
          };
          const int d=lid/kDfTopK,c=lid%kDfTopK;
          const float* weight=table[(sampled?3:0)+sycl::min(2,d)];
          auto keys0=keys+static_cast<size_t>(s*seg_rows+d+1)*kDfTopK;
          const float base=val_of(keys0[0]),x=val_of(keys0[c])-base;
          const float g=sampled?sycl::clamp(util::gumbel(nz.key,nz.pos+static_cast<uint64_t>(d),tok_of(keys0[c])),-17.f,17.f)/nz.inv_t:0.f;
          const float old=(1.f-blend842)*.8f;
          const float v=weight[0]*x+weight[2]*g+weight[3]*sycl::clamp(x,-2.f,0.f)+(c==0?weight[4]:0.f);
          offset842[lid]=old*x+blend842*v;
          if(!c) {
            slope842[d]=old+blend842*weight[1];
            missing842[d]=weight[5]+weight[6]*sycl::fmax(-9.f,val_of(keys0[kDfTopK-1])-base)+
                          weight[7]*sycl::fmax(-4.f,val_of(keys0[1])-base);
          }
        }else offset842[lid]=extra;
      }
      if (lid == 0) ntok[0] = anchors[s], npar[0] = -1, ndep[0] = 0, nnext[0] = 0, nw[0] = 0.f, nw1[0] = 0.f, ctl[0] = 0, ctl[1] = 1;
      sycl::group_barrier(it.get_group());
      for (;;) {
        const int node = ctl[0];
        sycl::group_barrier(it.get_group());  // every item read the word before item 0 rewrites it
        if (node >= 0) {  // node's 16 candidates (df_select's score, bit for bit), log-softmax, best first
          const int row = s * seg_rows + ndep[node] + 1;
          const uint64_t key = keys[static_cast<size_t>(row) * kDfTopK + b];
          const int32_t tok = tok_of(key), pr = ntok[node];
          const bf16 *P = pred_cb + static_cast<size_t>(pr) * rank, *S = succ_cb + static_cast<size_t>(tok) * rank;
          const float *hr = hp + static_cast<size_t>(row) * rank;
          float acc = 0.f;
          for (int i = p * per; i < (p + 1) * per; ++i) acc += bfr(static_cast<float>(P[i]) * bfr(hr[i])) * static_cast<float>(S[i]);
          part[lid] = acc;
          sycl::group_barrier(it.get_group());
          if (lid < kDfTopK) {
            float t = 0.f;
            for (int i = 0; i < kParts; ++i) t += part[lid * kParts + i];
            score1[lid] = val_of(keys[static_cast<size_t>(row) * kDfTopK + lid]) + t;
            const int level=ndep[node];
            const float temperature=sycl::clamp(baseTemp+tune.depth*level,.25f,4.f);
            if(blend842>0.f) {
              const float base=val_of(keys[static_cast<size_t>(row)*kDfTopK+lid]);
              score[lid]=offset842[level*kDfTopK+lid]+slope842[level]*(score1[lid]-base);
            }else score[lid]=(score1[lid]+offset842[level*kDfTopK+lid])*(1.f/temperature);
          }
          sycl::group_barrier(it.get_group());
          if (lid < kDfTopK) {
            float mx = score[0];
            for (int i = 1; i < kDfTopK; ++i) mx = sycl::fmax(mx, score[i]);
            float se = 0.f;
            for (int i = 0; i < kDfTopK; ++i) se += sycl::exp(score[i] - mx);
            if(blend842>0.f)se+=blend842*sycl::exp(missing842[ndep[node]]-mx);
            const float me = score[lid];
            int rk = 0;
            for (int i = 0; i < kDfTopK; ++i) rk += score[i] > me || (score[i] == me && i < lid);
            ctok[node * kDfTopK + rk] = tok_of(keys[static_cast<size_t>(row) * kDfTopK + lid]);
            clp[node * kDfTopK + rk] = me - mx - sycl::log(se);
            if (cut > 0.f) {  // the cut's weights at temperature 1 (the same order: rk)
              float mx1 = score1[0];
              for (int i = 1; i < kDfTopK; ++i) mx1 = sycl::fmax(mx1, score1[i]);
              float se1 = 0.f;
              for (int i = 0; i < kDfTopK; ++i) se1 += sycl::exp(score1[i] - mx1);
              clp1[node * kDfTopK + rk] = score1[lid] - mx1 - sycl::log(se1);
            }
          }
          sycl::group_barrier(it.get_group());
        }
        if (lid == 0) {  // the frontier's best joins the tree
          const int n = ctl[1];
          int bi = -1;
          float bw = 0.f;
          float bw1 = 0.f;
          if (n - 1 < budget)
            for (int i = 0; i < n; ++i)
              if (ndep[i] < D && nnext[i] < kDfTopK) {
                const float w = nw[i] + clp[i * kDfTopK + nnext[i]];
                const float w1 = cut > 0.f ? nw1[i] + clp1[i * kDfTopK + nnext[i]] : 0.f;
                if (w1 >= lcut && (bi < 0 || w > bw)) bi = i, bw = w, bw1 = w1;  // the cut filters the frontier
              }
          if (bi < 0) {
            ctl[0] = -2;
          } else {
            ntok[n] = ctok[bi * kDfTopK + nnext[bi]], npar[n] = bi, ndep[n] = ndep[bi] + 1, nnext[n] = 0, nw[n] = bw, nw1[n] = bw1;
            ++nnext[bi];
            ctl[0] = ndep[n] < D ? n : -1;
            ctl[1] = n + 1;
          }
        }
        sycl::group_barrier(it.get_group());
        if (ctl[0] == -2) break;
      }
      if (lid < kN) {
        const int n = ctl[1] - 1;
        int32_t *o = tree + static_cast<size_t>(s) * kDfTreeInts;
        if (lid == 0) o[0] = n;
        o[1 + lid] = lid < n ? ntok[lid + 1] : 0;
        o[1 + kN + lid] = lid < n ? npar[lid + 1] : 0;
      }
    });
  });
}

void df_tree_ref(int seg_rows, const uint64_t *keys, const float *hp, int rank, const uint16_t *pred_cb, const uint16_t *succ_cb, int32_t anchor, int sub_k,
                 int sub_s0, int budget, float cut, int32_t *tree, float inv_temp) {
  constexpr int kN = kTreeRows, kParts = 16;
  const int D = seg_rows - 1, per = rank / kParts;
  auto tok_of = [&](uint64_t key) {
    const auto v = static_cast<int32_t>(df_key_index(key));
    return sub_k > 0 && v >= sub_k ? v - sub_k + sub_s0 : v;
  };
  int32_t ntok[kN] = {anchor}, npar[kN] = {-1}, ndep[kN] = {0}, nnext[kN] = {0};
  float nw[kN] = {0.f}, clp[kN][kDfTopK] = {}, nw1[kN] = {0.f}, clp1[kN][kDfTopK] = {};
  int32_t ctok[kN][kDfTopK] = {};
  auto cands = [&](int node) {  // the device's fp32 sums in its order
    const int row = ndep[node] + 1;
    float sc[kDfTopK], sc1[kDfTopK];
    for (int b = 0; b < kDfTopK; ++b) {
      const uint64_t key = keys[static_cast<size_t>(row) * kDfTopK + b];
      const int32_t t = tok_of(key);
      float tot = 0.f;
      for (int pp = 0; pp < kParts; ++pp) {
        float acc = 0.f;
        for (int i = pp * per; i < (pp + 1) * per; ++i)
          acc += bf16_value(bf16_bits(bf16_value(pred_cb[static_cast<size_t>(ntok[node]) * rank + i]) * bf16_value(bf16_bits(hp[static_cast<size_t>(row) * rank + i])))) *
                 bf16_value(succ_cb[static_cast<size_t>(t) * rank + i]);
        tot += acc;
      }
      sc1[b] = static_cast<float>(df_key_value(key)) + tot;
      sc[b] = sc1[b] * inv_temp;
    }
    float mx1 = sc1[0];
    for (int i = 1; i < kDfTopK; ++i) mx1 = std::fmax(mx1, sc1[i]);
    float se1 = 0.f;
    for (int i = 0; i < kDfTopK; ++i) se1 += std::exp(sc1[i] - mx1);
    float mx = sc[0];
    for (int i = 1; i < kDfTopK; ++i) mx = std::fmax(mx, sc[i]);
    float se = 0.f;
    for (int i = 0; i < kDfTopK; ++i) se += std::exp(sc[i] - mx);
    for (int b = 0; b < kDfTopK; ++b) {
      int rk = 0;
      for (int i = 0; i < kDfTopK; ++i) rk += sc[i] > sc[b] || (sc[i] == sc[b] && i < b);
      ctok[node][rk] = tok_of(keys[static_cast<size_t>(row) * kDfTopK + b]);
      clp[node][rk] = sc[b] - mx - std::log(se);
      clp1[node][rk] = sc1[b] - mx1 - std::log(se1);  // the cut's weights (temperature 1)
    }
  };
  const float lcut = cut > 0.f ? std::log(cut) : -std::numeric_limits<float>::infinity();
  int n = 1;
  if (D >= 1) cands(0);
  while (n - 1 < budget) {
    int bi = -1;
    float bw = 0.f, bw1 = 0.f;
    for (int i = 0; i < n; ++i)
      if (ndep[i] < D && nnext[i] < kDfTopK) {
        const float w = nw[i] + clp[i][nnext[i]];
        const float w1 = cut > 0.f ? nw1[i] + clp1[i][nnext[i]] : 0.f;
        if (w1 >= lcut && (bi < 0 || w > bw)) bi = i, bw = w, bw1 = w1;
      }
    if (bi < 0) break;
    ntok[n] = ctok[bi][nnext[bi]], npar[n] = bi, ndep[n] = ndep[bi] + 1, nnext[n] = 0, nw[n] = bw, nw1[n] = bw1;
    ++nnext[bi];
    if (ndep[n] < D) cands(n);
    ++n;
  }
  std::fill(tree, tree + kDfTreeInts, 0);
  tree[0] = n - 1;
  for (int x = 1; x < n; ++x) tree[x] = ntok[x], tree[kN + x] = npar[x];  // node x: [1 + (x - 1)], [1 + kN + (x - 1)]
}

// ---- the deferred context ----
sycl::event df_ctx_stash(sycl::queue &q, int segs, int seg_rows, int cols, const bf16 *src, bf16 *dst, const int64_t (&dst_row)[kMaxSegs]) {
  if (segs < 1 || segs > kMaxSegs || seg_rows < 1 || cols % 8) throw std::invalid_argument("df_ctx_stash: segments / rows / columns");
  struct Rows {
    int64_t r[kMaxSegs];
  } dr;
  for (int i = 0; i < kMaxSegs; ++i) dr.r[i] = dst_row[i];
  const int c8 = cols / 8, rows = segs * seg_rows;
  const sycl::uint4 *s4 = reinterpret_cast<const sycl::uint4 *>(src);
  sycl::uint4 *d4 = reinterpret_cast<sycl::uint4 *>(dst);
  return q.parallel_for<DfCtxStashK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(c8)), [=](sycl::item<2> it) {
    const int row = static_cast<int>(it[0]), c = static_cast<int>(it[1]);
    const int i = row / seg_rows, r = row % seg_rows;
    d4[static_cast<size_t>(dr.r[i] + r) * c8 + c] = s4[static_cast<size_t>(row) * c8 + c];
  });
}

sycl::event df_rows_gather(sycl::queue &q, int n, int cols, const bf16 *src, bf16 *dst, const int (&map)[kMaxRows]) {
  static_assert(kMaxRows <= 255, "df_rows_gather: compact uint8_t row map covers kMaxRows");
  if (n < 1 || n > kMaxRows || cols % 8) throw std::invalid_argument("df_rows_gather: rows / columns");
  struct Map {
    uint8_t r[kMaxRows];  // 128 B (keeps kernel argument block compact)
  } m{};
  for (int i = 0; i < n; ++i) {
    if (map[i] < 0 || map[i] >= kMaxRows) throw std::invalid_argument("df_rows_gather: map entry out of range");
    m.r[i] = static_cast<uint8_t>(map[i]);
  }
  const int c8 = cols / 8;
  const sycl::uint4 *s4 = reinterpret_cast<const sycl::uint4 *>(src);
  sycl::uint4 *d4 = reinterpret_cast<sycl::uint4 *>(dst);
  return q.parallel_for<DfRowsGatherK>(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(c8)), [=](sycl::item<2> it) {
    const int row = static_cast<int>(it[0]), c = static_cast<int>(it[1]);
    d4[static_cast<size_t>(row) * c8 + c] = s4[static_cast<size_t>(m.r[row]) * c8 + c];
  });
}

sycl::event df_rec_set(sycl::queue &q, int32_t *rec, int64_t ctx_p0, int slot) {
  const int32_t p0 = static_cast<int32_t>(ctx_p0);
  return q.parallel_for<DfRecSetK>(sycl::range<1>(kSegRec), [=](sycl::id<1> i) {
    const int w = static_cast<int>(i[0]);
    rec[w] = w == kDfRecCtx ? p0 : w == kDfRecSlot ? slot : 0;
  });
}

}  // namespace xenithium::kernels
