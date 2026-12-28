// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
extern "C" void *s842_next_qsa_decode();
extern "C" void *s842_next_qsa_rows();
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include "xenithium/kernels/comm/wire.hpp"
namespace xenithium::kernels {
using T842=sycl::ext::oneapi::bfloat16;
extern "C" bool q4_send842(sycl::queue *q,int rows,const T842 *x,const DenseWeights *m,float *tmp,int want,const PairWire *w,T842 *out,sycl::event *write,sycl::event *read,int source);
}
#include <vector>
#include <dlfcn.h>
#include <cstdio>
// Modified locally in 2026 for Intel DG2: split DPAS and row-based loads.
#include "arc_dg2.hpp"
// Xenithium · QSA decode (see qsa.hpp for the semantics, the cache layout and the row protocol).
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"

#include <algorithm>
#include <iterator>
#include <type_traits>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/math.hpp>

#include "xenithium/kernels/rows.hpp"
#include "attention/qsa_pf.hpp"
#include "attention/topk_wg.hpp"
#include "comm/mailbox_esimd.hpp"

#include <sycl/ext/oneapi/sub_group_mask.hpp>
#include <mutex>
#include <memory>
#include "xenithium/kernels/gemm/dense.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
namespace xenithium::kernels::index270 {
namespace e=sycl::ext::intel::esimd;
namespace xmx=e::xmx;
using bf=sycl::ext::oneapi::bfloat16;
template<int M,int N,bool PACK,int UNROLL>class Router;
template<int M,int N,bool PACK,int UNROLL=1>
sycl::event project(sycl::queue &q,const bf *x,const bf *w,float *y) {
 static_assert((M==8||M==4)&&(N==8||N==16)&&(!PACK||N==8));
 static_assert(!PACK && N==16);
 constexpr int tiles=128/N,groups=tiles*(8/M),P=16;
 return q.parallel_for<Router<M,N,PACK,UNROLL>>(sycl::nd_range<1>(groups*P,P),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
   e::slm_init<P*M*N*sizeof(float)>();
   const int id=it.get_group(0),p=it.get_local_id(0);
   const int col=id/(8/M),r0=(id%(8/M))*M;
   const bf* base=PACK?w+(p*34+col)*1024:w+(p*40+32+col/(16/N))*2048;
   e::simd<float,M*8> lo(0.f),hi(0.f);
   #pragma unroll 1
   for(int chunk=0;chunk<2;chunk++){
      e::simd<bf,64*M> xv;
      #pragma unroll
      for(int r=0;r<M;r++)
         xv.template select<64,1>(r*64)=e::block_load<bf,64>(x+(r+r0)*2048+p*128+chunk*64);
      #pragma unroll
      for(int j=0;j<4;j++){
         e::simd<bf,M*16> a;
         #pragma unroll
         for(int r=0;r<M;r++)a.template select<16,1>(r*16)=xv.template select<16,1>(r*64+j*16);
         e::simd<bf,128> l,h;
         if constexpr(PACK)l=e::block_load<bf,128>(base+(chunk*4+j)*128);
         else{
            auto raw=e::block_load<bf,256>(base+(chunk*4+j)*256);
            #pragma unroll
            for(int z=0;z<8;z++){
               l.template select<16,1>(z*16)=raw.template select<16,1>(z*32+(N==16?0:(col&1)*16));
               if constexpr(N==16)h.template select<16,1>(z*16)=raw.template select<16,1>(z*32+16);
            }
         }
         auto step=[&](e::simd<float,8*M> acc,e::simd<bf,128> b) SYCL_ESIMD_FUNCTION {
            if constexpr(M==8){
               if(j==0){
                 e::simd<float,32> v0=acc.template select<32,1>(0),v1=acc.template select<32,1>(32);
                 e::simd<bf,64> a0=a.template select<64,1>(0),a1=a.template select<64,1>(64);
                 acc.template select<32,1>(0)=xmx::dpas<8,4,float,float,bf,bf>(v0,b,a0);
                 acc.template select<32,1>(32)=xmx::dpas<8,4,float,float,bf,bf>(v1,b,a1);
                 return acc;
               }
            }
            return xmx::dpas<8,M,float,float,bf,bf>(acc,b,a);
         };
         lo=step(lo,l);
         if constexpr(N==16)hi=step(hi,h);
      }
   }
   e::slm_block_store<float,M*8>(p*(4u*M*8),lo);
   if constexpr(N==16)e::slm_block_store<float,M*8>((p+P)*(4u*M*8),hi);
   e::barrier();
   if(p<M*(N/8)){
      const int r=p%M,side=p/M;
      e::simd<float,8> sum(0.f);
      #pragma unroll
      for(int i=0;i<P;i++)sum+=e::slm_block_load<float,8>(((i+P*side)*M+r)*32u);
      e::block_store<float,8>(y+(r0+r)*640+col*N+side*8,sum);
   }
 });
}
}

namespace xenithium::kernels::index270 {
thread_local int32_t *mirror=nullptr;
class IndexCheck;
sycl::event check(sycl::queue& q,const float* x,int32_t *status) {
  return q.parallel_for<IndexCheck>(sycl::nd_range<1>(128,128),[=](sycl::nd_item<1> it) {
    const int j=it.get_local_id(0);
    int bad=0;
    for(int i=0;i<8;++i)
        bad+=sycl::bit_cast<uint32_t>(x[i*640+j])!=sycl::bit_cast<uint32_t>(x[i*640+512+j]);
    int mismatch=sycl::reduce_over_group(it.get_group(),bad,sycl::plus<int>());
    if(!j)*status=0x72510000|mismatch;
  });
}
extern "C" void qsa_mirror270(int32_t *p){mirror=p;}
static int prep_mode(){
  static const int mode=[](){
    const char* a=std::getenv("S842_QSA_LITE");
    if(!a||!*a)return 0;
    if(a[0]<'0'||a[0]>'7'||a[1])throw std::invalid_argument("S842_QSA_LITE expects 0..7");
    int n=a[0]-'0';
    if((n&3)==3)throw std::invalid_argument("S842 four-row index path retired after failed parity test");
    if(n)std::fprintf(stderr,"S842_QSA_LITE=%d short path=%d long split=%d\n",n,n&3,n>>2);
    return n;
  }();
  return mode;
}
}

namespace xenithium::kernels {
#include "../../night322/src/top304.inc"
#include "../../night322/src/top373.inc"
namespace {
#include "../../night322/src/proof305.inc"

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = qsa_bf16;

constexpr int kD = kQsaDim, kID = kQsaIdxDim, kM = kQsaRows, kT = kQsaTiles, kTile = kQsaTile;
constexpr int kPartStride = kD + 16;  // o[256] | max, sum (16-float aligned rows)
constexpr int kSelItems = 1024;       // select work-group
constexpr int kScoreItems = 16, kScoreBlocks = 64;  // blocks per score work-item (8 DPAS groups of 8)
// Up to 4,096 blocks (16K tokens) an item takes 16 blocks; above it 64.
constexpr int kScoreBlocksShort = 16, kScoreShortBound = 4096;

inline float bfr(float v) { return static_cast<float>(bf16(v)); }

// The rows' positions and slots (rows.hpp): a bare position word (stride 0) or segment records.
struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
};

// Draft trees (qsa.hpp): a row's place in its segment's tree. vp = the virtual position (the segment's
// first position + depth), anc = the step row (in the segment) of each depth of its path, 4 bits per depth
// (tree_anc_word). A chain row: vp = its position, depth = its row, anc = the identity (chain segments of a tree step
// hold <= kQsaTreeRows rows, so every depth fits a nibble).
inline constexpr uint64_t kAncIdentity = 0xFEDCBA9876543210ull;
struct TreeRow {
  int vp, depth;
  uint64_t anc;
  bool tree;
};
inline TreeRow tree_row(const int32_t *rec, int stride, const SegRow &sr) {
  TreeRow t{sr.pos, sr.j, kAncIdentity, false};
  if (stride >= kSegRec) {
    const uint64_t tw = rec_word(rec + sr.seg * stride, kSegTree, kSegTreeHi);
    if (tw & kTreeFlag) {
      t.anc = tree_anc_word(tw, sr.j, &t.depth);
      t.vp = sr.pos - sr.j + t.depth;
      t.tree = true;
    }
  }
  return t;
}
// the step row (in the segment) at depth t of a path word
inline int anc_row(uint64_t anc, int t) { return static_cast<int>((anc >> (4 * t)) & 15u); }

// ---- prep: norms, rope, cache writes, block compression (SIMT, one work-group per (row, unit)) ----
// Units: q heads [0, attn_hq), kv heads [attn_hq, attn_hq + hkv), the indexer (last). 256 items, item d = dim d.
// TREE: the step may hold tree segments (qsa.hpp); TREE false is the chain instance.
// The split by tokens (kv_ways() 2): q head u of the kv head is one of the card's own (u / hq == kv_side(): its q | gate
// rows) or the partner's (its q rows after the own heads'); a row's K / V go to this card's cache only when it owns the
// position, and a tree row's to the step area on every card (qsa.hpp).
template <QsaKv KV, bool TREE>
class QsaPrep305K;

// int8 KV code of v for a row with amax > 0 (qsa.hpp): rne(v (127 / amax)) clamped to +-127, IEEE
// divisions (fdiv_rn: the plain operator is approximate on the card), == qsa_ref_i8.
inline int8_t i8_enc(float v, float inv) {
  const float t = sycl::rint(v * inv);
  return static_cast<int8_t>(t > 127.f ? 127.f : (t < -127.f ? -127.f : t));
}
// int4 code (int8-v4's V): rne(v (1 / s)) clamped to +-7, == qsa_ref_v4.
inline int i4_enc(float v, float inv) {
  const float t = sycl::rint(v * inv);
  return static_cast<int>(t > 7.f ? 7.f : (t < -7.f ? -7.f : t));
}

// QAT NVFP4 (QsaShape::fp4_qat): the E4M3 value of a scale already clamped to [2^-9, 448], RNE (== qsa_e4m3_value of
// qsa_e4m3_bits): subnormals below 2^-6 are multiples of 2^-9, normals keep 3 mantissa bits.
inline float e4m3_round(float v) {
  if (v < 0.015625f) return sycl::rint(v * 512.f) * 0.001953125f;
  uint32_t u = sycl::bit_cast<uint32_t>(v);
  u = (u + 0x7FFFFu + ((u >> 20) & 1u)) & ~0xFFFFFu;
  return sycl::bit_cast<float>(u);
}
// the E2M1 magnitude of a code 0..7: 0, .5, 1, 1.5, 2, 3, 4, 6
inline float e2m1_mag(int c) { return c < 4 ? 0.5f * static_cast<float>(c) : c == 4 ? 2.f : c == 5 ? 3.f : c == 6 ? 4.f : 6.f; }

// ring_from: rows >= it write the raw index key into the ring (decode: 0; many rows: none, see ring_tail).
template <QsaKv KV, bool TREE>
sycl::event prep(sycl::queue &q, const QsaShape &s, int rows, const QsaWeights &w, const QsaCache &c, const bf16 *rope, const SegW &sw,
                 const QsaScratch &sc, int ring_from = 0, bool pairs305=false,bf16*raw305=nullptr,bool v812=false,int index_mode=0) {
  const int hq = s.hq(), aq = s.attn_hq(), hkv = s.hkv(), units = aq + hkv + 1 + (index_mode==2?kQsaIdxHeads:0), ldy = w.qkv.n, ldi = w.idx.n, qn = s.q_n();
  const int kvq = qn + s.peer_q_n();  // k's first column
  const int ways = s.kv_ways(), side = s.kv_side(), ptok = s.page_tokens(), tree_row0 = c.tree_row0;
  const float eps = s.eps;
  const float *y = sc.y, *yi = sc.yi;
  bf16 *qo = sc.q, *iqo = sc.iq, *ring0 = c.ring, *kc = c.kc, *tkc = c.tkc;
  uint8_t *kp = c.k, *vp = c.v;
  float *ksp = c.ks, *vsp = c.vs;
  int32_t *nblk = sc.nblk;
  const int32_t *pages0 = c.pages, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  const bf16 *qnw = w.q_norm, *knw = w.k_norm, *iqw = w.iq_norm, *ikw = w.ik_norm;
  const bf16 *rrows = s.rope_rows;  // the call's own rope rows (null: the table)
  const bool fp4 = s.fp4_qat;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> buf(sycl::range<1>(kD), h);
    sycl::local_accessor<float, 1> qd(sycl::range<1>(4), h);  // int8 KV: the K / V reciprocals and scales
    sycl::local_accessor<float, 1> vg(sycl::range<1>(KV == QsaKv::i8v4 ? kD : 1), h);  // int8-v4: |v| per dim
    sycl::local_accessor<float, 1> qv(sycl::range<1>(KV == QsaKv::i8v4 ? kQsaV4Scales : 1), h);  // int8-v4: 1 / s per group
    h.parallel_for<QsaPrep305K<KV, TREE>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(units) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
      // a (row, unit) grid: the ids come from the launch, not from a division by the run-time unit count in every item
      const int r = static_cast<int>(it.get_group(0)), u = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
      // the row's segment: its first position pos0 and first row rbase; the slot's page table / ring
      const SegRow sr = seg_row(rec, rstride, seg_rows, r);
      const int p = sr.pos, pos0 = p - sr.j, rbase = r - sr.j;
      // a tree row ropes, counts and closes blocks at its virtual position; its slots stay at p
      TreeRow tr{p, sr.j, kAncIdentity, false};
      if constexpr (TREE) tr = tree_row(rec, rstride, sr);
      const int vpos = tr.vp;
      const int32_t *pages = pages0 + static_cast<size_t>(sr.slot) * slot_pages;
      bf16 *ring = ring0 + static_cast<size_t>(sr.slot) * kQsaRing * kID;
      // the segment's rope delta (records: word kSegRope, a YaRN tier's first table row; a bare position word: 0)
      const int rdelta = rstride >= kSegRec ? rec[sr.seg * rstride + kSegRope] : 0;
      const auto grp = it.get_group();
      auto norm_rope = [&](float v, int L, const bf16 *nw, int rp, int rrow) {
        const float ss = sycl::reduce_over_group(grp, d < L ? v * v : 0.f, sycl::plus<float>());
        const float wv = d < L ? static_cast<float>(nw[d]) : 0.f;
        const float n = bfr(v * sycl::rsqrt(ss / static_cast<float>(L) + eps) * (1.f + wv));
        sycl::group_barrier(grp);
        buf[d] = n;
        sycl::group_barrier(grp);
        float o = n;
        if (d < kQsaRot) {
          const int i = d & 31;
          const bf16 *rw = qsa_prep_rope_row(rope, rdelta, rrows, rrow, rp);
          const float cs = static_cast<float>(rw[i]);
          const float sn = static_cast<float>(rw[32 + i]);
          o = d < 32 ? bfr(n * cs - buf[d + 32] * sn) : bfr(n * cs + buf[d - 32] * sn);
        }
        return o;
      };
      // QAT NVFP4 round-trip of the work-group's 256 values (qsa_ref_fp4_roundtrip): the 16-value groups' amax through
      // SLM (buf), every lane its own code and dequantised value. All lanes of the work-group call it.
      auto fp4_rt = [&](float x) {
        sycl::group_barrier(grp);  // buf's earlier readers are done
        const float a = sycl::fabs(x);
        buf[d] = a;
        sycl::group_barrier(grp);
        const int g0 = d & ~(kQsaFp4Group - 1);
        float am = 0.f;
        bool fin = true;
        for (int j = 0; j < kQsaFp4Group; ++j) {
          const float t = buf[g0 + j];
          // finiteness by the exponent bits, not sycl::isfinite, which icpx's default fast math
          // (-ffinite-math-only) folds to true; the NaN scale likewise from its bits, not sycl::nan (poison there)
          if ((sycl::bit_cast<uint32_t>(t) & 0x7F800000u) != 0x7F800000u) am = sycl::fmax(am, t);
          else fin = false;  // NaN / inf: the NaN scale (the reference's 0x7F)
        }
        const float sc = fin ? e4m3_round(sycl::fmin(448.f, sycl::fmax(0.001953125f, am * (1.0f / 6.0f)))) : sycl::bit_cast<float>(0x7FC00000u);
        const int code = (a > 0.25f * sc) + (a >= 0.75f * sc) + (a > 1.25f * sc) + (a >= 1.75f * sc) + (a > 2.5f * sc) + (a >= 3.5f * sc) + (a > 5.0f * sc);
        const float v = e2m1_mag(code) * sc;
        return sycl::signbit(x) ? -v : v;
      };
      const float *yr = y + static_cast<size_t>(r) * ldy;
      if (u < aq) {
        // (one kv head per card with the split: its own heads are [side hq, side hq + hq) of the kv head's)
        const bool own = ways == 1 || u / hq == side;
        const int col = own ? (u % hq) * 2 * kD : qn + (u % hq) * kD;
        const float o = norm_rope(bfr(yr[col + d]), kD, qnw, vpos, r);
        const size_t a812=size_t(r)*2048+(d/2)*16+u*2+(d&1);
        qo[v812 ? a812 : (static_cast<size_t>(r) * aq + u) * kD + d] = bf16(o);
      } else if (u < aq + hkv) {
        const int kh = u - aq;
        size_t slot;
        if (ways == 1) {
          slot = (static_cast<size_t>(pages[p >> 6]) * hkv + kh) * kQsaPage + (p & 63);
        } else if (TREE && tr.tree) {
          slot = static_cast<size_t>(tree_row0) + static_cast<size_t>(r) * hkv + kh;  // the step area, every card
        } else if (p % ways == side) {
          slot = (static_cast<size_t>(pages[p >> 6]) * hkv + kh) * ptok + (p & 63) / ways;
        } else {
          return;  // the partner's position (the whole work-group: no barrier is left behind)
        }
        float kn = norm_rope(bfr(yr[kvq + kh * kD + d]), kD, knw, vpos, r);
        float vv = bfr(yr[kvq + (hkv + kh) * kD + d]);
        if (fp4) {  // the values the model was trained on (exact in bf16: <= 7 significant bits)
          kn = fp4_rt(kn);
          vv = fp4_rt(vv);
        }
        if constexpr (KV != QsaKv::bf16) {
          // The four IEEE divisions (a software sequence, fdiv_rn) once per work-group, each in its own
          // sub-group, broadcast through SLM (not once per lane).
          namespace imf = sycl::ext::intel::math;
          constexpr bool V4 = KV == QsaKv::i8v4;
          constexpr float vq = V4 ? 7.f : 127.f;  // V's largest code
          const float ka = sycl::reduce_over_group(grp, sycl::fabs(kn), sycl::maximum<float>());
          const float va = sycl::reduce_over_group(grp, sycl::fabs(vv), sycl::maximum<float>());
          const bool kz = !(ka > 0.f), vz = !(va > 0.f);
          if (d == 0) qd[0] = kz ? 0.f : imf::fdiv_rn(127.f, ka);
          if (!V4 && d == 64) qd[1] = vz ? 0.f : imf::fdiv_rn(vq, va);
          if (d == 128) qd[2] = kz ? 0.f : imf::fdiv_rn(ka, 127.f);
          if (!V4 && d == 192) qd[3] = vz ? 0.f : imf::fdiv_rn(va, vq);
          sycl::group_barrier(grp);
          reinterpret_cast<int8_t *>(kp)[slot * kD + d] = kz ? int8_t(0) : i8_enc(kn, qd[0]);
          if constexpr (V4) {  // two codes per byte: dim d (even) low, d + 1 high; the odd lane hands its code over
            // one bf16 scale per kQsaV4Group dims (== qsa_ref_v4): each sub-group's amax to SLM, then lane 32 g + 16 takes
            // group g: its two IEEE divisions (software sequences) run in the group's own sub-group, beside K's (lanes 0 /
            // 128), not one after another in sub-group 0
            const auto sg = it.get_sub_group();
            const int S = static_cast<int>(sg.get_max_local_range()[0]);  // 8 / 16 / 32: divides the group
            const float sm = sycl::reduce_over_group(sg, sycl::fabs(vv), sycl::maximum<float>());
            if (sg.get_local_linear_id() == 0) vg[d / S] = sm;
            sycl::group_barrier(grp);
            if (d % kQsaV4Group == kQsaV4Group / 2) {
              const int gq = d / kQsaV4Group;
              float am = 0.f;
              for (int j = gq * kQsaV4Group / S; j < (gq + 1) * kQsaV4Group / S; ++j) am = sycl::fmax(am, vg[j]);
              const bf16 sb = am > 0.f ? bf16(imf::fdiv_rn(am, 7.f)) : bf16(0.f);
              const float sf = static_cast<float>(sb);
              qv[gq] = sf > 0.f ? imf::fdiv_rn(1.f, sf) : 0.f;
              reinterpret_cast<bf16 *>(vsp)[slot * kQsaV4Scales + gq] = sb;
            }
            sycl::group_barrier(grp);
            const int cv = i4_enc(vv, qv[d / kQsaV4Group]);  // inv 0 (an all-zero group): code 0
            const int c1 = sycl::permute_group_by_xor(it.get_sub_group(), cv, 1);
            if ((d & 1) == 0) vp[slot * (kD / 2) + d / 2] = static_cast<uint8_t>((cv & 0xF) | ((c1 & 0xF) << 4));
          } else {
            reinterpret_cast<int8_t *>(vp)[slot * kD + d] = vz ? int8_t(0) : i8_enc(vv, qd[1]);
          }
          if (d == 0) {
            ksp[slot] = qd[2];
            if constexpr (!V4) vsp[slot] = qd[3];
          }
        } else {
          reinterpret_cast<bf16 *>(kp)[slot * kD + d] = bf16(kn);
          reinterpret_cast<bf16 *>(vp)[slot * kD + d] = bf16(vv);
        }
      } else {
        const float *yir = yi + static_cast<size_t>(r) * ldi;
        const int owner270=u-aq-hkv;
        const int end270=index_mode==2 ? owner270 : (index_mode==1?0:kQsaIdxHeads);
        const int start270=(index_mode==2&&owner270>0)?owner270-1:0;
        for (int hh=start270;hh<end270;++hh) {
          const float o = norm_rope(d < kID ? bfr(yir[hh * kID + d]) : 0.f, kID, iqw, vpos, r);
          if (d < kID) {
            const size_t idx=(static_cast<size_t>(r)*kQsaIdxHeads+hh)*kID+d;
            const int vnn=(r/2)*1024+(d/16)*128+((d%16)/2)*16+(r%2)*8+hh*2+(d&1);
            iqo[pairs305?size_t(vnn):idx]=bf16(o);
            if(raw305)raw305[idx]=bf16(o);
          }
        }
        if(owner270>0)return;
        if (d < kID && r >= ring_from) ring[(p % kQsaRing) * kID + d] = bf16(bfr(yir[kQsaIdxHeads * kID + d]));
        if (d == 0) nblk[r] = (vpos + 1) / kQsaCompress;
        if ((vpos + 1) % kQsaCompress == 0) {
          const int b = vpos / kQsaCompress;
          float sum = 0.f;
          if (d < kID) {
#pragma unroll
            for (int j = 0; j < kQsaCompress; ++j) {
              const int pj = b * kQsaCompress + j;
              // the path's raw key at pj: a tree row's ancestor (TREE), the row pj - pos0 of a chain
              const int prow = TREE ? anc_row(tr.anc, pj - pos0) : pj - pos0;
              const float v = pj >= pos0 ? bfr(yi[static_cast<size_t>(rbase + prow) * ldi + kQsaIdxHeads * kID + d])
                                         : static_cast<float>(ring[(pj % kQsaRing) * kID + d]);
              sum = j == 0 ? v : sum + v;
            }
          }
          const float o = norm_rope(bfr(sum / static_cast<float>(kQsaCompress)), kID, ikw, b * kQsaCompress, qsa_key_rope_row(b, pos0, rbase));
          // the pool's key where a chain puts it: every chain row and a tree's main-chain rows (one per block: their
          // virtual positions differ); a tree row's own key in tkc (its descendants' scores, qsa_kv_move)
          if (d < kID && tr.depth == sr.j) kc[(static_cast<size_t>(pages[b / kQsaPageBlocks]) * kQsaPageBlocks + (b % kQsaPageBlocks)) * kID + d] = bf16(o);
          if constexpr (TREE)
            if (d < kID && tr.tree) tkc[static_cast<size_t>(r) * kID + d] = bf16(o);
        }
      }
    });
  });
}

// S290: SIMD8 DPAS. One work-item scores eight neighboring keys and 2, 4, or 8 consecutive rows.
// Gather the query in VNNI order. Preserve the eight BF16 DPAS slices, the ReLU and ordered sum.
// Do not create a 4KB transposed query image in registers for each work-item.
#include "../../night322/src/score300.inc"
#include "../../night322/src/score337.inc"
template<bool TREE,int NR> class Q4Score290;
template<bool TREE,int NR>
sycl::event score290(sycl::queue &q, int rows, const QsaCache &c, const SegW &sw, int blk_bound, const QsaScratch &sc, int stride, int r_lo = 0,
                  int r_hi = std::numeric_limits<int>::max()) {
  static_assert(kID==128 && kM==4 && kQsaIdxHeads==4 && kQsaPageBlocks==16 && (NR==2||NR==4||NR==8));
  constexpr int W=16;
  const int nw = std::max(1, (blk_bound+8*W-1)/(8*W));
  const int sr_rows=seg_size(rows,sw.seg_rows),nseg=seg_count(rows,sw.seg_rows),gps=(sr_rows+NR-1)/NR;
  const bf16 *iq0 = sc.iq,*kc = c.kc,*tkc = c.tkc;
  const int32_t *pages0=c.pages,*rec=sw.rec;
  const int slot_pages=c.slot_pages,rstride=sw.stride,seg_rows=sw.seg_rows;
  uint32_t *out0=sc.score;
  return q.parallel_for<Q4Score290<TREE,NR>>(
    sycl::nd_range<3>({size_t(nseg),size_t(gps),size_t(nw)*W},{1,1,W}),
    [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
      const int sg=it.get_group(0),gi=it.get_group(1), bg=(it.get_group(2)*W+it.get_local_id(2))*8;
      int sg0=0,seg_n=0;
      seg_span(seg_rows,rows,sg,sg0,seg_n);
      const int r0=sg0+gi*NR;
      const int nr=seg_n-gi*NR<NR?seg_n-gi*NR:NR;
      if(nr<=0 || r0+nr<=r_lo || r0>=r_hi)return;
      const SegRow srw=seg_row(rec,rstride,seg_rows,r0);
      const int pos0=srw.pos-srw.j;
      // Match the rounded 4-row group's stores exactly, even for an incomplete final page.
      const int gr0=(gi*NR)&~3,grn=seg_n-gr0<4?seg_n-gr0:4;
      const int gmax=NR==8?(srw.pos+nr)/4:(pos0+gr0+grn)/4;
      if(bg>=gmax)return;
      const int32_t* pages=pages0+size_t(srw.slot)*slot_pages;
      const size_t row=size_t(pages[bg/16])*16+(bg&15);
      const float inv=1.f/sycl::sqrt(float(kID));
      uint64_t tw=0;
      if constexpr(TREE)tw=rstride>=kSegRec?rec_word(rec+srw.seg*rstride,kSegTree,kSegTreeHi):0ull;
      const bool correction=TREE && (tw&kTreeFlag) && bg+8>pos0/4;
      auto score_pair=[&](int rel,int keep, esimd::simd<bf16,1024>& A) SYCL_ESIMD_FUNCTION {
        const int r=r0+rel;
        const uint32_t *src=reinterpret_cast<const uint32_t*>(iq0+size_t(r)*4*kID);
        esimd::simd<uint32_t,8> off(0,256);
        if(rel+1>=nr)off &= 1023u;
        esimd::simd<float,64> acc(0.f);
#pragma unroll
        for(int j=0;j<8;++j) {
          esimd::simd<bf16,128> a;
#pragma unroll
          for(int m=0;m<8;m++)a.template select<16,1>(m*16)=A.template select<16,1>(m*kID+j*16);
          esimd::simd<uint32_t,64> raw=esimd::gather<uint32_t,64,8>(src+j*8,off);
          esimd::simd<bf16,128> b=raw.template bit_cast_view<bf16>();
          acc=xmx::dpas<8,8,float,float,bf16,bf16>(acc,b,a);
        }
#pragma unroll
        for(int u=0;u<2;u++){
          if(rel+u<nr && (keep<0 || keep==u)){
            esimd::simd<float,8> sum(0.f);
#pragma unroll
            for(int h=0;h<4;h++){
              esimd::simd<float,8> v=acc.template select<8,8>(u*4+h);
              v.merge(esimd::simd<float,8>(0.f),v<0.f);
              sum+=v;
            }
            sum*=inv;
            esimd::simd<uint32_t,8> key=sum.template bit_cast_view<uint32_t>();
            key &= 0x7fffffffu;
            esimd::block_store<uint32_t,8>(out0+size_t(r+u)*stride+bg,key);
          }
        }
      };
      auto read_keys=[&]() SYCL_ESIMD_FUNCTION {
        esimd::simd<bf16,1024> A;
#pragma unroll
        for(int j=0;j<4;j++)A.template select<256,1>(j*256)=esimd::block_load<bf16,256>(kc+row*kID+j*256);
        return A;
      };
      if constexpr(TREE) {
        if(correction){
          for(int ir=0;ir<nr;ir++){
            int dep=0;
            const uint64_t anc=tree_anc_word(tw,srw.j+ir,&dep);
            const int nb=(pos0+dep+1)/4;
            auto A=read_keys();
#pragma unroll
            for(int m=0;m<8;m++){
              const int t=(bg+m)*4+3-pos0;
              if(t>=0 && bg+m<nb)
                A.template select<128,1>(m*kID)=esimd::block_load<bf16,128>(tkc+size_t(sg0+anc_row(anc,t))*kID);
            }
            score_pair(ir&~1,ir&1,A);
          }
          return;
        }
      }
      auto A=read_keys();
#pragma unroll
      for(int rel=0;rel<NR;rel+=2){
        if(rel<nr) {
          if constexpr(NR==8){
            const int z=rel&~3;
            if(bg>=(srw.pos+(nr<z+4?nr:z+4))/4)continue;
          }
          score_pair(rel,-1,A);
        }
      }
    });
}
// ---- the raw-key ring after a many-row prep: the chunk's last min(m, 16) rows ----
class QsaRingK;
sycl::event ring_tail(sycl::queue &q, int m, int ldi, const SegW &sw, const float *yi, bf16 *ring0) {
  const int r0 = m > kQsaRing ? m - kQsaRing : 0;
  const int32_t *rec = sw.rec;
  const int rstride = sw.stride;
  return q.parallel_for<QsaRingK>(sycl::nd_range<1>(static_cast<size_t>(m - r0) * kID, kID), [=](sycl::nd_item<1> it) {
    const int r = r0 + static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
    const SegRow srw = seg_row(rec, rstride, 0, r);  // one segment: the chunk
    bf16 *ring = ring0 + static_cast<size_t>(srw.slot) * kQsaRing * kID;
    ring[(srw.pos % kQsaRing) * kID + d] = bf16(bfr(yi[static_cast<size_t>(r) * ldi + kQsaIdxHeads * kID + d]));
  });
}

// Tiles per prefill attention work-group; XEN_QSA_PF_TILES=1 selects the decode's tiling (the bits of
// qsa_rows == the decode path, test-qsa's contract).
int pf_tiles() {
  const char *e = std::getenv("XEN_QSA_PF_TILES");  // read per call (host, once per layer): a test switches it
  return e && std::atoi(e) == 1 ? 1 : kQsaPfTiles;
}

class QsaSelNK;
template <QsaKv KV, int G, int TPW, bool TREE, bool SPLIT>
class Q4Attn2;

// The pair's mailbox slot of (parity, row, q head h of the receiver's hq own heads), in words (qsa.hpp, QsaPairMail).
inline size_t pair_slot(int parity, int rows_max, int row, int hq, int h) {
  return ((static_cast<size_t>(parity) * rows_max + row) * hq + h) * kQsaPairWords;
}
template <QsaKv KV, int G, int TPW = 1, bool TREE = false, bool SPLIT = false>
sycl::event attn2(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const SegW &sw, const QsaScratch &sc) {
  constexpr bool I8 = KV != QsaKv::bf16;  // int8 K codes (V int8 or int4) + per-token scales
  constexpr bool V4 = KV == QsaKv::i8v4;  // V as int4 codes, two per byte
  constexpr int kI = 16, kE = I8 ? 1 : 2;
  constexpr int kTokOff = 0, kKsOff = kTokOff + kTile, kVsOff = kKsOff + kTile;            // floats / ints
  constexpr bool kLines = I8 && (G == 6 || G == 8 || SPLIT);  // the scores' K by cache lines (above): decode steps and the prefill's tile groups
  constexpr int kLq = 4;                               // kLines: an item = 1 / kLq of the dims x 1 / kLq of the tile's tokens
  constexpr int kSubs = kTile / 16;
  static_assert(kI == kLq * kLq && kD == kLq * 64 && kSubs == kLq, "kLines: 16 items = 4 dim quarters (a 64-byte line each) x 4 x 16 tokens");
  constexpr bool kChain=false;
  static_assert(KV==QsaKv::i8v4&&G==8&&TPW==1&&!SPLIT);             // a quarter's dim groups chained on one accumulator (above)
  // partial dots: [dim group][head][token]; kLines: [sub][dim group][head][token]; kChain: [sub][dims quarter][head][token]
  constexpr int kSpOff = kVsOff + kTile, kSpN = (kChain ? kSubs * kLq : kLines ? kSubs * 13 : kI) * G * 16 + 16;
  // the scores [head][token] (kChain: none, the softmax items sum the partials), then P
  constexpr int kScOff = kSpOff + kSpN, kPvOff = kScOff, kMlOff = kPvOff + G * kTile;
  constexpr int kAlOff = kMlOff + 2 * G + 16;  // the online softmax's per-head rescale of o
  constexpr int kSlm = (kAlOff + 16) * 4;
  constexpr bool kWhole = SPLIT && TPW == kQsaSplitPfTiles;  // the row's whole half in one work-group (above)
  constexpr int kOwn = G / 2;                                // kWhole: the card's own q heads of the kv head's G
  constexpr int kTG = kWhole ? 1 : (kT + TPW - 1) / TPW;     // tile groups per (row, kv head)
  const int aq = s.attn_hq(), hkv = s.hkv();
  const int side = s.kv_side(), tree_row0 = c.tree_row0;  // SPLIT
  if (kWhole && (s.hq() != kOwn || hkv != 1)) throw std::invalid_argument("qsa attention: the split's prefill instance takes one kv head and half its q heads per card");
  [[maybe_unused]] float *pend = sc.pend;  // kWhole: the pair's states
  [[maybe_unused]] uint32_t *peer_inbox = sc.pair.peer_inbox;
  [[maybe_unused]] const int pair_rows = sc.pair.rows_max, pair_parity = sc.pair_parity;
  const uint8_t *kp = c.k, *vp = c.v;
  const float *ksp = c.ks, *vsp = c.vs;
  const int32_t *pages0 = c.pages, *sel = sc.sel, *sel_n = sc.sel_n, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  const bf16 *qb = sc.q;
  float *part = sc.part;
  static_assert(!TREE || TPW == 1, "tree rows run in decode steps (one tile per work-group)");
  static_assert(!kWhole || kQsaSplitSel <= TPW * kTile, "kWhole: one work-group holds the half's tiles");
  return q.parallel_for<Q4Attn2<KV, G, TPW, TREE, SPLIT>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kI}, {1, 1, kI}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        // a (row, kv head, tile group) grid: the ids come from the launch, not from divisions by the run-time head count in every item
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), tg = static_cast<int>(it.get_group(2));
        const int i = static_cast<int>(it.get_local_id(2));
        // nblk <= 512: the selection is every block (select would write 0 .. nblk - 1), so token
        // lt of the selection is position lt and sel is not read (many-row batches skip select).
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        TreeRow tr{srw.pos, srw.j, kAncIdentity, false};
        if constexpr (TREE) tr = tree_row(rec, rstride, srw);
        const int p = tr.vp, nblk = (p + 1) / kQsaCompress, p0 = srw.pos - srw.j;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;  // the open block's tokens 4 nblk .. p
        // SPLIT: two of each selected block's four tokens (4 b + side, 4 b + side + 2), then the tail's of this side
        const int ntok = SPLIT ? 2 * nsel + (tail - side + 1) / 2 : nsel * kQsaCompress + tail;
        // (kWhole: a row without a token on this side - position 0 on side 1 - still sends its empty states, max -inf,
        // sum 0, o 0: the partner's combine waits for them)
        if (!kWhole && tg * TPW * kTile >= ntok) return;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
        // the DPAS split: 12 heads = 8 + 4 rows; 8 heads (qwen4_moe: 16 q / 2 kv, one or two cards) = one full 8-row
        // call; 6 heads (TP4) = one 8-row call, rows 6-7 zero (a DPAS row's sums do not depend on the other rows: each
        // head's bits are the 12-head kernel's)
        static_assert(G == 12 || G == 8 || G == 6, "attention DPAS split: 8 + 4 heads, 8 in one call, or 6 in 8 rows");
        constexpr int kQA = G > 8 ? G : 8;  // A operand rows
        // q of this item's dims, [head][dims]: its 16-dim group, or (kLines) its quarter of the dims = four groups
        constexpr int kQd = kLines ? kD / kLq : 16;
        esimd::simd<bf16, G * kQd> qi;
#pragma unroll
        for (int h = 0; h < G; ++h)
          qi.template select<kQd, 1>(h * kQd) =
              esimd::block_load<bf16, kQd>(qb + (static_cast<size_t>(r) * aq + kvh * G + h) * kD + (kLines ? (i % kLq) * kQd : i * 16));
        // the scores' A operand: [head][16 dims] of q's dim group d4 of qi (rows past G stay zero)
        auto q_group = [&](int d4) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, kQA * 16> a(0.f);
#pragma unroll
          for (int h = 0; h < G; ++h) a.template select<16, 1>(h * 16) = qi.template select<16, 1>(h * kQd + d4 * 16);
          return a;
        };
        esimd::simd<float, 128> o8(0.f);
        esimd::simd<float, 64> o4(0.f);
        float Mrun = -INFINITY, Lrun = 0.f;  // item i < G: head i's running max and sum over the group's tiles
#pragma unroll 1
        for (int tt = 0; tt < TPW; ++tt) {
        const int tile = tg * TPW + tt;
        const int t0 = tile * kTile;
        if (t0 >= ntok) break;
        const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
        if (tt > 0) esimd::barrier();  // the previous tile's SLM reads are done
        // token slots of the tile (dead slots repeat the last token)
        {
          constexpr int kPer = kTile / kI;
          esimd::simd<int32_t, kPer> sl;
          esimd::simd<float, kPer> kss(1.f), vss(1.f);
#pragma unroll
          for (int j = 0; j < kPer; ++j) {
            int t = i * kPer + j;
            t = t < nt ? t : nt - 1;
            const int lt = t0 + t;
            int slot;
            if constexpr (SPLIT) {
              const int blk = lt / 2;  // the selection's block (lt < 2 nsel), else the tail
              const int tok = lt < 2 * nsel ? (every ? blk : sel[r * kQsaTopBlocks + blk]) * kQsaCompress + side + 2 * (lt & 1)
                                            : nblk * kQsaCompress + side + 2 * (lt - 2 * nsel);
              if (TREE && tr.tree && tok >= p0)  // a tree row's path: its ancestor's row in the step area
                slot = tree_row0 + ((r - srw.j) + anc_row(tr.anc, tok - p0)) * hkv + kvh;
              else
                slot = (pages[tok / kQsaPage] * hkv + kvh) * (kQsaPage / 2) + (tok % kQsaPage) / 2;
            } else {
              int tok = every                       ? lt
                        : lt < nsel * kQsaCompress ? sel[r * kQsaTopBlocks + lt / kQsaCompress] * kQsaCompress + (lt % kQsaCompress)
                                                   : nblk * kQsaCompress + (lt - nsel * kQsaCompress);
              if constexpr (TREE) tok = tok >= p0 ? p0 + anc_row(tr.anc, tok - p0) : tok;  // the path's row slot
              slot = (pages[tok / kQsaPage] * hkv + kvh) * kQsaPage + (tok % kQsaPage);
            }
            sl[j] = slot;
            if constexpr (I8) {
              kss[j] = ksp[slot];
              if constexpr (!V4) vss[j] = vsp[slot];  // int8-v4: per 16-dim slot, applied per item in P V
            }
          }
          esimd::slm_block_store<int32_t, kPer>(so(kTokOff + i * kPer), sl);
          esimd::slm_block_store<float, kPer>(so(kKsOff + i * kPer), kss);
          esimd::slm_block_store<float, kPer>(so(kVsOff + i * kPer), vss);
        }
        esimd::barrier();
        // int8 codes widen to bf16 exactly (|code| <= 127 has <= 7 significant bits)
        auto row16b = [&](const uint8_t *base, int slot) SYCL_ESIMD_FUNCTION {
          const uint8_t *src = base + (static_cast<size_t>(slot) * kD + i * 16) * kE;
          esimd::simd<bf16, 16> v;
          if constexpr (I8) {
            esimd::simd<uint8_t, 16> raw = esimd::block_load<uint8_t, 16>(src);
            const esimd::simd<int8_t, 16> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<float, 16> f = sb;
            v = f;
          } else {
            v = esimd::block_load<bf16, 16>(reinterpret_cast<const bf16 *>(src));
          }
          return v;
        };
        // 16 tokens' rows (this item's 16 dims each) as B operand values: int8 codes widen as one
        // 256-element batch (exact)
        auto tile16 = [&](const uint8_t *base, esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, 256> out;
          if constexpr (I8) {
            esimd::simd<uint8_t, 256> raw;
#pragma unroll
            for (int tl = 0; tl < 16; ++tl)
              raw.template select<16, 1>(tl * 16) = esimd::block_load<uint8_t, 16>(base + static_cast<size_t>(sl[tl]) * kD + i * 16);
            esimd::simd<int8_t, 256> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<float, 256> f = sb;
            out = f;
          } else {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl) out.template select<16, 1>(tl * 16) = row16b(base, sl[tl]);
          }
          return out;
        };
        // V's tile: int4 codes (V4) = 8 bytes of this item's 16 dims per token, one 32-dword gather; nibbles widen
        // exactly (|code| <= 7) to the same [token][dim] order as tile16's
        auto tile16v = [&](esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
          if constexpr (V4) {
            esimd::simd<uint32_t, 32> off;
            const esimd::simd<uint32_t, 16> rb = esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kD / 2) + static_cast<uint32_t>(i * 8);
            off.template select<16, 2>(0) = rb;
            off.template select<16, 2>(1) = rb + 4u;
            esimd::simd<uint32_t, 32> raw = esimd::gather<uint32_t, 32>(reinterpret_cast<const uint32_t *>(vp), off);
            const esimd::simd<int8_t, 128> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<int32_t, 128> w = sb;  // sign-extended bytes
            const esimd::simd<int32_t, 128> l4 = w & 0xF;
            const esimd::simd<float, 128> lo = l4 - ((l4 & 8) << 1), hi = w >> 4;
            esimd::simd<bf16, 256> out;
            out.template select<128, 2>(0) = esimd::simd<bf16, 128>(lo);
            out.template select<128, 2>(1) = esimd::simd<bf16, 128>(hi);
            return out;
          } else {
            return tile16(vp, sl);
          }
        };
        const float kmul = 1.f / 16.f;  // 1 / sqrt(256)
        // ---- scores ----
        // Partial q.k of 16 dims x 16 tokens on DPAS: B = K^T (16 dims x 16 tokens, VNNI: dword (dim pair p, token t)
        // at p * 16 + t = a transpose of the K rows' dwords), A = q of 8 + 4 heads (6: one 8-row call). Products are
        // exact (bf16 x bf16-exact K), sums fp32.
        // (c8, c4) += the partial of kb (16 tokens x 16 dims) and a: heads 0-7 in c8, 8-11 in c4 (G = 12)
        auto add_partial = [&](esimd::simd<float, 128> &c8, esimd::simd<float, 64> &c4, esimd::simd<bf16, 256> kb,
                               esimd::simd<bf16, kQA * 16> a) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t, 128> bd;
          {
            esimd::simd<uint32_t, 128> kd = kb.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
          }
          const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
          const esimd::simd<bf16, 128> a8 = a.template select<128, 1>(0);
          c8 = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(c8, bk, a8);
          if constexpr (G > 8) {
            const esimd::simd<bf16, 64> a4 = a.template select<64, 1>(128);
            c4 = ::arc_dg2::dpas<8, 4, float, float, bf16, bf16>(c4, bk, a4);
          }
        };
        // the heads' rows [head][token] of an accumulator pair
        auto head_rows = [&](esimd::simd<float, 128> &c8, esimd::simd<float, 64> &c4) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, G * 16> sp;
          if constexpr (G > 8) {
            sp.template select<128, 1>(0) = c8;
            sp.template select<64, 1>(128) = c4;
          } else {
            sp = c8.template select<G * 16, 1>(0);
          }
          return sp;
        };
        auto partial = [&](esimd::simd<bf16, 256> kb, esimd::simd<bf16, kQA * 16> a) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 128> c8(0.f);
          esimd::simd<float, 64> c4(0.f);
          add_partial(c8, c4, kb, a);
          return head_rows(c8, c4);
        };
        // item i sums outputs [i G, i G + G) of sub's (h, tl) over the 16 dim groups' partials at sp0, in group order
        auto sum_scores = [&](int sub, int sp0) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 16> acc(0.f);
#pragma unroll
          for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, 16>(so(sp0 + dg * G * 16 + i * G));
          const esimd::simd<float, 16> ks = esimd::slm_block_load<float, 16>(so(kKsOff + sub * 16));
#pragma unroll
          for (int j = 0; j < G; ++j) {
            const int o = i * G + j, h = o / 16, tl = o % 16;
            float sv = acc[j] * kmul;
            if constexpr (I8) sv *= static_cast<float>(ks[tl]);
            esimd::slm_scalar_store<float>(so(kScOff + h * kTile + sub * 16 + tl), sv);
          }
        };
        // kChain: q head h's scores of the tile: per 16 tokens the four quarters' partials in dims order, then the
        // tokens' scales
        auto head_scores = [&](int h) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, kTile> sv(0.f);
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            esimd::simd<float, 16> acc(0.f);
#pragma unroll
            for (int dq = 0; dq < 13; ++dq)
              if(sub*16<nt)acc += esimd::slm_block_load<float, 16>(so(kSpOff + (sub * 13 + dq) * G * 16 + h * 16));
            sv.template select<16, 1>(sub * 16) = acc * kmul * esimd::slm_block_load<float, 16>(so(kKsOff + sub * 16));
          }
          return sv;
        };
        if constexpr (kLines) {
          // item = (the 16 tokens of sub ts, dims quarter dq): one 64-byte line of each token's K row, then its four dim groups
          const int ts = i / kLq, dq = i % kLq;
          if (ts * 16 < nt) {
            const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + ts * 16));
            esimd::simd<uint8_t, 16 * 64> lines;  // [token][64 dims]
#pragma unroll
            for (int tl = 0; tl < 16; ++tl)
              lines.template select<64, 1>(tl * 64) = esimd::block_load<uint8_t, 64>(kp + static_cast<size_t>(sl[tl]) * kD + dq * 64);
            [[maybe_unused]] esimd::simd<float, 128> c8(0.f);  // kChain: the quarter's sums over its four dim groups
            [[maybe_unused]] esimd::simd<float, 64> c4(0.f);
#pragma unroll
            for (int d4 = 0; d4 < kLq; ++d4) {
              const int dg = dq * kLq + d4;
              esimd::simd<uint8_t, 256> raw;  // [token][the group's 16 dims]
#pragma unroll
              for (int tl = 0; tl < 16; ++tl) raw.template select<16, 1>(tl * 16) = lines.template select<16, 1>(tl * 64 + d4 * 16);
              const esimd::simd<int8_t, 256> codes = raw.template bit_cast_view<int8_t>();
              const esimd::simd<float, 256> f = codes;
              auto ab=partial(esimd::simd<bf16, 256>(f), q_group(d4));
              if(!dq)c8+=ab;
              else esimd::slm_block_store<float, G*16>(so(kSpOff + (ts*13+dg-3)*G*16),ab);
            }
            if(!dq)esimd::slm_block_store<float,G*16>(so(kSpOff + ts*13*G*16),c8);
          }
          esimd::barrier();
          if constexpr(false) {  // (kChain: the softmax items take the sums)
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub)
              if (sub * 16 < nt) sum_scores(sub, kSpOff + sub * kI * G * 16);
            esimd::barrier();
          }
        } else {
          // 16 tokens at a time: every item its 16 dims of them
#pragma unroll 1
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 >= nt) break;
            const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
            esimd::slm_block_store<float, G * 16>(so(kSpOff + i * G * 16), partial(tile16(kp, sl), q_group(0)));
            esimd::barrier();
            sum_scores(sub, kSpOff);
            esimd::barrier();
          }
        }
        // ---- softmax per head over the tile ----
        if (i < G) {
          esimd::simd<float, kTile> sv;
          sv = head_scores(i);

          esimd::simd<int32_t, kTile> ti(0, 1);
          sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
          const float mx = esimd::hmax<float>(sv);
          esimd::simd<float, kTile> pe = esimd::exp(sv - mx);
          pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
          const float l = esimd::reduce<float>(pe, std::plus<>());
          if constexpr (TPW > 1) {  // online: rescale the group's running sums to the new max
            const float Mn = Mrun > mx ? Mrun : mx;
            esimd::simd<float, 2> d2;
            d2[0] = Mrun - Mn;
            d2[1] = mx - Mn;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const float al = e2[0], be = e2[1];
            pe *= be;
            Lrun = Lrun * al + l * be;
            Mrun = Mn;
            esimd::slm_scalar_store<float>(so(kAlOff + i), al);
          } else {
            Mrun = mx;
            Lrun = l;
          }
          if constexpr (I8 && !V4) pe *= esimd::slm_block_load<float, kTile>(so(kVsOff));
          esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
        }
        esimd::barrier();
        if constexpr (TPW > 1) {
          const esimd::simd<float, 16> al = esimd::slm_block_load<float, 16>(so(kAlOff));
#pragma unroll
          for (int h = 0; h < G; ++h) {
            if (h < 8)
              o8.template select<16, 1>(h * 16) *= al[h];
            else
              o4.template select<16, 1>((h - 8) * 16) *= al[h];
          }
        }
        // ---- P V on DPAS: C (heads x 16 dims) += P (heads x 16 tokens) . V (16 tokens x 16 dims),
        // V as B in token-pair VNNI order; P = hi + lo (two bf16 parts, ~16 significant bits).
#pragma unroll 1
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 >= nt) break;
          const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
          esimd::simd<bf16, 256> vb = tile16v(sl);
          esimd::simd<bf16, 256> bv;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            bv.template select<16, 2>(qq * 32) = vb.template select<16, 1>(2 * qq * 16);
            bv.template select<16, 2>(qq * 32 + 1) = vb.template select<16, 1>((2 * qq + 1) * 16);
          }
          esimd::simd<float, kQA * 16> pw(0.f);  // rows past G stay zero (6 heads: the 8-row call's rows 6-7)
#pragma unroll
          for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + h * kTile + sub * 16));
          if constexpr (V4) {  // this item's dims share one scale per token: fold it into P (fp32) before the hi / lo split
            static_assert(kQsaV4Group % 16 == 0 && kQsaV4Scales % 2 == 0, "an item's 16 dims in one group; scales in dword pairs");
            constexpr int kIg = kQsaV4Group / 16;  // items per group
            const int gi = i / kIg;
            const esimd::simd<uint32_t, 16> so4 = (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kQsaV4Scales / 2) + static_cast<uint32_t>(gi / 2)) * 4u;
            const esimd::simd<uint32_t, 16> dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
            esimd::simd<uint32_t, 16> fb = (gi & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;  // the bf16 scale's bits as fp32
            const esimd::simd<float, 16> vsg = fb.template bit_cast_view<float>();
#pragma unroll
            for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) *= vsg;
          }
          esimd::simd<bf16, kQA * 16> ph = pw;
          esimd::simd<bf16, kQA * 16> pl = pw - esimd::simd<float, kQA * 16>(ph);
          const esimd::simd<bf16, 128> h8 = ph.template select<128, 1>(0), l8 = pl.template select<128, 1>(0);
          o8 = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o8, bv, h8);
          o8 = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o8, bv, l8);
          if constexpr (G > 8) {
            const esimd::simd<bf16, 64> h4 = ph.template select<64, 1>(128), l4 = pl.template select<64, 1>(128);
            o4 = ::arc_dg2::dpas<8, 4, float, float, bf16, bf16>(o4, bv, h4);
            o4 = ::arc_dg2::dpas<8, 4, float, float, bf16, bf16>(o4, bv, l4);
          }
        }
        }  // the group's tiles
        // head h's o of this item's 16 dims
        auto o_of = [&](int h) SYCL_ESIMD_FUNCTION {
          return h < 8 ? esimd::simd<float, 16>(o8.template select<16, 1>((h % 8) * 16)) : esimd::simd<float, 16>(o4.template select<16, 1>((h % 4) * 16));
        };
        if constexpr (kWhole) {
          // the row's final states to the pair: this item's 16 dims of every head's o, and (item h) head h's max | sum
          esimd::simd<float, 16> ml(0.f);
          ml[0] = Mrun;
          ml[1] = Lrun;
#pragma unroll
          for (int h = 0; h < G; ++h) {
            esimd::simd<float, 16> oh = o_of(h);
            if (h / kOwn == side) {
              float *own = pend + (static_cast<size_t>(r) * kOwn + h % kOwn) * kQsaPairWords;
              esimd::block_store<float, 16>(own + i * 16, oh);
              if (i == h) esimd::block_store<float, 16>(own + kD, ml);
            } else {
              uint32_t *slot = peer_inbox + pair_slot(pair_parity, pair_rows, r, kOwn, h % kOwn);
              mail::mail_send<16>(slot + i * 16, oh.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
              if (i == h) mail::mail_send<16>(slot + kD, ml.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
            }
          }
        } else {
          if (i < G) {
            float *pm = part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * G + i) * kPartStride + kD;
            esimd::simd<float, 2> ml;
            ml[0] = Mrun;
            ml[1] = Lrun;
            esimd::block_store<float, 2>(pm, ml);
          }
#pragma unroll
          for (int h = 0; h < G; ++h)
            esimd::block_store<float, 16>(part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * G + h) * kPartStride + i * 16, o_of(h));
        }
      });
}
template<bool TREE,int Height,int UR,int W,bool Pairs,bool Fused,bool Eager,bool PT>class K833;
template<bool TREE,int Height,int UR,int W,bool Pairs,bool Fused,bool Eager,bool PT>
sycl::event attn833(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const SegW &sw, const QsaScratch &sc) {
  constexpr QsaKv KV=QsaKv::i8v4;
  constexpr int G=8,TPW=1;constexpr bool SPLIT=false;
  constexpr bool I8 = KV != QsaKv::bf16;  // int8 K codes (V int8 or int4) + per-token scales
  constexpr bool V4 = KV == QsaKv::i8v4;  // V as int4 codes, two per byte
  constexpr int kI = 16, kE = I8 ? 1 : 2;
  constexpr int kTokOff = 0, kKsOff = kTokOff + kTile, kVsOff = kKsOff + kTile;            // floats / ints
  constexpr bool kLines = I8 && (G == 6 || G == 8 || SPLIT);  // the scores' K by cache lines (above): decode steps and the prefill's tile groups
  constexpr int kLq = 4;                               // kLines: an item = 1 / kLq of the dims x 1 / kLq of the tile's tokens
  constexpr int kSubs = kTile / 16;
  static_assert(kI == kLq * kLq && kD == kLq * 64 && kSubs == kLq, "kLines: 16 items = 4 dim quarters (a 64-byte line each) x 4 x 16 tokens");
  constexpr bool kChain=false;
  static_assert(KV==QsaKv::i8v4&&G==8&&TPW==1&&!SPLIT);             // a quarter's dim groups chained on one accumulator (above)
  // partial dots: [dim group][head][token]; kLines: [sub][dim group][head][token]; kChain: [sub][dims quarter][head][token]
  constexpr int kSpOff = kVsOff + kTile, kSpN = 8*64;
  // the scores [head][token] (kChain: none, the softmax items sum the partials), then P
  constexpr int kScOff = kSpOff + kSpN, kPvOff = kScOff, kMlOff = kPvOff + G * kTile;
  constexpr int kAlOff = kMlOff + 2 * G + 16;  // the online softmax's per-head rescale of o
  constexpr int kSlm = (kAlOff + 16) * 4;
  constexpr bool kWhole = SPLIT && TPW == kQsaSplitPfTiles;  // the row's whole half in one work-group (above)
  constexpr int kOwn = G / 2;                                // kWhole: the card's own q heads of the kv head's G
  constexpr int kTG = kWhole ? 1 : (kT + TPW - 1) / TPW;     // tile groups per (row, kv head)
  const int aq = s.attn_hq(), hkv = s.hkv();
  const int side = s.kv_side(), tree_row0 = c.tree_row0;  // SPLIT
  if (kWhole && (s.hq() != kOwn || hkv != 1)) throw std::invalid_argument("qsa attention: the split's prefill instance takes one kv head and half its q heads per card");
  [[maybe_unused]] float *pend = sc.pend;  // kWhole: the pair's states
  [[maybe_unused]] uint32_t *peer_inbox = sc.pair.peer_inbox;
  [[maybe_unused]] const int pair_rows = sc.pair.rows_max, pair_parity = sc.pair_parity;
  const uint8_t *kp = c.k, *vp = c.v;
  const float *ksp = c.ks, *vsp = c.vs;
  const int32_t *pages0 = c.pages, *sel = sc.sel, *sel_n = sc.sel_n, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  const bf16 *qb = sc.q;
  float *part = sc.part;
  static_assert(!TREE || TPW == 1, "tree rows run in decode steps (one tile per work-group)");
  static_assert(!kWhole || kQsaSplitSel <= TPW * kTile, "kWhole: one work-group holds the half's tiles");
  return q.parallel_for<K833<TREE,Height,UR,W,Pairs,Fused,Eager,PT>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kI}, {1, 1, kI}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        // a (row, kv head, tile group) grid: the ids come from the launch, not from divisions by the run-time head count in every item
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), tg = static_cast<int>(it.get_group(2));
        const int i = static_cast<int>(it.get_local_id(2));
        // nblk <= 512: the selection is every block (select would write 0 .. nblk - 1), so token
        // lt of the selection is position lt and sel is not read (many-row batches skip select).
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        TreeRow tr{srw.pos, srw.j, kAncIdentity, false};
        if constexpr (TREE) tr = tree_row(rec, rstride, srw);
        const int p = tr.vp, nblk = (p + 1) / kQsaCompress, p0 = srw.pos - srw.j;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;  // the open block's tokens 4 nblk .. p
        // SPLIT: two of each selected block's four tokens (4 b + side, 4 b + side + 2), then the tail's of this side
        const int ntok = SPLIT ? 2 * nsel + (tail - side + 1) / 2 : nsel * kQsaCompress + tail;
        // (kWhole: a row without a token on this side - position 0 on side 1 - still sends its empty states, max -inf,
        // sum 0, o 0: the partner's combine waits for them)
        if (!kWhole && tg * TPW * kTile >= ntok) return;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
        // the DPAS split: 12 heads = 8 + 4 rows; 8 heads (qwen4_moe: 16 q / 2 kv, one or two cards) = one full 8-row
        // call; 6 heads (TP4) = one 8-row call, rows 6-7 zero (a DPAS row's sums do not depend on the other rows: each
        // head's bits are the 12-head kernel's)
        static_assert(G == 12 || G == 8 || G == 6, "attention DPAS split: 8 + 4 heads, 8 in one call, or 6 in 8 rows");
        constexpr int kQA = G > 8 ? G : 8;  // A operand rows
        esimd::simd<float, 128> o8(0.f);
        esimd::simd<float, 64> o4(0.f);
        float Mrun = -INFINITY, Lrun = 0.f;  // item i < G: head i's running max and sum over the group's tiles
#pragma unroll 1
        for (int tt = 0; tt < TPW; ++tt) {
        const int tile = tg * TPW + tt;
        const int t0 = tile * kTile;
        if (t0 >= ntok) break;
        const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
        if (tt > 0) esimd::barrier();  // the previous tile's SLM reads are done
        esimd::simd<int32_t,4> slots;
        esimd::simd<float,4> key_sc;
        // token slots of the tile (dead slots repeat the last token)
        {
          constexpr int kPer = kTile / kI;
          esimd::simd<int32_t, kPer> sl;
          esimd::simd<float, kPer> kss(1.f), vss(1.f);
#pragma unroll
          for (int j = 0; j < kPer; ++j) {
            int t = i * kPer + j;
            t = t < nt ? t : nt - 1;
            const int lt = t0 + t;
            int slot;
            if constexpr (SPLIT) {
              const int blk = lt / 2;  // the selection's block (lt < 2 nsel), else the tail
              const int tok = lt < 2 * nsel ? (every ? blk : sel[r * kQsaTopBlocks + blk]) * kQsaCompress + side + 2 * (lt & 1)
                                            : nblk * kQsaCompress + side + 2 * (lt - 2 * nsel);
              if (TREE && tr.tree && tok >= p0)  // a tree row's path: its ancestor's row in the step area
                slot = tree_row0 + ((r - srw.j) + anc_row(tr.anc, tok - p0)) * hkv + kvh;
              else
                slot = (pages[tok / kQsaPage] * hkv + kvh) * (kQsaPage / 2) + (tok % kQsaPage) / 2;
            } else {
              int tok = every                       ? lt
                        : lt < nsel * kQsaCompress ? sel[r * kQsaTopBlocks + lt / kQsaCompress] * kQsaCompress + (lt % kQsaCompress)
                                                   : nblk * kQsaCompress + (lt - nsel * kQsaCompress);
              if constexpr (TREE) tok = tok >= p0 ? p0 + anc_row(tr.anc, tok - p0) : tok;  // the path's row slot
              slot = (pages[tok / kQsaPage] * hkv + kvh) * kQsaPage + (tok % kQsaPage);
            }
            sl[j] = slot;
            if constexpr (I8) {
              kss[j] = ksp[slot];
              if constexpr (!V4) vss[j] = vsp[slot];  // int8-v4: per 16-dim slot, applied per item in P V
            }
          }
          esimd::slm_block_store<int32_t, kPer>(so(kTokOff + i * kPer), sl);
          slots=sl;key_sc=kss;
        }
        auto tile16 = [&](const uint8_t *, esimd::simd<int32_t, 16>) SYCL_ESIMD_FUNCTION {return esimd::simd<bf16,256>(0.f);};
        auto tile16v = [&](esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
          if constexpr (V4) {
            esimd::simd<uint32_t, 32> off;
            const esimd::simd<uint32_t, 16> rb = esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kD / 2) + static_cast<uint32_t>(i * 8);
            off.template select<16, 2>(0) = rb;
            off.template select<16, 2>(1) = rb + 4u;
            esimd::simd<uint32_t,32> raw;
            if constexpr(Pairs){
              auto pair=esimd::gather<uint64_t,16>(reinterpret_cast<const uint64_t*>(vp),rb);
              raw=pair.template bit_cast_view<uint32_t>();
            }else raw=esimd::gather<uint32_t,32>(reinterpret_cast<const uint32_t*>(vp),off);
            if constexpr(Fused){
              using esimd::bfn_t;
              using V=esimd::simd<uint32_t,16>;
              constexpr auto F=(bfn_t::x & bfn_t::y) ^ bfn_t::z;
              esimd::simd<uint8_t,128> src=raw.template bit_cast_view<uint8_t>();
              esimd::simd<uint32_t,128> dest;
#pragma unroll
              for(int z=0;z<8;z++){
                const V u=src.select<16,1>(16*z);
                V lb=esimd::bfn<F>(u,V(15u),V(0x4b000008u));
                V hb=esimd::bfn<F>(u,V(240u),V(0x4b000080u));
                esimd::simd<float,16> lo=lb.bit_cast_view<float>()-8388616.f;
                esimd::simd<float,16> hi=hb.bit_cast_view<float>()*.0625f-524296.f;
                V v=hi.bit_cast_view<uint32_t>();
                v.bit_cast_view<uint16_t>().select<16,2>(0)=lo.bit_cast_view<uint16_t>().select<16,2>(1);
                dest.select<16,1>(z*16)=v;
              }
              return esimd::simd<bf16,256>(dest.bit_cast_view<bf16>());
            }
            const esimd::simd<int8_t, 128> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<int32_t, 128> w = sb;  // sign-extended bytes
            const esimd::simd<int32_t, 128> l4 = w & 0xF;
            const esimd::simd<float, 128> lo = l4 - ((l4 & 8) << 1), hi = w >> 4;
            esimd::simd<bf16, 256> out;
            out.template select<128, 2>(0) = esimd::simd<bf16, 128>(lo);
            out.template select<128, 2>(1) = esimd::simd<bf16, 128>(hi);
            return out;
          } else {
            return tile16(vp, sl);
          }
        };
        const float kmul = 1.f / 16.f;  // 1 / sqrt(256)
        const auto *q0=qb+static_cast<size_t>(r)*8*256;
        esimd::simd<float,32> acc(0.f);
        if(i*4<nt){
#pragma unroll UR
          for(int g=0;g<16/W;g++){
            esimd::simd<int8_t,64*W> line;
#pragma unroll
            for(int l=0;l<4;l++)
              line.template select<16*W,1>(l*16*W)=esimd::block_load<int8_t,16*W>(reinterpret_cast<const int8_t*>(kp)+slots[l]*256+16*W*g);
#pragma unroll
            for(int j=0;j<W;j++){
            const int dg=g*W+j;
            const auto b=esimd::block_load<bf16,128>(q0+128*dg);
            esimd::simd<int8_t,64> raw;
#pragma unroll
            for(int l=0;l<4;l++)raw.select<16,1>(l*16)=line.template select<16,1>(l*16*W+j*16);
            esimd::simd<bf16,16*Height> a(0.f);
            const esimd::simd<float,64> f=raw;
            a.template select<64,1>(0)=esimd::simd<bf16,64>(f);
            auto v=xmx::dpas<8,Height,float,float,bf16,bf16>(esimd::simd<float,8*Height>(0.f),b,a);
            acc+=v.template select<32,1>(0);
            }
          }
        }
#pragma unroll
        for(int h=0;h<8;h++){
          const esimd::simd<float,4> flat=acc.select<4,8>(h);
          esimd::slm_block_store<float,4>(so(kSpOff+h*64+i*4),esimd::simd<float,4>(flat*kmul*key_sc));
        }
        esimd::barrier();
        auto head_scores = [&](int h) SYCL_ESIMD_FUNCTION {
           return esimd::slm_block_load<float,64>(so(kSpOff+h*64));
        };
        // ---- softmax per head over the tile ----
        if (i < G) {
          esimd::simd<float, kTile> sv;
          sv = head_scores(i);

          esimd::simd<int32_t, kTile> ti(0, 1);
          sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
          const float mx = esimd::hmax<float>(sv);
          esimd::simd<float, kTile> pe = esimd::exp(sv - mx);
          pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
          const float l = esimd::reduce<float>(pe, std::plus<>());
          if constexpr (TPW > 1) {  // online: rescale the group's running sums to the new max
            const float Mn = Mrun > mx ? Mrun : mx;
            esimd::simd<float, 2> d2;
            d2[0] = Mrun - Mn;
            d2[1] = mx - Mn;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const float al = e2[0], be = e2[1];
            pe *= be;
            Lrun = Lrun * al + l * be;
            Mrun = Mn;
            esimd::slm_scalar_store<float>(so(kAlOff + i), al);
          } else {
            Mrun = mx;
            Lrun = l;
          }
          if constexpr (I8 && !V4) pe *= esimd::slm_block_load<float, kTile>(so(kVsOff));
          if constexpr(PT){
#pragma unroll
            for(int z=0;z<4;z++)esimd::slm_block_store<float,16>(so(kPvOff+z*128+i*16),pe.select<16,1>(16*z));
          }else esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
        }
        esimd::barrier();
        if constexpr (TPW > 1) {
          const esimd::simd<float, 16> al = esimd::slm_block_load<float, 16>(so(kAlOff));
#pragma unroll
          for (int h = 0; h < G; ++h) {
            if (h < 8)
              o8.template select<16, 1>(h * 16) *= al[h];
            else
              o4.template select<16, 1>((h - 8) * 16) *= al[h];
          }
        }
        // ---- P V on DPAS: C (heads x 16 dims) += P (heads x 16 tokens) . V (16 tokens x 16 dims),
        // V as B in token-pair VNNI order; P = hi + lo (two bf16 parts, ~16 significant bits).
#pragma unroll 1
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 >= nt) break;
          const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
            constexpr int kIg = kQsaV4Group / 16;  // items per group
            const int gi = i / kIg;
            const esimd::simd<uint32_t, 16> so4 = (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kQsaV4Scales / 2) + static_cast<uint32_t>(gi / 2)) * 4u;
            esimd::simd<uint32_t,16> dw;
            if constexpr(Eager){
            dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
            }
          esimd::simd<bf16, 256> vb = tile16v(sl);
          esimd::simd<bf16, 256> bv;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            bv.template select<16, 2>(qq * 32) = vb.template select<16, 1>(2 * qq * 16);
            bv.template select<16, 2>(qq * 32 + 1) = vb.template select<16, 1>((2 * qq + 1) * 16);
          }
          esimd::simd<float, kQA * 16> pw(0.f);  // rows past G stay zero (6 heads: the 8-row call's rows 6-7)
          if constexpr(PT){
            pw.template select<64,1>(0)=esimd::slm_block_load<float,64>(so(kPvOff+sub*128));
            pw.template select<64,1>(64)=esimd::slm_block_load<float,64>(so(kPvOff+sub*128+64));
          }else{
#pragma unroll
          for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + h * kTile + sub * 16));
          }
          if constexpr (V4) {  // this item's dims share one scale per token: fold it into P (fp32) before the hi / lo split
            static_assert(kQsaV4Group % 16 == 0 && kQsaV4Scales % 2 == 0, "an item's 16 dims in one group; scales in dword pairs");
            if constexpr(!Eager){
            dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
            }
            esimd::simd<uint32_t, 16> fb = (gi & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;  // the bf16 scale's bits as fp32
            const esimd::simd<float, 16> vsg = fb.template bit_cast_view<float>();
#pragma unroll
            for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) *= vsg;
          }
          esimd::simd<bf16, kQA * 16> ph = pw;
          esimd::simd<bf16, kQA * 16> pl = pw - esimd::simd<float, kQA * 16>(ph);
          const esimd::simd<bf16, 128> h8 = ph.template select<128, 1>(0), l8 = pl.template select<128, 1>(0);
          o8 = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o8, bv, h8);
          o8 = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o8, bv, l8);
          if constexpr (G > 8) {
            const esimd::simd<bf16, 64> h4 = ph.template select<64, 1>(128), l4 = pl.template select<64, 1>(128);
            o4 = ::arc_dg2::dpas<8, 4, float, float, bf16, bf16>(o4, bv, h4);
            o4 = ::arc_dg2::dpas<8, 4, float, float, bf16, bf16>(o4, bv, l4);
          }
        }
        }  // the group's tiles
        // head h's o of this item's 16 dims
        auto o_of = [&](int h) SYCL_ESIMD_FUNCTION {
          return h < 8 ? esimd::simd<float, 16>(o8.template select<16, 1>((h % 8) * 16)) : esimd::simd<float, 16>(o4.template select<16, 1>((h % 4) * 16));
        };
        if constexpr (kWhole) {
          // the row's final states to the pair: this item's 16 dims of every head's o, and (item h) head h's max | sum
          esimd::simd<float, 16> ml(0.f);
          ml[0] = Mrun;
          ml[1] = Lrun;
#pragma unroll
          for (int h = 0; h < G; ++h) {
            esimd::simd<float, 16> oh = o_of(h);
            if (h / kOwn == side) {
              float *own = pend + (static_cast<size_t>(r) * kOwn + h % kOwn) * kQsaPairWords;
              esimd::block_store<float, 16>(own + i * 16, oh);
              if (i == h) esimd::block_store<float, 16>(own + kD, ml);
            } else {
              uint32_t *slot = peer_inbox + pair_slot(pair_parity, pair_rows, r, kOwn, h % kOwn);
              mail::mail_send<16>(slot + i * 16, oh.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
              if (i == h) mail::mail_send<16>(slot + kD, ml.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
            }
          }
        } else {
          if (i < G) {
            float *pm = part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * G + i) * kPartStride + kD;
            esimd::simd<float, 2> ml;
            ml[0] = Mrun;
            ml[1] = Lrun;
            esimd::block_store<float, 2>(pm, ml);
          }
#pragma unroll
          for (int h = 0; h < G; ++h)
            esimd::block_store<float, 16>(part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * G + h) * kPartStride + i * 16, o_of(h));
        }
      });
}

// ---- merge: LSE over the tiles, bf16, output gate (SIMT, one work-group per (row, q head)) ----
// TREE: a tree row's token count from its virtual position.
#include "../../night322/src/qmerge434.inc"
template <bool TREE>
class QsaMergeK;
template <bool TREE = false>
sycl::event merge(sycl::queue &q, const QsaShape &s, int rows, int ldy, const SegW &sw, const QsaScratch &sc, int tpw = 1) {
  const int hq = s.hq(), hkv = s.hkv(), G = s.lgrp();  // this card's q heads per kv head (6 at TP4)
  const float *part = sc.part, *y = sc.y;
  const int32_t *sel_n = sc.sel_n, *rec = sw.rec;
  const int rstride = sw.stride, seg_rows = sw.seg_rows, slots = qsa_part_slots(tpw);
  bf16 *out = sc.attn;
  return q.parallel_for<QsaMergeK<TREE>>(sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(G) * kD}, {1, 1, kD}), [=](sycl::nd_item<3> it) {
    // a (row, kv head, q head of it) grid: the ids come from the launch, not from divisions by run-time head counts in every item
    const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), hh = static_cast<int>(it.get_group(2));
    const int d = static_cast<int>(it.get_local_id(2)), h = kvh * G + hh;
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    int p = srw.pos;
    if constexpr (TREE) p = tree_row(rec, rstride, srw).vp;
    const int nblk = (p + 1) / kQsaCompress;
    const int ntok = (nblk <= kQsaTopBlocks ? nblk : sel_n[r]) * kQsaCompress + (p + 1 - nblk * kQsaCompress);
    const int nt = ((ntok + kTile - 1) / kTile + tpw - 1) / tpw;  // partials: one per tpw tiles
    const float *pb = part + (static_cast<size_t>(r * hkv + kvh) * slots * G + hh) * kPartStride;  // (the writers' tile groups)
    const size_t ts = static_cast<size_t>(G) * kPartStride;
    // loads first (8 tiles per round, dead slots re-read the last tile with weight 0): the
    // sum order is fixed, the loads overlap.
    float M = -INFINITY;
#pragma unroll 8
    for (int t = 0; t < nt; ++t) M = sycl::fmax(M, pb[t * ts + kD]);
    float L = 0.f, O = 0.f;
    for (int t0 = 0; t0 < nt; t0 += 8) {
      float mv[8], lv[8], ov[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int t = t0 + j < nt ? t0 + j : nt - 1;
        mv[j] = pb[t * ts + kD];
        lv[j] = pb[t * ts + kD + 1];
        ov[j] = pb[t * ts + d];
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float e = t0 + j < nt ? sycl::exp(mv[j] - M) : 0.f;
        L += lv[j] * e;
        O += ov[j] * e;
      }
    }
    const float a = bfr(O / L);
    const float gt = bfr(y[static_cast<size_t>(r) * ldy + h * 2 * kD + kD + d]);
    const float sg = bfr(1.f / (1.f + sycl::exp(-gt)));
    out[(static_cast<size_t>(r) * hq + h) * kD + d] = bf16(a * sg);
  });
}
// XEN_DEC_PROFILE: the stage's stamp word (QsaScratch::stamps), when the caller asked for stamps (stamp_stage)
// sel_n_of_blocks: every row's selected-block count, min(complete blocks, 512)
sycl::event sel_n_of_blocks(sycl::queue &q, int rows, const int32_t *nblk, int32_t *sel_n) {
  return q.parallel_for<QsaSelNK>(sycl::range<1>(static_cast<size_t>(rows)),
                                  [=](sycl::id<1> i) { sel_n[i] = sycl::min(nblk[i], static_cast<int32_t>(kQsaTopBlocks)); });
}
void stamp_stage(sycl::queue &q, const QsaScratch &sc, QsaStage stage) {
  if (sc.stamps) stamp(q, sc.stamps + static_cast<int>(stage));
}
// qsa_decode's middle: prep, score, select, attention, merge (TREE: the step holds tree segments)
// every (QsaStep::every): no row selects (each has at most kQsaTopBlocks complete blocks), so the score
// and the select are not launched.
template <bool TREE>
void decode_middle(sycl::queue &q, const QsaShape &s, int rows, const QsaWeights &w, const QsaCache &c, const bf16 *rope, const SegW &sw,
                   const QsaScratch &sc, int blk_bound, int stride, bool every, QsaEvents &e) {
  const bool fast305=!every&&rows==8&&s.cards==2&&!sc.sel_share&&q.is_in_order()&&blk_bound>0&&blk_bound<=65536&&stride>=blk_bound;
  const bool pairs305=fast305&&TREE&&sw.stride>=kSegRec&&(sw.seg_rows==0||sw.seg_rows==8)&&c.tkc;
  const bool audit305=fast305&&std::getenv("Q4_QCHK305");
  if(audit305&&(!sc.cand_key||!sc.cand_id||!sc.cand_n||!sc.part||size_t(8)*stride>qsa_part_floats(s,8)))throw std::runtime_error("Q4 proof305 scratch");
  auto*raw305=audit305&&pairs305?reinterpret_cast<bf16*>(sc.cand_key):nullptr;
  if(fast305){static bool once=[](){std::fprintf(stderr,"Q4_SELECT305 ordered mask top-k\nQ4_TOP375 d=3 p=3\n");return true;}();(void)once;}
  if(pairs305){
    if(blk_bound<=2048){static bool once=[](){std::fprintf(stderr,"Q4_DECODE305 packed tree 2\n");return true;}();(void)once;}
    else if(blk_bound<=8192){static bool once=[](){std::fprintf(stderr,"Q4_DECODE344 packed tree 4\n");return true;}();(void)once;}
    else{static bool once=[](){std::fprintf(stderr,"Q4_DECODE344 packed tree 8\n");return true;}();(void)once;}
  }
  const bool u812=rows==8&&s.attn_hq()==8&&s.hkv()==1&&s.cards==2&&s.kv_ways()==1&&q.is_in_order()&&!sc.sel_share;
  const int mode270=index270::prep_mode();
  const int layout270=every?((mode270&3)?1:0):((mode270&4)?2:0);
  e.prep = prep<QsaKv::i8v4,TREE>(q,s,rows,w,c,rope,sw,sc,0,pairs305,raw305,u812,layout270);
  stamp_stage(q, sc, QsaStage::prep);
  if (every) {
    e.score = e.select = e.merge_sel = e.prep;
    stamp_stage(q, sc, QsaStage::score);
    stamp_stage(q, sc, QsaStage::select);
  } else if (sc.sel_share && sc.sel_hi > sc.sel_lo) {
    // this card's rows of the step (owner_rows) scored and selected, their sel rows
    // shared, sel_n of every row from its complete blocks (a top-512 over n blocks keeps min(n, 512))
    const int lo = sc.sel_lo, n = sc.sel_hi - sc.sel_lo;
    e.score = score290<TREE,4>(q, rows, c, sw, blk_bound, sc, stride, lo, sc.sel_hi);
    stamp_stage(q, sc, QsaStage::score);
    QsaScratch u = sc;
    u.nblk += lo, u.sel += static_cast<size_t>(lo) * kQsaTopBlocks, u.sel_n += lo;
    u.cand_key += static_cast<size_t>(lo) * kQsaMaxChunks * kQsaTopBlocks, u.cand_id += static_cast<size_t>(lo) * kQsaMaxChunks * kQsaTopBlocks;
    u.cand_n += static_cast<size_t>(lo) * kQsaMaxChunks;
    e.select = qsa_select(q, n, sc.score + static_cast<size_t>(lo) * stride, stride, u.nblk, std::max(1, blk_bound), u, &e.merge_sel);
    sel_n_of_blocks(q, rows, sc.nblk, sc.sel_n);
    owner_share(q, rows, 2 * kQsaTopBlocks, reinterpret_cast<bf16 *>(sc.sel), *sc.sel_share, sc.sel_parity);
    stamp_stage(q, sc, QsaStage::select);
  } else {
    if(pairs305){
      if(blk_bound<=2048)e.score=score300<2>(q,c,sw,blk_bound,sc,stride);
      else if(blk_bound<=8192)e.score=score337<4>(q,c,sw,blk_bound,sc,stride);
      else e.score=score337<8>(q,c,sw,blk_bound,sc,stride);
    }else e.score = (blk_bound<=4096 ? score290<TREE,2>(q, rows, c, sw, blk_bound, sc, stride) : score290<TREE,4>(q, rows, c, sw, blk_bound, sc, stride));
    stamp_stage(q, sc, QsaStage::score);
    if(fast305){
      e.select=pick373<3>(q,rows,sc.score,stride,sc.nblk,blk_bound,sc.sel,sc.sel_n);
      e.merge_sel=e.select;
      if(audit305){
        // cand buffers are idle for ordered single-pass selection. Before attention,
        // sc.part has enough space for a second full score tensor.
        QsaScratch ref=sc;
        if(raw305)ref.iq=raw305;
        ref.score=reinterpret_cast<uint32_t*>(sc.part);
        ref.sel=sc.cand_id;ref.sel_n=sc.cand_n;
        if(blk_bound<=4096)score290<TREE,2>(q,rows,c,sw,blk_bound,ref,stride);
        else score290<TREE,4>(q,rows,c,sw,blk_bound,ref,stride);
        qsa_select_rows(q,rows,ref.score,stride,ref.nblk,blk_bound,ref);
        verify305(q,stride,blk_bound,pairs305,sc,ref,proof305(q,s.card));
      }
    }else e.select = qsa_select(q, rows, sc.score, stride, sc.nblk, std::max(1, blk_bound), sc, &e.merge_sel);
    stamp_stage(q, sc, QsaStage::select);
  }
  if(u812){
     static bool once=[](){std::fprintf(stderr,"Q4_QA836 direct Q packing, ordered QK TREE=%d\n",int(TREE));return true;}();
     e.attn=attn833<TREE,4,1,8,1,1,1,0>(q,s,rows,c,sw,sc);
  }else e.attn=attn2<QsaKv::i8v4,8,1,TREE,false>(q,s,rows,c,sw,sc);
  if(TREE && rows==8 && s.hkv()==1 && s.lgrp()==8 && q.is_in_order()){
      static const bool msg=std::fputs("Q4_QA437 tree merge U4 SG32\n",stderr)>=0;(void)msg;
      e.merge=merge434<true,4,32,0>(q,s,rows,w.qkv.n,sw,sc);
  }else e.merge=merge<TREE>(q,s,rows,w.qkv.n,sw,sc);
  stamp_stage(q, sc, QsaStage::attention);
}
// The heads' split and the attention kernel's groups (qsa_heads_built, qsa.hpp).
void check_heads(const QsaShape &s, const char *who) {
  if (!qsa_heads_built(s))
    throw std::invalid_argument(std::string(who) + ": heads must split over the cards (whole kv heads per card, or a kv head's q heads over its cards); "
                                "the attention kernel is built for 12 q heads per kv head (12 or 6 per card) and 8 (8 per card: one or two cards)");
}
// The split by tokens' scratch and mailbox (rows: the call's rows).
void check_pair(const QsaShape &s, const float *pend, const QsaPairMail &pm, int rows, const char *who) {
  if (s.kv_ways() == 1) return;
  if (s.hkv() != 1 || !pend || !pm.inbox || !pm.peer_inbox || !pm.error || pm.rows_max < rows)
    throw std::invalid_argument(std::string(who) + ": the KV split by tokens needs one kv head per card, the pending states and the pair's mailbox for " +
                                std::to_string(rows) + " rows (rows_max " + std::to_string(pm.rows_max) + ")");
}

}  // namespace
QsaEvents qsa_decode(sycl::queue &q, const QsaShape &s, int rows, const bf16 *x, const QsaWeights &w, const QsaCache &c, const bf16 *rope,
                     const QsaStep &step, const QsaScratch &sc, const PairWire *wire, int wire_parity, bf16 *out, int qkv_ks, int o_ks) {

  if(rows!=8 || s.hidden!=2048 || s.cards!=2 || s.kv!=QsaKv::i8v4 || s.attn_grp()!=8 || s.hkv()!=1 || s.kv_ways()!=1) {
    static auto orig=reinterpret_cast<decltype(&qsa_decode)>(s842_next_qsa_decode());
    if(!orig)throw std::runtime_error("QSA fallback");
    return orig(q,s,rows,x,w,c,rope,step,sc,wire,wire_parity,out,qkv_ks,o_ks);
  }
  static bool once=[](){std::fprintf(stderr,"Q4_QSA_DECODE S291 SIMD8 scorer\n");return true;}();
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("qsa_decode: rows 1.." + std::to_string(kMaxRows));
  check_heads(s, "qsa_decode");
  if (s.hidden % 64) throw std::invalid_argument("qsa_decode: hidden % 64 == 0");
  if (w.qkv.n < s.qkv_n() || w.qkv.k != s.hidden || w.idx.n < s.idx_n() || w.idx.k != s.hidden || w.o.n != s.hidden || w.o.k != s.o_k() ||
      !w.q_norm || !w.k_norm || !w.iq_norm || !w.ik_norm)
    throw std::invalid_argument("qsa_decode: weight shapes do not match the shape");
  if (c.max_tokens % kQsaPage || c.max_tokens > kQsaMaxTokens || step.pos_bound < rows || step.pos_bound > c.max_tokens)
    throw std::invalid_argument("qsa_decode: pos_bound must lie in [rows, cache.max_tokens], capacity a multiple of 64 up to 1,048,576");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("qsa_decode: a wire is needed exactly with more than one card");
  if (qsa_kv_scaled(s.kv) && (!c.ks || !c.vs)) throw std::invalid_argument("qsa_decode: 8-bit KV needs scale pools");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows > 0 && step.stride < kSegRec))
    throw std::invalid_argument("qsa_decode: segments need records (stride >= kSegRec) and 1..rows rows each");
  if (step.tree && (step.stride < kSegRec || !c.tkc || seg_size(rows, step.seg_rows) > kQsaTreeRows))
    throw std::invalid_argument("qsa_decode: a tree step needs segment records (stride >= kSegRec), the per-row compressed keys (cache.tkc) and "
                                "at most " + std::to_string(kQsaTreeRows) + " rows per segment (got " + std::to_string(seg_size(rows, step.seg_rows)) +
                                "): the 16-entry raw-key ring holds the row slots and the 3 committed keys a straddling block reads");
  if (step.every && step.pos_bound > kQsaTopBlocks * kQsaCompress)
    throw std::invalid_argument("qsa_decode: a step without a select holds rows of at most kQsaTopBlocks complete blocks (pos_bound <= 2,048)");
  check_pair(s, sc.pend, sc.pair, rows, "qsa_decode");
  if (s.kv_ways() > 1 && step.tree && c.tree_row0 < 0)
    throw std::invalid_argument("qsa_decode: a tree step with the KV split by tokens needs the step area (cache.tree_row0)");
  const int stride = static_cast<int>(qsa_score_words(c.max_tokens) / kM), blk_bound = step.pos_bound / kQsaCompress;
  const SegW sw{step.pos, step.stride, step.seg_rows};
  QsaEvents e;
  e.qkv = dense_gemm(q, rows, x, w.qkv, sc.y, qkv_ks);
  const int index_mode270=step.every ? index270::prep_mode()&3 : 0;
  auto *shadow270=index270::mirror;
  index270::mirror=nullptr;
  if(index_mode270>=2){
    if(w.idx.n!=640 || w.idx.k!=2048 || !w.idx.valid() || w.idx.kind!=DenseKind::bf16 ||
       rows!=8 || dense_auto_ksplit(640,2048)!=16 || !q.is_in_order())
       throw std::logic_error("S842 index projection not compatible");
    if(shadow270) dense_gemm(q,rows,x,w.idx,sc.yi);
    auto *dest270=sc.yi+(shadow270?0:512);
    const auto* wb=static_cast<const bf16*>(w.idx.w);
    e.idx=index270::project<8,16,false>(q,x,wb,dest270);
    if(shadow270)e.idx=index270::check(q,sc.yi,shadow270);
    static const bool logged=[](){std::fprintf(stderr,"S842 index tail 128/640 active\n");return true;}();
    (void)logged;
  }else {
    if(shadow270)throw std::logic_error("S842 index audit requires short key projection");
    e.idx = dense_gemm(q, rows, x, w.idx, sc.yi);
  }
  stamp_stage(q, sc, QsaStage::projections);
  if (step.tree) decode_middle<true>(q, s, rows, w, c, rope, sw, sc, blk_bound, stride, step.every, e);
  else decode_middle<false>(q, s, rows, w, c, rope, sw, sc, blk_bound, stride, step.every, e);
  if(out && q4_send842(&q,rows,sc.attn,&w.o,sc.partial,o_ks,wire,out,&e.o,&e.reduce,1))return e;
  e.o = dense_gemm(q, rows, sc.attn, w.o, sc.partial, o_ks);
  if (!out) {  // the sum is left to the next mixer (hc_pair_combine_norm reads sc.partial)
    e.reduce = e.o;
    return e;
  }
  e.reduce = pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}


// S293. The synchronous host controls a pair of in-order queues.
// The flag is scoped to each qsa_rows call by the host-side caller.
namespace {

// S295. Transpose only the temporary BF16 indexer operands, never the persistent KV.
// The 8x8 dot result has query head as its outer axis. One key tile serves NR rows.
// Indexer temporary storage expires before attention's partials are written.
struct Packed295 {
  bf16 *k=nullptr,*q=nullptr;
};
class Reformat295;
sycl::event reformat295(sycl::queue&q,const QsaCache&c,const SegW&sw,const bf16*iq,int m,int keys,Packed295 z){
  const int nk=(keys+7)/8;
  const int nq=m/2; // only complete 64-row score batches read this image
  const bf16 *kc=c.kc;
  const int32_t *pt=c.pages,*rec=sw.rec;
  const int ps=c.slot_pages,st=sw.stride;
  const int n=nk+nq;
  return q.parallel_for<Reformat295>(sycl::nd_range<1>((size_t(n)+15)/16*16,16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    const int u=it.get_global_id(0);
    if(u>=n)return;
    if(u<nk){
      const int slot=st>=kSegRec?rec[kSegSlot]:0;
      const int pg=pt[size_t(slot)*ps+u/2];
      const uint32_t*src=reinterpret_cast<const uint32_t*>(kc+(size_t(pg)*2+(u&1))*1024);
      esimd::simd<uint32_t,8> off(0,256);
#pragma unroll
      for(int j=0;j<8;j++){
        auto a=esimd::gather<uint32_t,64,8>(src+j*8,off);
        esimd::block_store<uint32_t,64>(reinterpret_cast<uint32_t*>(z.k)+size_t(u)*512+j*64,a);
      }
    }else{
      int t=u-nk;
      esimd::simd<bf16,1024> a;
#pragma unroll
      for(int l=0;l<4;l++)a.template select<256,1>(l*256)=esimd::block_load<bf16,256>(iq+size_t(t)*1024+l*256);
#pragma unroll
      for(int j=0;j<8;j++){
        esimd::simd<bf16,128> b;
#pragma unroll
        for(int h=0;h<8;h++)b.template select<16,1>(h*16)=a.template select<16,1>(h*128+j*16);
        esimd::block_store<bf16,128>(z.q+size_t(t)*1024+j*128,b);
      }
    }
  });
}
template<int NR,int NB>class Score295;
template<int NR,int NB>
sycl::event batch295(sycl::queue&q,Packed295 z,int b,int pos,int keys,int stride,uint32_t*out){
  constexpr int G=8, A=NR/2,B=NB/8;
  static_assert((NR==4||NR==8||NR==16)&&(NB==8||NB==16));
  const size_t iters=(keys+NB*G-1)/(NB*G);
  return q.parallel_for<Score295<NR,NB>>(
    sycl::nd_range<2>({64/NR,iters*G},{1,G}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
      const int row=it.get_group(0)*NR,bg=(it.get_group(1)*G+it.get_local_id(1))*NB;
      if(bg>=(pos+row+NR)/4)return;
      const float inv=1.f/sycl::sqrt(128.f);
      const bf16 *qs=z.q+size_t(b+row)*512;
      const bf16 *ks=z.k+size_t(bg)*128;
      esimd::simd<float,64> acc[A*B];
#pragma unroll
      for(int i=0;i<A*B;i++)acc[i]=0.f;
#pragma unroll
      for(int blk=0;blk<8;blk++){
        esimd::simd<bf16,128> kv[B];
#pragma unroll
        for(int h=0;h<B;h++){
          if(!h || bg+8*h<keys)kv[h]=esimd::block_load<bf16,128>(ks+h*1024+blk*128);
          else kv[h]=0.f;
        }
#pragma unroll
        for(int a=0;a<A;a++){
          auto qa=esimd::block_load<bf16,128>(qs+a*1024+blk*128);
#pragma unroll
          for(int h=0;h<B;h++){
            // Keep each group of four heads together. No 8x8 in this body.
#pragma unroll
            for(int rr=0;rr<2;rr++){
              esimd::simd<float,32> dot=acc[a*B+h].template select<32,1>(rr*32);
              esimd::simd<bf16,64> aq=qa.template select<64,1>(rr*64);
              acc[a*B+h].template select<32,1>(rr*32)=xmx::dpas<8,4,float,float,bf16,bf16>(dot,kv[h],aq);
            }
          }
        }
      }
#pragma unroll
      for(int a=0;a<A;a++){
#pragma unroll
        for(int h=0;h<B;h++){
          if(bg+8*h<(pos+row+((a/2)+1)*4)/4){
#pragma unroll
            for(int j=0;j<2;j++){
              esimd::simd<float,8> sum(0.f);
#pragma unroll
              for(int u=0;u<4;u++){
                esimd::simd<float,8> d=acc[a*B+h].template select<8,1>(j*32+u*8);
                d.merge(esimd::simd<float,8>(0.f),d<0.f);
                sum+=d;
              }
              sum*=inv;
              esimd::simd<uint32_t,8> result=sum.template bit_cast_view<uint32_t>();
              result&=0x7fffffffu;
              esimd::block_store<uint32_t,8>(out+size_t(row+a*2+j)*stride+bg+h*8,result);
            }
          }
        }
      }
    });
}

thread_local int phase293=0;
class Pack293;
class Unpack293;
sycl::event pack293(sycl::queue&q,const QsaRowsScratch&rs,int lo,int hi) {
  auto src=rs.sel;
  auto dst=reinterpret_cast<uint16_t*>(rs.part);
  const int begin=lo*4;
  const int n=(hi-lo)*4;
  if(n<=0)throw std::runtime_error("S293 no producer rows");
  return q.parallel_for<Pack293>(sycl::nd_range<1>(size_t((n+15)&~15),16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    int i=it.get_global_id(0);
    if(i>=n)return;
    auto a=esimd::block_load<int32_t,128>(src+(i+begin)*128);
    esimd::simd<uint16_t,128> b=a;
    esimd::block_store<uint16_t,128>(dst+(i+begin)*128,b);
  });
}
sycl::event unpack293(sycl::queue&q,const QsaRowsScratch&rs,int lo,int hi) {
  auto dst=rs.sel;
  auto sn=rs.sel_n;
  auto src=reinterpret_cast<const uint16_t*>(rs.part);
  const int begin=lo*4;
  const int n=(hi-lo)*4;
  if(n<=0)throw std::runtime_error("S293 no consumer rows");
  return q.parallel_for<Unpack293>(sycl::nd_range<1>(size_t((n+15)&~15),16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    int i=it.get_global_id(0);
    if(i>=n)return;
    auto a=esimd::block_load<uint16_t,128>(src+(i+begin)*128);
    esimd::simd<int32_t,128> b=a;
    esimd::block_store<int32_t,128>(dst+(i+begin)*128,b);
    if(!(i&3))sn[(i+begin)/4]=512;
  });
}
}
class KeyPack359;
class KeyUnpack359;
extern "C" void q4_key359(sycl::queue *q,float *y,float *keys,int lo,int hi,bool publish){
  if(!q || !q->is_in_order() || !y || !keys || lo<0 || hi<=lo || hi>2560)
    throw std::runtime_error("S359 conversion range");
  auto *dst=reinterpret_cast<qsa_bf16*>(keys);
  if(publish){
    q->parallel_for<KeyPack359>(sycl::range<1>(size_t(hi-lo)*128),[=](sycl::id<1> id){
       int r=lo+int(id[0])/128, j=int(id[0])%128;
       dst[r*128+j]=qsa_bf16(y[r*640+512+j]);
    });
  }else{
    q->parallel_for<KeyUnpack359>(sycl::range<1>(size_t(hi-lo)*640),[=](sycl::id<1> id){
       int r=lo+int(id[0])/640, j=int(id[0])%640;
       y[r*640+j]=(j<512)?0.f:static_cast<float>(dst[r*128+j-512]);
    });
  }
}
extern "C" int q4_switch293(int phase) {
  if(phase<0||phase>2||((phase==0)==(phase293==0)))return -1;
  phase293=phase;return 0;
}

QsaEvents qsa_rows(sycl::queue &q, const QsaShape &s, int m, const bf16 *x, const QsaWeights &w, const QsaCache &c, const bf16 *rope,
                   const int32_t *words, int word_stride, int64_t pos0, const QsaScratch &sc, const QsaRowsScratch &rs, const PairRowsWire *wire,
                   int wire_parity, bf16 *out, std::optional<int64_t> bound, std::span<const QsaMember> mem) {

  if(s.hidden!=2048 || s.cards!=2 || s.kv!=QsaKv::i8v4 || s.attn_grp()!=8 || s.hkv()!=1 || s.kv_ways()!=1 ||
     pf_tiles()!=kQsaPfTiles || qsa_pf_xmx_mode()!=2 || !mem.empty()) {
    if(phase293)throw std::runtime_error("S293 shape unsupported");
    static auto orig=reinterpret_cast<decltype(&qsa_rows)>(s842_next_qsa_rows());
    if(!orig)throw std::runtime_error("QSA prefill fallback");
    return orig(q,s,m,x,w,c,rope,words,word_stride,pos0,sc,rs,wire,wire_parity,out,bound,mem);
  }
  static bool once291=[](){std::fprintf(stderr,"Q4_QSA_PREFILL S291 SIMD8 scorer\n");return true;}();
  // PF_FUSED: with `mem` the call's m rows are several members' rows; the projections and the o / pair stages run once over all of
  // them, each member's prep / attention / merge on its own words and position (the members run one after the other, like the lanes did)
  const bool group = !mem.empty();
  if (m < 1 || (!group && pos0 + m > c.max_tokens)) throw std::invalid_argument("qsa_rows: rows / capacity");
  if (group && bound) throw std::invalid_argument("qsa_rows: a fused group takes no bound");
  if (group) {
    int sum = 0;
    for (const QsaMember &mb : mem) {
      if (mb.rel != sum || mb.m < 1 || !mb.words || mb.pos0 < 0 || mb.pos0 + mb.m > c.max_tokens || (mb.pos0 + mb.m) / kQsaCompress > kQsaTopBlocks)
        throw std::invalid_argument("qsa_rows: a fused group's members are contiguous, in the cache and select-free (end <= 512 blocks)");
      sum += mb.m;
    }
    if (sum != m) throw std::invalid_argument("qsa_rows: a fused group's members must add up to the call's rows");
  }
  if (bound && (*bound < pos0 + m || *bound > c.max_tokens)) throw std::invalid_argument("qsa_rows: the bound must hold the call's rows and fit the cache");
  check_heads(s, "qsa_rows");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("qsa_rows: a wire is needed exactly with more than one card");
  if (wire && wire->split && s.cards != 2 && s.cards != kWireCardsMax) throw std::invalid_argument("qsa_rows: the split sum is two- or four-card");
  if (wire && wire->split && wire->send && wire->send->sp && wire->send->sp->cards != s.cards)
    throw std::invalid_argument("qsa_rows: the split's cards differ from the shape's");
  if (!rs.q || !rs.iq || !rs.nblk || !rs.sel || !rs.sel_n || !rs.score || !rs.part)
    throw std::invalid_argument("qsa_rows: the stage-B scratch is not allocated");
  static_assert(kQsaRowsBatch % kM == 0, "batches start on a 4-row slice");
  if (qsa_kv_scaled(s.kv) && (!c.ks || !c.vs)) throw std::invalid_argument("qsa_rows: 8-bit KV needs scale pools");
  check_pair(s, rs.pend, rs.pair, m, "qsa_rows");
  QsaEvents e;
  // one launch when both bodies pair (m <= 16: direct qkv + one-tile idx; the same bits)
  if(rs.a8.ready){
    if(phase293!=1 || !rs.a8.row || !rs.a8.q || !rs.a8.s || !rs.between || w.idx.n!=640 ||
       w.qkv.n!=4608 || m%128 || rs.sel_lo!=s.card*m/2 || rs.sel_hi!=(s.card+1)*m/2 ||
       !std::getenv("Q4_QX359") || std::getenv("Q4_QCHK293"))
      throw std::runtime_error("S359 projection preconditions");
    static const bool ready359=std::fputs("Q4_QX359 projection active\n",stderr)>=0;(void)ready359;
    e.idx=pf_dense(q,m,w.qkv,x,s.hidden,PfOut{rs.y,nullptr,w.qkv.n},&rs.a8);
  }else if(phase293!=2) e.idx = pf_dense_pair(q, m, w.qkv, x, s.hidden, PfOut{rs.y, nullptr, w.qkv.n}, w.idx, x, s.hidden, PfOut{rs.yi, nullptr, w.idx.n}, true, nullptr,
                        rs.a8.on());  // qkv on W8A8 when set, idx on bf16 weights
  e.qkv = e.idx;
  // prefill profiling (rs.trace): each launch's event under its stage
  auto traced = [&](QsaStage stage, const sycl::event &ev) {
    if (rs.trace) rs.trace->add(static_cast<int>(stage), ev);
    return ev;
  };
  traced(QsaStage::projections, e.idx);
  const QsaMember one{0, m, words, pos0};
  const std::span<const QsaMember> members = group ? mem : std::span<const QsaMember>(&one, 1);
  const std::optional<int64_t> bound0 = bound;
  const QsaRowsScratch rs0 = rs;
  const bool split = s.kv_ways() > 1;  // (after the loop: the pair's one combine)
  for (const QsaMember &mb : members) {  // (a call of one member: the loop runs once on the call's own rows and names)
  const int m = mb.m;
  const int32_t *const words = mb.words;
  const int64_t pos0 = mb.pos0;
  const std::optional<int64_t> bound = group ? std::nullopt : bound0;
  QsaRowsScratch rs = rs0;  // the member's rows of the call's buffers
  {
    const size_t rel = static_cast<size_t>(mb.rel);
    rs.y += rel * w.qkv.n;
    rs.yi += rel * w.idx.n;
    rs.attn += rel * s.o_k();
    if (group && rs.pend) {
      const size_t pw = rel * static_cast<size_t>(s.hq()) * kQsaPairWords;
      rs.pend += pw;
      if (rs.pair.inbox) rs.pair.inbox += pw;
      if (rs.pair.peer_inbox) rs.pair.peer_inbox += pw;
    }
  }
  // score rows spaced by this call's blocks (or the bound's), not the capacity's (the same bits)
  const int stride = static_cast<int>(qsa_score_words(static_cast<int>(bound ? *bound : pos0 + m)) / kM);
  // prep over the chunk: every row's K / V / compressed keys are in the cache before any row reads
  QsaScratch v = sc;
  v.y = rs.y;
  v.yi = rs.yi;
  v.q = rs.q;
  v.iq = rs.iq;
  v.nblk = rs.nblk;
  // the chunk is one segment: slice 0's word (a record with word_stride >= kSegRec) names the slot
  const int rec_stride = word_stride >= kSegRec ? word_stride : 0;
  const SegW all{words, rec_stride, 0};
  if(phase293!=2){
  e.prep = traced(QsaStage::prep, prep<QsaKv::i8v4,false>(q, s, m, w, c, rope, all, v, m));
  traced(QsaStage::prep, ring_tail(q, m, w.idx.n, all, rs.yi, c.ring));
  }
  // the batch's scratch: its rows of the per-row buffers, the shared per-batch ones
  auto batch_of = [&](int b) {
    QsaScratch u = v;
    u.y = rs.y + static_cast<size_t>(b) * w.qkv.n;
    u.q = rs.q + static_cast<size_t>(b) * s.attn_hq() * kD;
    u.iq = rs.iq + static_cast<size_t>(b) * kQsaIdxHeads * kID;
    u.nblk = rs.nblk + b;
    u.sel = rs.sel + static_cast<size_t>(b) * kQsaTopBlocks;
    u.sel_n = rs.sel_n + b;
    u.attn = rs.attn + static_cast<size_t>(b) * s.o_k();
    u.score = rs.score;
    u.part = rs.part;
    return u;
  };
  // S297. Only while producing a staged selection. No raw KV layout changes.
  // Reuse part, which is idle in this phase. The later transfer overwrites it.
  // The consumer and the optional independent second pass use the unmodified IQ and KC.
  Packed295 packed297;
  if(phase293==1 && m>=512 && pos0>=4096 && pos0+m<=262144 && !bound && rs.part_rows>=m
     && !split && rs.between && rs.sel_hi>rs.sel_lo && rs.sel_lo%4==0 && q.is_in_order()){
    const int keys=int((pos0+m)/4);
    const size_t ke=size_t((keys+15)&~15)*128,qe=size_t(m)*512;
    size_t maxbytes=qsa_part_floats_tiles(s,rs.part_rows,kQsaPfTiles)*4;
    if((ke+qe)*2<=maxbytes && (reinterpret_cast<uintptr_t>(rs.part)&4095u)==0){
       packed297.k=reinterpret_cast<bf16*>(rs.part);
       packed297.q=packed297.k+ke;
       reformat295(q,c,all,rs.iq,m,keys,packed297);
       static const bool packed_msg297=std::fputs("Q4_SCORE297 Q-major 8x16 packed selection\n",stderr)>=0;(void)packed_msg297;
    }
  }
  // score + select of rows [b, b + rows) (only when a row of them has more than 512 complete blocks: below that the
  // selection is every block, which attn / merge take directly); returns whether it launched
  auto select_rows = [&](int b, int rows) {
    const SegW pos{words + static_cast<size_t>(b / kM) * word_stride, rec_stride, 0};  // == pos0 + b
    const QsaScratch u = batch_of(b);
    const int blk_bound = static_cast<int>((bound ? *bound : pos0 + b + rows) / kQsaCompress);  // >= the batch's largest nblk
    if (blk_bound <= kQsaTopBlocks) return false;
    if(packed297.k && rows==64 && b%4==0){
      e.score=traced(QsaStage::score,batch295<8,16>(q,packed297,b,int(pos0+b),blk_bound,stride,u.score));
    }else e.score = traced(QsaStage::score, score290<false,4>(q, rows, c, pos, blk_bound, u, stride));
    // one select launch at any depth, a work-group per row (an exact top-k: the same bits as qsa_select)
    if(phase293==1&&blk_bound<=65536){
      static const bool compact_msg305=std::fputs("Q4_PP305 compact selection\n",stderr)>=0;(void)compact_msg305;
      e.select=traced(QsaStage::select,pick373<3>(q,rows,u.score,stride,u.nblk,blk_bound,u.sel,u.sel_n));
    }else e.select = traced(QsaStage::select, qsa_select_rows(q, rows, u.score, stride, u.nblk, blk_bound, u));
    e.merge_sel = e.select;
    return true;
  };
  // the selects of this card's rows first, then the caller's share, then every row's attention
  const bool owner = rs.between && rs.sel_hi > rs.sel_lo;
  if(phase293){
    if(!q.is_in_order() || !owner || !wire || !wire->split || !wire->send || split || pos0<4096 || pos0+m>262144 ||
       rs.trace || bound || !rs.part || rs.part_rows<m || rs.sel_lo%4 || rs.sel_lo<0 || rs.sel_hi>m || s.card<0 || s.card>1)
      throw std::runtime_error("S293 preconditions");
    int lo=0,hi=0;
    pair_split_owner_rows(s.card,m,&lo,&hi,2);
    if(lo<rs.sel_lo || hi>rs.sel_hi || hi<=lo || !(lo==0 || hi==m))throw std::runtime_error("S293 row range");
    static bool emit293=[](){std::fprintf(stderr,"Q4_SPLIT293 batched selection u16\n");return true;}();
    if(phase293==1) {
      for(int b=rs.sel_lo;b<rs.sel_hi;b+=kQsaRowsBatch)
        if(!select_rows(b,std::min(kQsaRowsBatch,rs.sel_hi-b)))throw std::runtime_error("S293 empty selection");
      e.select=pack293(q,rs,lo,hi);
      (*rs.between)(&e.select);
      return e;
    }
    int pl=0,ph=0;pair_split_owner_rows(s.card^1,m,&pl,&ph,2);
    e.select=unpack293(q,rs,pl,ph);
    if(std::getenv("Q4_QCHK293")){
      // Save the actual owner and received selections before any independent re-evaluation.
      const size_t count=size_t(m)*512;
      std::vector<int32_t> got(count+m),want(count+m),nb(m);
      q.memcpy(got.data(),rs.sel,count*4);
      q.memcpy(got.data()+count,rs.sel_n,m*4);
      q.memcpy(nb.data(),rs.nblk,m*4).wait_and_throw();
      for(int b=0;b<m;b+=kQsaRowsBatch)
        if(!select_rows(b,std::min(kQsaRowsBatch,m-b)))throw std::runtime_error("S293 check select");
      q.memcpy(want.data(),rs.sel,count*4);
      q.memcpy(want.data()+count,rs.sel_n,m*4).wait_and_throw();
      for(int r=0;r<m;r++){
        if(nb[r]<512 || nb[r]>65536 || got[count+r]!=512 || want[count+r]!=512)
          throw std::runtime_error("S293 count mismatch");
        for(int j=0;j<512;j++){
          size_t i=size_t(r)*512+j;
          if(got[i]!=want[i] || got[i]<0 || got[i]>=nb[r] || (j&&got[i]<=got[i-1])) {
            std::fprintf(stderr,"S293 mismatch rank=%d p=%lld m=%d r=%d j=%d actual=%d ref=%d\n",s.card,(long long)pos0,m,r,j,got[i],want[i]);
            throw std::runtime_error("S293 bad selection");
          }
        }
      }
      std::fprintf(stderr,"Q4_QCHK293 card=%d pos=%lld rows=%d recv=%d bad=0\n",s.card,(long long)pos0,m,ph-pl);
    }
  } else if (owner) {
    if (rs.sel_lo % kM || rs.sel_lo < 0 || rs.sel_hi > m) throw std::invalid_argument("qsa_rows: the owner rows [sel_lo, sel_hi) of the call (sel_lo on a 4-row slice)");
    bool any = false;
    for (int b = rs.sel_lo; b < rs.sel_hi; b += kQsaRowsBatch) any |= select_rows(b, std::min(kQsaRowsBatch, rs.sel_hi - b));
    (*rs.between)(any ? &e.merge_sel : nullptr);
  }
  // The prefill walks pf_tiles() tiles per work-group (online softmax), a batch of rows per launch, then the batch's
  // merge. The split by tokens instead walks a row's whole half in one work-group whose states go straight to the pair
  // (attn's kWhole): one launch over the call's rows after every select, no partials and no fold. With the decode's
  // tiling (pf_tiles() 1, the tests' bit contract) it runs the decode's launches per batch.
  const int tpw = pf_tiles();
  const bool whole = split && tpw != 1;
  // (attention batch: rs.part_rows rows at the 8-tile tiling without the split, the selects of its 64-row batches first)
  const int ba = tpw != 1 && !split && rs.part_rows > kQsaRowsBatch ? rs.part_rows / kQsaRowsBatch * kQsaRowsBatch : kQsaRowsBatch;
  for (int b = 0; b < m; b += ba) {
    const int rows = std::min(ba, m - b);
    const SegW pos{words + static_cast<size_t>(b / kM) * word_stride, rec_stride, 0};  // == pos0 + b
    if (!owner)
      for (int sb = b; sb < b + rows; sb += kQsaRowsBatch) select_rows(sb, std::min(kQsaRowsBatch, b + rows - sb));
    if (whole) continue;
    const QsaScratch u = batch_of(b);
    e.attn = traced(QsaStage::attention, qsa_attn_pf2(q, rows, s.hkv(), s.attn_hq(), c, pos.rec, pos.stride, pos.seg_rows, u.q, u.sel, u.sel_n, u.part, false));
    e.merge = traced(QsaStage::attention, merge(q, s, rows, w.qkv.n, pos, u, tpw));
  }
  }
  if (wire && wire->split && wire->send) {
    // the peer's rows first, their copy beside the own rows
    const int H = s.hidden, K = s.o_k();
    // (four cards = every other card's rows, [0, lo) and [hi, m); two: the peer's, the same launch)
    auto o_rows = [&](int r0, int rn) {
      return traced(QsaStage::out, pf_dense(q, rn, w.o, rs.attn + static_cast<size_t>(r0) * K, K, PfOut{rs.partial + static_cast<size_t>(r0) * H, nullptr, H}, rs.a8.on()));
    };
    int lo = 0, hi = 0;
    pair_split_owner_rows(s.card, m, &lo, &hi, wire->send->sp->cards);
    if (lo > 0) o_rows(0, lo);
    if (hi < m) o_rows(hi, m - hi);
    e.send = traced(QsaStage::out, pair_split_send(q, wire->send->side, s.card, m, H, rs.partial, *wire->send->sp, wire->send->seq));
    if (hi > lo) e.o = o_rows(lo, hi - lo);
  } else {
    e.o = traced(QsaStage::out, pf_dense(q, m, w.o, rs.attn, s.o_k(), PfOut{rs.partial, nullptr, s.hidden}, rs.a8.on()));
  }
  if (!wire || !wire->split) e.reduce = traced(QsaStage::out, pair_reduce_rows(q, m, s.hidden, rs.partial, wire, wire_parity, out));
  return e;
}

}  // namespace xenithium::kernels
