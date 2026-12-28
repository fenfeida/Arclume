// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <cstdio>
#include <cstdlib>
// Local DG2 port: corrected native sqrt for positive norms.
#include "arc_sqrt.hpp"
// Modified locally in 2026 for Intel DG2: split DPAS and row-based loads.
#include "arc_dg2.hpp"
// Xenithium · the hyper-connection mixer's fast path (ESIMD): combine + norm in one launch,
// silu + up GEMM + gate mix in another. Same rounding points as the unfused kernels in hc.cpp;
// the transcendental functions are the hardware ones (exp, sqrt), so the results stay within
// the mixer bound of the host reference rather than bit-equal to the SYCL path.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/residual/hc_up_mix_body.hpp"
#include "xenithium/rt/card.hpp"

#include "comm/split_sum_esimd.hpp"

namespace xenithium::kernels {
namespace dg2pf {
bool gate699(sycl::queue &,int,const DenseWeights &,const hc_bf16 *,hc_bf16 *);
}
namespace n409 {
namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = esimd::xmx;
using bf16 = hc_bf16;

constexpr int kW = kHcUpMixTileCols;  // columns per tile
constexpr int kKCall = 16;
constexpr int kCallElems = kDenseCallElems;  // 256
constexpr int kGroup = 128;
constexpr int kNormParts = 8;  // work-items per (row, stream)
constexpr int kNormChunk = 64;  // bf16 per load
constexpr int kStreams = kHcUpMixStreams;  // the fused up-mix is built for 4 streams
constexpr int kMaxLowrank = 512;
constexpr int kUpMixKSplit = kHcUpMixKSplit;  // hc_up_mix_body.hpp: one k split for every row count

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

inline float combine_scale(const float *inj_row, int inj_col, int st, int S) SYCL_ESIMD_FUNCTION {
  const float l = static_cast<float>(bf16(inj_row[inj_col + st]));
  esimd::simd<float, 1> lv(l / static_cast<float>(S));
  return 2.f * static_cast<float>(sigmoid_v<1>(lv)[0]);
}

// norm_reg's body for one item: PER values of one (row, stream) at res + base (and xn + base), the stream's norm
// weights at w_st. block_chunk(j) gives the block's j-th kNormChunk values of the item's part (COMBINE only). The
// kNormParts items of the stream store their partial sums of squares at SLM byte slm_parts + 4 p and every item adds
// them in part order after a barrier of the whole work-group (all its items must call this).
template <bool COMBINE, int PER, class BlockChunk>
inline void norm_part(bf16 *res, size_t base, BlockChunk block_chunk, float m, const bf16 *w_st, uint32_t slm_parts, int p, int H, float eps,
                      bf16 *xn) SYCL_ESIMD_FUNCTION {
  static_assert(PER % kNormChunk == 0, "whole chunks per item");
  constexpr int kCh = PER / kNormChunk;
  esimd::simd<float, PER> vals;
  esimd::simd<float, kNormChunk> acc(0.f);
#pragma unroll
  for (int j = 0; j < kCh; ++j) {
    esimd::simd<float, kNormChunk> v = esimd::block_load<bf16, kNormChunk>(res + base + j * kNormChunk);
    if constexpr (COMBINE) {
      const esimd::simd<float, kNormChunk> b = block_chunk(j);
      const esimd::simd<bf16, kNormChunk> r = b * m + v;  // one mad per element, as norm_fast
      v = r;
    }
    vals.template select<kNormChunk, 1>(j * kNormChunk) = v;
    acc += v * v;
  }
  esimd::simd<bf16, PER> wv;
#pragma unroll
  for (int j = 0; j < kCh; ++j)
    wv.template select<kNormChunk, 1>(j * kNormChunk) = esimd::block_load<bf16, kNormChunk>(w_st + p * PER + j * kNormChunk);
  esimd::slm_block_store<float, 1>(slm_parts + static_cast<uint32_t>(p * sizeof(float)), esimd::simd<float, 1>(esimd::reduce<float>(acc, std::plus<>())));
  esimd::barrier();
  const esimd::simd<float, kNormParts> parts = esimd::slm_block_load<float, kNormParts>(slm_parts);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kNormParts; ++i) ss += parts[i];
  const esimd::simd<float, 1> mean(ss / static_cast<float>(H) + eps);
  const float rr = esimd::div_ieee(esimd::simd<float, 1>(1.f), ::arc_dg2::sqrt_norm(mean))[0];
#pragma unroll
  for (int j = 0; j < kCh; ++j) {
    const esimd::simd<float, kNormChunk> v = vals.template select<kNormChunk, 1>(j * kNormChunk);
    if constexpr (COMBINE) esimd::block_store<bf16, kNormChunk>(res + base + j * kNormChunk, esimd::simd<bf16, kNormChunk>(v));
    const esimd::simd<float, kNormChunk> y = v * rr;
    const esimd::simd<float, kNormChunk> wf = wv.template select<kNormChunk, 1>(j * kNormChunk);
    esimd::block_store<bf16, kNormChunk>(xn + base + j * kNormChunk, esimd::simd<bf16, kNormChunk>(y * wf + y));  // Gemma (1 + w)
  }
}


#include "fuse409.inc"
}
}

#include "begin411.inc"
namespace {
class Gate695;
sycl::event staged695(sycl::queue &q,int m,const hc_bf16 *partial,const hc_bf16 *xn,hc_bf16 *dst){
    constexpr int h=2048,n=8192;
    return q.parallel_for<Gate695>(sycl::range<1>(size_t(m)*h),[=](sycl::id<1> ii){
      int i=int(ii[0]), c=i%h,r=i/h;
      float sum=0;
  #pragma unroll
      for(int b=0;b<4;b++) {
        int col=b*h+c, at=r*n+col;
        hc_bf16 gate=partial[at];
        float a=1.f/(1.f+sycl::exp(-float(gate)));
        sum=sycl::fma(a,float(xn[at]),sum);
      }
      dst[i]=hc_bf16(sum*.25f);
    });
}
class Dg2ScaleGate4;
inline float sigmoidf(float x){ return 1.f / (1.f + sycl::exp(-x)); }
class HcGateMix16;
// hc_gate_mix on a bf16 gate: the same operations on the same bf16 values.
sycl::event hc_gate_mix16(sycl::queue &q, const HcShape &s, int rows, const hc_bf16 *gate, const hc_bf16 *xn, hc_bf16 *out) {
  const int H = s.hidden, S = s.streams;
  return q.parallel_for<HcGateMix16>(sycl::range<1>(static_cast<size_t>(rows) * H), [=](sycl::id<1> id) {
    const int row = static_cast<int>(id[0]) / H, c = static_cast<int>(id[0]) % H;
    float acc = 0.f;
    for (int st = 0; st < S; ++st) {
      const size_t at = (static_cast<size_t>(row) * S + st) * H + c;
      acc = sycl::fma(sigmoidf(static_cast<float>(gate[at])), static_cast<float>(xn[at]), acc);
    }
    out[static_cast<size_t>(row) * H + c] = hc_bf16(acc / static_cast<float>(S));
  });
}
}  // namespace

HcEvents execute411(const Packet &packet, sycl::queue &q, const HcShape &s, int r0, int r1, const HcState &st, const hc_bf16 *block, const HcWeights &w,
                            const HcRowsScratch &sc, hc_bf16 *out) {
  if (w.down.k != s.width() || w.down.n < s.lowrank || w.up.n != s.width() || w.up.k != s.lowrank)
    throw std::invalid_argument("hc_mixer_rows: weight shapes do not match the mixer");
  if (block && st.lora_ld < s.lowrank + s.streams) throw std::invalid_argument("hc_mixer_rows: no injection logits pending for the combine");
  if (!hc_fast_supported(s) || !sc.xn || !sc.s || !sc.gate || !sc.part) throw std::invalid_argument("hc_mixer_rows: shape or scratch");
  if (r0 < 0 || r1 <= r0) throw std::invalid_argument("hc_mixer_rows: row range");
  HcEvents e;
  const int W = s.width(), H = s.hidden, dn = w.down.n, m = r1 - r0;
  // Rows [r0, r1) of the chunk's buffers; the scratch is per call (from its start).
  const float *inj = block ? st.lora[st.lcur] + static_cast<size_t>(r0) * st.lora_ld : nullptr;
  float *lora = st.lora[st.lcur ^ 1] + static_cast<size_t>(r0) * dn;
  hc_bf16 *res = st.res[st.cur] + static_cast<size_t>(r0) * W;
  const hc_bf16 *blk = block ? block + static_cast<size_t>(r0) * H : nullptr;
  if(!blk || packet.dst!=blk || packet.queue!=&q || !inj || !w.norm ||
     r0!=packet.lo || r1!=packet.hi || s.hidden!=2048 || s.streams!=4 || s.lowrank!=256)
    throw std::runtime_error("S411 mismatched HC packet");
  n409::Inputs data{m,packet.part,packet.packet,packet.dst,packet.extra,packet.scale,
                    res,inj,st.lora_ld,w.norm,s.eps,sc.xn};
  if(packet.extra){
    static const bool used=std::fputs("Q4_HC411 sum add and norm\n",stderr)>=0;(void)used;
    e.norm=n409::fuse<true,64>(q,data);
  }else{
    static const bool used=std::fputs("Q4_HC411 sum and norm\n",stderr)>=0;(void)used;
    e.norm=n409::fuse<false,64>(q,data);
  }
  const int groups = (w.down.k + 127) / 128;
  const int ks = std::min(kHcDownKs, groups);  // by shape, never by rows: any row split keeps every bit
  pf_dense_splitk(q, m, w.down, sc.xn, W, sc.part, dn, ks, 0, sc.a8.on());
  e.down = hc_sum_silu(q, s, m, dn, ks, sc.part, w.down.kind == DenseKind::i8 ? w.down.scale : nullptr, lora, sc.s);
  auto *g699=reinterpret_cast<hc_bf16*>(sc.gate);
  if(s.hidden==2048&&s.streams==4&&!sc.a8.on()&&dg2pf::gate699(q,m,w.up,sc.s,g699)){
    e.up=staged695(q,m,g699,sc.xn,out+size_t(r0)*H);
    return e;
  }
  if (s.hidden==2048 && s.streams==4 && !sc.a8.on() &&
      dg2pf::up_dot(q,m,w.up,sc.s,sc.gate)) {
    constexpr int n=8192,h=2048;
    const auto *partial=sc.gate;
    const auto *scale=w.up.scale;
    const auto *xn=sc.xn;
    auto *dst=out+size_t(r0)*H;
    e.up=q.parallel_for<Dg2ScaleGate4>(sycl::range<1>(size_t(m)*h),[=](sycl::id<1> ii){
      int i=int(ii[0]), c=i%h,r=i/h;
      float sum=0;
  #pragma unroll
      for(int b=0;b<4;b++) {
        int col=b*h+c, at=r*n+col;
        hc_bf16 gate=hc_bf16(partial[at]*scale[col]);
        float a=1.f/(1.f+sycl::exp(-float(gate)));
        sum=sycl::fma(a,float(xn[at]),sum);
      }
      dst[i]=hc_bf16(sum*.25f);
    });
    return e;
  }

  // The up GEMM + gate mix in one launch (same bits; the gate never goes through memory).
  if (!sc.split_up_mix && !sc.a8.on() && m > kHcUpMixRowsMin) {
    e.up = hc_up_mix_rows(q, s, m, w.up, sc.s, sc.xn, out + static_cast<size_t>(r0) * H);
    return e;
  }
  // The gate in bf16 (the mix rounds it to bf16 first: bit-identical), half its bytes both ways.
  auto *g16 = reinterpret_cast<hc_bf16 *>(sc.gate);
  pf_dense(q, m, w.up, sc.s, s.lowrank, PfOut{nullptr, g16, W}, sc.a8.on());
  e.up = hc_gate_mix16(q, s, m, g16, sc.xn, out + static_cast<size_t>(r0) * H);
  return e;
}

static_assert(std::is_same_v<decltype(&execute411),Run>);
extern "C" Run q4_execute411(){return &execute411;}
}
