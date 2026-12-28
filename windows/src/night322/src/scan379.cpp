// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <cstdio>
// Local DG2 port: corrected native sqrt for positive norms.
#include "arc_sqrt.hpp"
// Modified locally in 2026 for Intel DG2: split DPAS and row-based loads.
#include "arc_dg2.hpp"
// Xenithium · GDN prefill recurrence as a chunked bf16-DPAS scan.
#include "xenithium/kernels/linear_attention/gdn_scan.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <functional>
#include <stdexcept>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = gdn_bf16;

class GsPackDg2;
class GsTilesDg2;
class GsNormDg2;
inline esimd::simd<bf16,128> read_a_dg2(uint32_t loc) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16,128> halves=esimd::slm_block_load<bf16,128>(loc),a;
#pragma unroll
  for(int r=0;r<8;++r){
    a.select<8,1>(r*16)=halves.select<8,1>(r*8);
    a.select<8,1>(r*16+8)=halves.select<8,1>(r*8+64);
  }
  return a;
}

constexpr int kD = kGdnDim;  // 128
constexpr int kC = kGdnChunk;  // 64 rows per chunk
// Per (chunk,value head); DG2 uses two contiguous 8-column tiles for each logical 16 columns.
// B blocks are 128 bf16 (16 k x 8 n, VNNI: element
// ((k % 16) / 2) * 16 + (n % 8) * 2 + (k & 1)).
constexpr size_t kWkE = static_cast<size_t>(kC) * kD;  // Wk^T: k = c, n = i, blocks [ib 4][cb 8]; Qg^T the same
constexpr size_t kKtE = kWkE;  // Kt: k = i, n = c, blocks [cb 8][ib 4]
constexpr size_t kMtE = static_cast<size_t>(kC) * kC;  // M^T: k = j, n = i, blocks [ib 4][jb 4] (jb <= ib written)
constexpr size_t kUvE = static_cast<size_t>(kD) * kC;  // Uv^T fp32 [r 128][i 64]

// gdn_rows' norm helpers, verbatim (the folded norm must give its bits)
template <int N>
inline esimd::simd<float, N> round_bf16(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  return esimd::simd<float, N>(esimd::simd<bf16, N>(v));
}
template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}
inline float rsqrt_ieee(float v) SYCL_ESIMD_FUNCTION {
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), ::arc_dg2::sqrt_norm(esimd::simd<float, 1>(v)))[0];
}

inline int clamp_accept(int a) { return a < 0 ? 0 : (a > kGdnRows ? kGdnRows : a); }

}  // namespace

sycl::event gdn_scan_pack_dg2(sycl::queue &q, const GdnShape &sh, int m, int pos, const int32_t *accept, const float *qn, const float *kn, const float *cv,
                     const float *gate, const float *lgate, float *S, bf16 *o, const GdnScanScratch &sc, const GdnScanNorm &nm, int part, int snap_pos,
                     sycl::event *pre_ev, const int32_t *rec, size_t slot_S);


GdnScanSizes gdn_scan_sizes(const GdnShape &s, int rows_max) {
  const size_t units = static_cast<size_t>(gdn_scan_max_chunks(rows_max)) * s.vh();
  return GdnScanSizes{units * kWkE, units * kMtE, units * kUvE, units};
}

template<bool tiled>
inline void write372(uint32_t off,esimd::simd<bf16,64> v) SYCL_ESIMD_FUNCTION {
  if constexpr(tiled){
    // Adjacent lanes publish the lower and upper eight columns of each
    // row of a single 8 x 16 operand. All stores touch disjoint words.
    const auto col=(off&128u)>>3;
    const esimd::simd<uint32_t,32> i(0,1);
    const esimd::simd<uint32_t,32> at=(off&~255u)+col+(i/4)*32u+(i%4)*4u;
    esimd::slm_scatter<uint32_t,32>(at,v.bit_cast_view<uint32_t>());
  }else esimd::slm_block_store<bf16,64>(off,v);
}
template<bool tiled>
inline esimd::simd<bf16,128> read372(uint32_t off) SYCL_ESIMD_FUNCTION {
  if constexpr(tiled)return esimd::slm_block_load<bf16,128>(off);
  return read_a_dg2(off);
}
template<int mode> class Tiles377;
class GsNorm379;
sycl::event gdn_scan(sycl::queue &q, const GdnShape &sh, int m, int pos, const int32_t *accept, const float *qn, const float *kn, const float *cv,
                     const float *gate, const float *lgate, float *S, bf16 *o, const GdnScanScratch &sc, const GdnScanNorm &nm, int part, int snap_pos,
                     sycl::event *pre_ev, const int32_t *rec, size_t slot_S) {
  constexpr int mode=8;
  static const bool live=std::fputs("Q4_GS379 active geometry 377/8\n",stderr)>=0;(void)live;
  if (rec && part != 0) throw std::invalid_argument("gdn_scan: the snapshot split takes the host's position and state");
  const int vh = sh.vh(), VW = sh.val_w();
  const int nmax = gdn_scan_max_chunks(m);
  if (nmax == 0) return {};
  bf16 *wk = sc.wk, *qg = sc.qg, *kt = sc.kt, *mt = sc.mt, *ktl = sc.kt_lo;
  float *uv = sc.uv, *gcv = sc.gc;

  auto pre=gdn_scan_pack_dg2(q,sh,m,pos,accept,qn,kn,cv,gate,lgate,S,o,sc,nm,part,snap_pos,pre_ev,rec,slot_S);
  if (pre_ev) *pre_ev = pre;

  const float *nz = nm.z, eps = nm.eps;
  const int ldz = nm.ldz;
  const bf16 *nw = nm.w;
  const bool nswish = nm.swish;
  bf16 *ny = nm.y;
  // One group owns W/2 value rows. Every state tile is still
  // accumulated in temporal order by a single work-item.
  bf16 *tmp_o=ny?ny:o;
  constexpr int W=mode%3==0?32:(mode%3==1?16:64);
  constexpr int H=W/2, N=256/W;
  constexpr bool tiledU=(mode/3)%2, zip=mode>=6;
  static_assert(N*H==128);
  auto out_ev=q.parallel_for<Tiles377<mode>>(sycl::nd_range<1>(static_cast<size_t>(vh)*N*W,W),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    constexpr uint32_t kSU=W*128, kSL=W*192;
    esimd::slm_init<W*256>();
    const int block=static_cast<int>(it.get_group(0)), hv=block/N, strip=block%N, tid=static_cast<int>(it.get_local_id(0));
    const int li=zip?((tid%2)*H+tid/2):tid;
    const int kr=li/16, kc=li%16, r0=strip*H+kr*8;
    const int A=clamp_accept(accept[0]), T=A+m;
    int lead,full;
    gdn_scan_split((rec?rec[kSegPos]:pos)-A,T,lead,full);
    float *Sp=(rec?S+static_cast<size_t>(rec[kSegSlot])*slot_S:S)+(static_cast<size_t>(hv)*kD+r0)*kD+kc*8;
    esimd::simd<float,64> St;
#pragma unroll
    for(int rr=0;rr<8;++rr)
      St.select<8,1>(rr*8)=esimd::block_load<float,8>(Sp+rr*kD);
    int ch0=0,ch1=full;
    if(part!=0){
      int j=(snap_pos-(pos-A)-lead)/kC;
      j=j<0?0:(j>full?full:j);
      if(part==1)ch1=j;else ch0=j;
    }
    const int xr=(li%H)/8, xc=li%8;
    const bool isX=li<H;
    const int xr0=strip*H+xr*8;
    for(int ch=ch0;ch<ch1;++ch){
      const size_t unit=static_cast<size_t>(ch)*vh+hv;
      const uint32_t su=uint32_t(li%H)*128u;
      // A stored as adjacent 8x8 halves for the two neighbouring columns.
      write372<(0)>(li*128u,esimd::simd<bf16,64>(St));
      const bf16 *B0=(isX?wk:qg)+unit*kWkE+xc*8*128;
      const float gc=gcv[unit];
      esimd::simd<float,64> XY(0.f),Ut;
      if(isX){
#pragma unroll
        for(int rr=0;rr<8;rr++)Ut.select<8,1>(rr*8)=esimd::block_load<float,8>(uv+unit*kUvE+(xr0+rr)*kC+xc*8);
      }
      esimd::barrier();
#pragma unroll
      for(int cb=0;cb<8;++cb){
        auto a=read372<(0)>(uint32_t(xr*8+cb)*256u);
        auto b=esimd::block_load<bf16,128>(B0+cb*128);
        XY=xmx::dpas<8,8,float,float,bf16,bf16>(XY,b,a);
      }
      if(isX){
        Ut-=XY;
        const esimd::simd<bf16,64> uh(Ut);
        const esimd::simd<bf16,64> ul(Ut-esimd::simd<float,64>(uh));
        write372<(tiledU)>(kSU+su,uh);
        write372<(tiledU)>(kSL+su,ul);
      }
      esimd::barrier();
      // O = Y + M (Uh + Ul). Keep order of both bf16 products and of time tiles.
      if(!isX){
#pragma unroll
        for(int jb=0;jb<4;++jb)if(jb<=xc/2){
          auto b=esimd::block_load<bf16,128>(mt+unit*kMtE+(xc*4+jb)*128);
          auto a=read372<(tiledU)>(kSU+uint32_t(xr*4+jb)*256u);
          auto al=read372<(tiledU)>(kSL+uint32_t(xr*4+jb)*256u);
          XY=xmx::dpas<8,8,float,float,bf16,bf16>(XY,b,a);
          XY=xmx::dpas<8,8,float,float,bf16,bf16>(XY,b,al);
        }
        const int row=lead+ch*kC+xc*8-A;
#pragma unroll
        for(int j=0;j<8;++j)if(row+j>=0){
          const esimd::simd<float,8> values=XY.select<8,8>(j);
          esimd::block_store<bf16,8>(tmp_o+static_cast<size_t>(row+j)*VW+hv*kD+xr0,esimd::simd<bf16,8>(values));
        }
      }
      // FP32 recurrence with three cross-terms in the original order.
      St*=gc;
#pragma unroll
      for(int jb=0;jb<4;++jb){
        auto b=esimd::block_load<bf16,128>(kt+unit*kKtE+(kc*4+jb)*128);
        auto bl=esimd::block_load<bf16,128>(ktl+unit*kKtE+(kc*4+jb)*128);
        auto a=read372<(tiledU)>(kSU+uint32_t(kr*4+jb)*256u);
        auto al=read372<(tiledU)>(kSL+uint32_t(kr*4+jb)*256u);
        St=xmx::dpas<8,8,float,float,bf16,bf16>(St,b,a);
        St=xmx::dpas<8,8,float,float,bf16,bf16>(St,bl,a);
        St=xmx::dpas<8,8,float,float,bf16,bf16>(St,b,al);
      }
      // The next state store is disjoint from U, and the next first barrier
      // finishes all U readers before any next-chunk writes to U.
    }
#pragma unroll
    for(int rr=0;rr<8;++rr)esimd::block_store<float,8>(Sp+rr*kD,St.select<8,1>(rr*8));
  });
  if(!ny)return out_ev;
  return q.parallel_for<GsNorm379>(sycl::range<1>(static_cast<size_t>(m)*vh),[=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
    const int hv=idx[0]%vh,row=idx[0]/vh,A=clamp_accept(accept[0]);
    int lead,full;
    gdn_scan_split((rec?rec[kSegPos]:pos)-A,A+m,lead,full);
    const int rel=row+A-lead;
    if(rel<0 || rel>=full*kC)return;
    if(part!=0){
      const int j=(snap_pos-(pos-A)-lead)/kC;
      if(part==1?rel/kC>=j:rel/kC<j)return;
    }
    bf16 *dst=ny+static_cast<size_t>(row)*VW+hv*kD;
    const esimd::simd<float,kD> ov=esimd::block_load<bf16,kD>(dst);
    const float rr=rsqrt_ieee(esimd::reduce<float>(ov*ov,std::plus<>())/static_cast<float>(kD)+eps);
    const esimd::simd<float,kD> wn=esimd::block_load<bf16,kD>(nw);
    const esimd::simd<float,kD> z=round_bf16<kD>(esimd::block_load<float,kD>(nz+static_cast<size_t>(row)*ldz+hv*kD));
    esimd::simd<float,kD> gate=sigmoid_v<kD>(z);
    if(nswish)gate=z*gate;
    const esimd::simd<float,kD> yv=ov*rr*wn*gate;
    esimd::block_store<bf16,kD>(dst,esimd::simd<bf16,kD>(yv));
  });
}


} // namespace xenithium::kernels
