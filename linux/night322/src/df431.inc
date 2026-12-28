// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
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
namespace df431 {
namespace e=sycl::ext::intel::esimd;
namespace mx=sycl::ext::intel::esimd::xmx;
using bf=df_bf16;
using e::simd;
using e::simd_mask;
template<int R,int K> class DfPartial;
template<int R,int K,int B,int ALT> class DfMerge;
template<int R,int K>
sycl::event partial(sycl::queue&q,const int32_t *rec,const bf*qb,const bf*kb,const bf*vb,const DfRing&ring,float*part,bf*out,bool causal) {
  constexpr int NC=65,D=128,Q=R*8,W=64;
  constexpr uint32_t SQ=0,SK=16384,SV=24576,SS=K==1?SK:(K==2?SQ:32768),SP=K==1?SQ:(K==2?SK:40960),SZ=K?32768:49152;
  static_assert(R==8 || R==4);
  const bf *rk=ring.k,*rv=ring.v;
  const int cap=ring.ring;
  constexpr float neg=-std::numeric_limits<float>::infinity();
  float *ml=part+Q*NC*D;
  return q.parallel_for<DfPartial<R,K>>(sycl::nd_range<1>(size_t(NC)*W,W),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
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
    simd<float,64> scores(0.f);
    if(t<R*4){
      int j=t/4,kb8=t%4;
#pragma unroll
      for(int b=0;b<8;b++){
        auto a=e::slm_block_load<bf,128>(SQ+(b*Q+j*8)*32);
        auto k=e::slm_block_load<bf,128>(SK+kb8*2048+b*256);
        scores=mx::dpas<8,8,float,float,bf,bf>(scores,k,a);
      }
      scores*=0.08838834764831845f;
    }
    // All consumers have finished the DPAS chain before recycling either input.
    if constexpr(K!=0)e::barrier();
    if(t<R*4){
      int j=t/4,kb8=t%4;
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
}
template<int R,int K,int B,int ALT>
sycl::event tiled(sycl::queue&q,const int32_t *rec,const bf*qb,const bf*kb,const bf*vb,const DfRing&ring,float*part,bf*out,bool causal) {
  constexpr int NC=65,D=128,Q=R*8,W=64;
  constexpr uint32_t SQ=0,SK=16384,SV=24576,SS=K==1?SK:(K==2?SQ:32768),SP=K==1?SQ:(K==2?SK:40960),SZ=K?32768:49152;
  static_assert(R==8 || R==4);
  const bf *rk=ring.k,*rv=ring.v;
  const int cap=ring.ring;
  constexpr float neg=-std::numeric_limits<float>::infinity();
  float *ml=part+Q*NC*D;
  partial<R,K>(q,rec,qb,kb,vb,ring,part,out,causal);
  return q.submit([&](sycl::handler &h){
    sycl::local_accessor<float,1> f(sycl::range<1>(NC),h);
    h.parallel_for<DfMerge<R,K,B,ALT>>(sycl::nd_range<1>(size_t(Q)*D,D),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]]{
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
      auto read=[&](int c){return part[(c*Q+n)*D+d];};
      if constexpr(B==0){
#pragma unroll 4
        for(int c=0;c<NC;c++)if(f[c]!=0.f)o+=f[c]*read(c);
      }else{
        int count=sycl::min(64,(rec[kDfRecStart]+31)/32);
        // Complete row sets have all 64 full/partial entries defined.
        // For short prompts only read the entries produced above.
        int base=0;
        if constexpr(ALT==3){
          if(count==64){
#pragma unroll
            for(int start=0;start<64;start+=B){
              float xs[B],ws[B];
#pragma unroll
              for(int j=0;j<B;j++){xs[j]=read(start+j);ws[j]=f[start+j];}
#pragma unroll
              for(int j=0;j<B;j++)if(ws[j]!=0.f)o+=ws[j]*xs[j];
            }
            base=64;
          }
        }
#pragma unroll 1
        for(;base+B<=count;base+=B){
          float xs[B],ws[B];
#pragma unroll
          for(int j=0;j<B;j++){xs[j]=read(base+j);ws[j]=f[base+j];}
#pragma unroll
          for(int j=0;j<B;j++){
            if constexpr(ALT==0||ALT==3) {if(ws[j]!=0.f)o+=ws[j]*xs[j];}
            else if constexpr(ALT==1){o+=ws[j]*(ws[j]==0.f?0.f:xs[j]);}
            else { float sum=o+ws[j]*xs[j]; o=ws[j]==0.f?o:sum; }
          }
        }
#pragma unroll 4
        for(int c=base;c<count;c++)if(f[c]!=0.f)o+=f[c]*read(c);
        if(f[64]!=0.f)o+=f[64]*read(64);
      }
      out[n*D+d]=bf(den>0.f?o/den:0.f);
    });
  });
}
}
}
