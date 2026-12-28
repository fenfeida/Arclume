// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S651. Keep the original eight ordered parts and the four 64-lane chunks per part.
// Split only independent lanes of the same four multiply-adds. Reconstitute the
// original vector before the reduction, including its signed zeros.
#include "arc_sqrt.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include <sycl/ext/intel/esimd.hpp>
namespace xenithium::kernels::arc844 {
namespace e=sycl::ext::intel::esimd;
using bf=hc_bf16;
template<int L,bool STORE_EARLY,int Size,int Plan>class Norm;
template<int L,bool STORE_EARLY,int Size,int Plan>
sycl::event joined(sycl::queue &q,const HcShape &s,bf *res,const bf *block,const float *inj,int ld,const bf *w,bf *xn,const int8_t *b,const int8_t *up) {
 constexpr int V=64/L,M=8*V;
 static_assert(L==64 || L==32 || L==16);
 const float eps=s.eps;
 static_assert(M==8 && Size>0 && Size<=16);
 constexpr int Extra=Plan==1?0:Plan==2?Size*68:68;
 
 return q.parallel_for<Norm<L,STORE_EARLY,Size,Plan>>(sycl::nd_range<1>((32+Extra)*M,M),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    e::slm_init<(V==1?32:2080)>();
    using U=uint32_t;
    const int group=it.get_group(0),id=it.get_local_id(0),p=id/V,z=id%V;
    const int g=Plan==3?group-Extra:group;
    auto read=[&](int tile,int i) SYCL_ESIMD_FUNCTION {
       const int z=(tile/32)*131072+(tile%32)*256+i*8192;
       e::prefetch<U,64>(reinterpret_cast<const U*>(b+z),e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::cached>});
    };
    if constexpr(Plan==1) {
#pragma unroll
      for(int i=0;i<Size;i++) {
        read(group*8+id,i);read(group*8+id+256,i);
      }
    } else if(g<0 || g>=32) {
       const int tid=(Plan==3?group:group-32)*8+id;
       if constexpr(Plan==2)read(tid/Size,tid%Size);
       else {
#pragma unroll
         for(int i=0;i<Size;i++)read(tid,i);
       }
       return;
    }
    const int r=g/4,c=g%4;
    const int within=p*256+z*L;
    auto *a=res+g*2048+within;
    const auto *b=block+r*2048+within;
    const auto *ww=w+c*2048+within;
    e::simd<float,4*L> resident,bv,weight;
    #pragma unroll
    for(int j=0;j<4;j++){
       resident.template select<L,1>(j*L)=e::block_load<bf,L>(a+j*64);
       bv.template select<L,1>(j*L)=e::block_load<bf,L>(b+j*64);
       weight.template select<L,1>(j*L)=e::block_load<bf,L>(ww+j*64);
    }
    const float l=static_cast<float>(bf(inj[r*ld+256+c]));
    const e::simd<float,1> lv(l/4.f);
    const float m=2.f*static_cast<float>(e::inv(e::simd<float,1>(1.f)+e::exp(-lv))[0]);
    e::simd<float,L> acc(0.f);
    #pragma unroll
    for(int j=0;j<4;j++){
       e::simd<float,L> v=resident.template select<L,1>(j*L);
       const e::simd<float,L> block_values=bv.template select<L,1>(j*L);
       const e::simd<bf,L> combined=block_values*m+v;
       v=combined;
       if constexpr(STORE_EARLY)e::block_store<bf,L>(a+j*64,combined);
       resident.template select<L,1>(j*L)=v;
       acc+=v*v;
    }
    if constexpr(V==1){
       e::slm_block_store<float,1>(p*4u,e::simd<float,1>(e::reduce<float>(acc,std::plus<>())));
    }else{
       e::slm_block_store<float,L>(32u+id*(4u*L),acc);
       e::barrier();
       if(id<8) {
          auto full=e::slm_block_load<float,64>(32u+id*256u);
          e::slm_block_store<float,1>(id*4u,e::simd<float,1>(e::reduce<float>(full,std::plus<>())));
       }
    }
    e::barrier();
    auto parts=e::slm_block_load<float,8>(0);
    float ss=0.f;
    #pragma unroll
    for(int j=0;j<8;j++)ss+=parts[j];
    const e::simd<float,1> mean(ss/2048.f+eps);
    const float rr=e::div_ieee(e::simd<float,1>(1.f),::arc_dg2::sqrt_norm(mean))[0];
    #pragma unroll
    for(int j=0;j<4;j++){
       const e::simd<float,L> v=resident.template select<L,1>(j*L);
       if constexpr(!STORE_EARLY)e::block_store<bf,L>(a+j*64,e::simd<bf,L>(v));
       const e::simd<float,L> y=v*rr;
       const e::simd<float,L> wf=weight.template select<L,1>(j*L);
       e::block_store<bf,L>(xn+g*2048+within+j*64,e::simd<bf,L>(y*wf+y));
    }
 });
}
}
