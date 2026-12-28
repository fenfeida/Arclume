// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <dlfcn.h>
// DG2 / A770. Retile immutable W8 projections for native SIMD8 verification.
// Model lifetime is explicitly bounded. No entries are made for general tensors.
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <map>
#include <tuple>
#include <mutex>
#include <memory>
#include <vector>
namespace xenithium::kernels {
using bf16=sycl::ext::oneapi::bfloat16;


namespace native_pack {int8_t* get(sycl::queue&,const DenseWeights&);}
namespace b176 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
template<int K,int KS,int G,int L,int M=8> class P181;
template<int K,int KS,int G,int L,int M=8>
sycl::event down(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<P181<K,KS,G,L,M>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*G*(8/M)),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*256*G>();
    const int tile=it.get_global_id(0)/(KS*(8/M)),part=it.get_local_id(0)%KS;
    const int rb=(it.get_local_id(0)/KS)%(8/M)*M;
    const unsigned off=(tile%G)*KS*256u+rb*32u;
    e::simd<float,M*8> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      auto *wb=b+size_t(tile)*(8*K)+g*512;
      auto raw=e::block_load<int8_t,512>(wb);
      e::simd<bf16,M*64> a;
#pragma unroll
      for(int r=0;r<M;r++) a.template select<64,1>(r*64)=e::block_load<bf16,64>(x+(rb+r)*K+g*64);
      if(L&&g+1<(part+1)*(2*P)){
#pragma unroll
        for(int t=0;t<2;t++)e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(wb+512+256*t),e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
      }
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
        e::simd<bf16,M*16> av;
#pragma unroll
        for(int r=0;r<M;r++){
          av.template select<16,1>(r*16)=a.template select<16,1>(r*64+j*16);
        }
        // All int8 codes are representable as BF16, no rounding needed.
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        // Break the repeated 8x8 src/dst read-suppression pattern at
        // entry to the dot group. The two 4x8 ops preserve the FMA order.
        if constexpr(M==8){if (j==0) {
          e::simd<float,32> lo=acc.template select<32,1>(0), hi=acc.template select<32,1>(32);
          e::simd<bf16,64> al=av.template select<64,1>(0), ah=av.template select<64,1>(64);
          acc.template select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
          acc.template select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
        } else {
          acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }}else{acc=mx::dpas<8,M,float,float,bf16,bf16>(acc,bv,av);}
      }
    }
    e::slm_block_store<float,M*8>(off+part*256u,acc);
    e::barrier();
    for(int rr=part;rr<M;rr+=KS){
      e::simd<float,8> sum(0.f);
#pragma unroll
      for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(off+p*256u+rr*32u);
      sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
    }
  });
}
}
namespace native8 {
// These two specializations receive the original, checked immutable
// native8 buffers. Packing, model lifetime and graph behavior are unchanged.
template<int K,int KS>sycl::event down(sycl::queue&,const bf16*,const DenseWeights&,float*,const int8_t*);
template<>sycl::event down<2048,4>(sycl::queue&q,const bf16*x,const DenseWeights&w,float*y,const int8_t*b){
  static bool once=[](){std::fprintf(stderr,"Q4_W8_181 KS=4 mixed entry.\n");return true;}();
  if(w.n==2048){
   static bool marker=[](){std::fprintf(stderr,"Q4_W8_181 KS=4 M4 N2048\n");return true;}();
   return b176::down<2048,4,2,0,4>(q,x,w,y,b);
  }
  return b176::down<2048,4,2,0,8>(q,x,w,y,b);
}
template<>sycl::event down<2048,16>(sycl::queue&q,const bf16*x,const DenseWeights&w,float*y,const int8_t*b){
  static bool once=[](){std::fprintf(stderr,"Q4_W8_181 KS=16 mixed entry.\n");return true;}();
  return b176::down<2048,16,1,0,8>(q,x,w,y,b);
}
template<>sycl::event down<2048,2>(sycl::queue&q,const bf16*x,const DenseWeights&w,float*y,const int8_t*b){
 if(w.n==4608||w.n==6144){
  static bool marker=[](){std::fprintf(stderr,"Q4_W8_181 KS=2 M4 N4608/6144\n");return true;}();
  return b176::down<2048,2,2,0,4>(q,x,w,y,b);
 }
 static auto orig=reinterpret_cast<decltype(&down<2048,2>)>(dlsym(RTLD_NEXT,"_ZN9xenithium7kernels7native84downILi2048ELi2EEEN4sycl3_V15eventERNS4_5queueEPKNS4_3ext6oneapi8bfloat16ERKNS0_12DenseWeightsEPfPKa"));
 if(!orig)throw std::runtime_error("KS2 fallback unavailable");
 return orig(q,x,w,y,b);
}
}
}
