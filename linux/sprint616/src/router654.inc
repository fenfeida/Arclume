// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Eight rows, 272 router scores, 2048 inputs, sixteen ordered partials.
// The held-out tail columns are kept so the stride and logits ABI remain untouched.
#include "xenithium/kernels/gemm/dense.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
namespace xenithium::kernels::arc654 {
namespace e=sycl::ext::intel::esimd;
namespace xmx=e::xmx;
using bf=sycl::ext::oneapi::bfloat16;
template<int M,int N,bool PACK,int UNROLL>class Router;
template<int M,int N,bool PACK,int UNROLL=1>
sycl::event project(sycl::queue &q,const bf *x,const bf *w,float *y) {
 static_assert((M==8||M==4)&&(N==8||N==16)&&(!PACK||N==8));
 constexpr int tiles=272/N,groups=tiles*(8/M),P=16;
 return q.parallel_for<Router<M,N,PACK,UNROLL>>(sycl::nd_range<1>(groups*P,P),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
   e::slm_init<P*M*N*sizeof(float)>();
   const int id=it.get_group(0),p=it.get_local_id(0);
   const int col=id/(8/M),r0=(id%(8/M))*M;
   const bf* base=PACK?w+(p*34+col)*1024:w+(p*17+col/(16/N))*2048;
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
      e::block_store<float,8>(y+(r0+r)*272+col*N+side*8,sum);
   }
 });
}
}
