// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Private approximate DFlash projection. Never used in the target model.
// Packed as [col/8][k/128][k/32][(k/8)%4][col%8][4 B].
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <thread>
#include <vector>
namespace h263 {
using b16=sycl::ext::oneapi::bfloat16;
using u8=uint8_t;
namespace e=sycl::ext::intel::esimd;
namespace m=e::xmx;
constexpr int V=81984,W=2048,M=8,C=128,G=W/C,T=V/8;
struct Work {
 u8* w;float* ws;u8* a;float* as;
};
inline size_t at(int t,int r,int g,int k){
 return size_t(g*(T/2)+t/2)*2048+((k/16)*8+(k%16)/2)*32+(t%2)*16+r*2+k%2;
}
inline size_t where(int t,int r,int g,int k){
 return size_t(t*G+g)*512+(k/8)*32+r*4+k%8/2;
}
static void pack(const int8_t*raw,const float*scale,u8*dst,float*store,int nth=4){
 auto work=[&](int start){
   for(int t=start;t<T;t+=nth) for(int g=0;g<G;g++)for(int r=0;r<8;r++){
     float v[C];int peak=0;
     for(int k=0;k<C;k++){int q=raw[at(t,r,g,k)];v[k]=float(q);peak=std::max(peak,std::abs(q));}
     // Lloyd refinement with a separate step per output column and group.
     float f=std::max(1.f,peak/7.5f);
     for(int pass=0;pass<3;pass++){
       float dot=0,ss=0;float inv=1.f/f;
       for(int k=0;k<C;k++){
         auto z=std::max(-8.f,std::min(7.f,std::nearbyint(v[k]*inv)));
         dot+=v[k]*z;ss+=z*z;
       }
       if(ss>0)f=dot/ss;
     }
     store[(t*G+g)*8+r]=f*scale[t*8+r];
     auto quant=[&](int k){return (std::max(-8,std::min(7,int(std::nearbyint(v[k]/f))))&15);};
     for(int k=0;k<C;k+=2)dst[where(t,r,g,k)]=u8(quant(k)|(quant(k+1)<<4));
   }
 };
 std::vector<std::thread> jobs;
 for(int i=1;i<nth;i++)jobs.emplace_back(work,i);
 work(0);for(auto&j:jobs)j.join();
}
class Act;
inline void act(sycl::queue&q,const b16*x,Work b) {
 q.parallel_for<Act>(sycl::nd_range<1>(G*8,8),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL {
  int r=it.get_local_id(0),g=it.get_group(0);
  e::simd<float,C> a=e::block_load<b16,C>(x+r*W+g*C);
  auto peak=e::hmax<float>(e::abs(a));
  b.as[g*8+r]=peak/127.f;
  auto y=e::rnde<float,C>(a*(peak>0.f?127.f/peak:0.f));
  e::simd<int8_t,C> z=e::max(e::min(y,127.f),-127.f);
#pragma unroll
  for(int j=0;j<4;j++)e::block_store<int8_t,32>(reinterpret_cast<int8_t*>(b.a)+g*C*8+j*256+r*32,z.select<32,1>(j*32).read());
 });
}
template<int PF>class Score;
template<int PF>
inline sycl::event coarse(sycl::queue&q,Work p,float*y){
 return q.parallel_for<Score<PF>>(sycl::nd_range<1>(T,8),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL{
   int t=it.get_global_id(0);
   e::simd<float,64> sum(0.f);
#pragma unroll 1
   for(int g=0;g<G;g++){
     auto b=p.w+(t*G+g)*512;
     if constexpr(PF>0){
       if(g+PF<G){
#pragma unroll
         for(int k=0;k<2;k++)e::prefetch<uint32_t,64>(reinterpret_cast<uint32_t*>(b+PF*512+k*256),
           e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
       }
     }
     auto val=e::block_load<u8,512>(b);
     auto ws=e::block_load<float,8>(p.ws+(t*G+g)*8);
     auto as=e::block_load<float,8>(p.as+g*8);
     e::simd<int32_t,64> acc(0);
#pragma unroll
     for(int j=0;j<4;j++){
       auto a=e::block_load<u8,256>(p.a+(g*4+j)*256);
       e::simd<u8,128> v=val.select<128,1>(j*128);
       acc=m::dpas<8,8,int32_t,int32_t,u8,u8,m::dpas_argument_type::s4,m::dpas_argument_type::s8>(acc,v,a);
     }
#pragma unroll
     for(int r=0;r<8;r++){
       auto row=e::simd<float,8>(acc.select<8,1>(r*8));
       sum.select<8,1>(r*8)=sum.select<8,1>(r*8)+(row*float(as[r]))*ws;
     }
   }
#pragma unroll
   for(int r=0;r<8;r++)e::block_store<float,8>(y+r*V+t*8,sum.select<8,1>(r*8).read());
 });
}
}
