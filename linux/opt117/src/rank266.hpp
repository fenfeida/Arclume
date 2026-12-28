// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Private approximate DFlash projection. Never used in the target model.
// Packed as [col/8][k/128][k/32][(k/8)%4][col%8][4 B].
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <thread>
#include <vector>
namespace rk266 {
using b16=sycl::ext::oneapi::bfloat16;
using u8=uint8_t;
namespace e=sycl::ext::intel::esimd;
namespace m=e::xmx;
constexpr int V=81984,W=2048,M=8,C=128,G=W/C,T=V/8;
struct Work {
 u8* w;float* ws;u8* a;float* as;uint32_t* unsafe;float* cut;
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
  e::simd<uint32_t,C> bits=a.bit_cast_view<uint32_t>();
  bool invalid=((bits&0x7f800000u)==0x7f800000u).any()||(peak>0.f&&peak<1.e-21f)||peak>1.e20f;
  b.unsafe[g*8+r]=invalid;
  if(!g)b.cut[r]=-3.40281e38f;
  if(invalid){a=0.f;peak=0.f;}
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
namespace rk266 {
using xenithium::kernels::DenseWeights;
using xenithium::kernels::head243::dot;
class Maximum265;
class Cut265;
struct Aux {float* max;float* cut;uint32_t* unsafe;};
inline void threshold(sycl::queue&q,float*y,Aux buf,int goal){
 // Interleave token IDs across 128 sublists to reduce frequency skew.
 // The k-th largest sublist maximum is a lower bound on the k-th logit.
 q.parallel_for<Maximum265>(sycl::nd_range<1>(8*128,16),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL{
   int j=it.get_global_id(0),r=j/128,u=j%128;
   auto p=y+r*V+u*32;
   e::simd<float,32> best(-3.40281e38f);
#pragma unroll 4
   for(int k=0;k<20;k++)best=e::max(best,e::block_load<float,32>(p+k*4096));
   if(u<2) best=e::max(best,e::block_load<float,32>(p+81920));
   buf.max[j]=e::hmax<float>(best);
 });
 q.parallel_for<Cut265>(sycl::nd_range<1>(8*128,16),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL{
   int j=it.get_global_id(0),r=j/128,u=j%128;
   e::simd<float,128> all=e::block_load<float,128>(buf.max+r*128);
   float v=buf.max[j];
   e::simd<int32_t,128> ix(0,1),hit(0);
   hit.merge(1,(all>v)|((all==v)&(ix<u)));
   int rank=e::reduce<int>(hit,std::plus<>());
   if(rank==goal-1){
     auto bad=e::block_load<uint32_t,128>(buf.unsafe);
     if(!(bad!=0u).any())buf.cut[r]=v;
   }
 });
}
// Each group refines 16 columns if any of their logits survive. The
// drafter's original W8 is reused; the target always uses its full head.
template<int KS>class Revisit265;
template<int KS>
inline sycl::event rerank(sycl::queue&q,const b16*x,const DenseWeights&w,float*y,Aux buf){
 constexpr int T=V/16;
 auto b=static_cast<const int8_t*>(w.w);auto*s=w.scale;
 static_assert(KS==8);
 return q.parallel_for<Revisit265<KS>>(sycl::nd_range<1>(T*KS,KS),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL{
   int t=it.get_group(0),p=it.get_local_id(0);
   e::slm_init<KS*512>();
   auto py=y+p*V+t*16;
   auto block=e::block_load<float,16>(py);
   float cut=buf.cut[p];
   e::slm_scalar_store<uint32_t>(p*4u,(block>=cut).any()?1u:0u);
   e::barrier();
   auto active=e::slm_block_load<uint32_t,8>(0);
   if(!(active!=0u).any()){
      e::block_store<float,16>(py,e::simd<float,16>(-1.e30f));
      return;
   }
   e::barrier();
   e::simd<float,64> lo(0.f),hi(0.f);
   for(int g=p*8;g<(p+1)*8;g++){
      const int8_t* wp=b+((g/4)*T+t)*2048+(g%4)*512;
      e::simd<b16,256> xa;
      {
        #pragma unroll
        for(int r=0;r<8;r++) xa.select<32,1>(r*32)=e::block_load<b16,32>(x+r*2048+g*32);
      }
      #pragma unroll
      for(int j=0;j<2;j++){
        auto v=e::block_load<int8_t,256>(wp+j*256);
        e::simd<int8_t,128> l,h;
        e::simd<b16,128> a;
                #pragma unroll
        for(int i=0;i<8;i++){
          a.select<16,1>(i*16)=xa.select<16,1>(i*32+j*16);
          l.select<16,1>(16*i)=v.select<16,1>(32*i);
          h.select<16,1>(16*i)=v.select<16,1>(32*i+16);
        }
        if(j==0){lo=dot<0>(lo,a,l);hi=dot<0>(hi,a,h);}
        else {lo=dot<1>(lo,a,l);hi=dot<1>(hi,a,h);}
      }
   }
   e::slm_block_store<float,64>(p*512u,lo);
   e::slm_block_store<float,64>(p*512u+256u,hi);
   e::barrier();
   e::simd<float,8> a(0.f),b2(0.f);
#pragma unroll
   for(int k=0;k<KS;k++){
     a+=e::slm_block_load<float,8>(k*512u+p*32u);
     b2+=e::slm_block_load<float,8>(k*512u+256u+p*32u);
   }
   e::simd<float,16> v;
   v.select<8,1>(0)=a;v.select<8,1>(8)=b2;
   e::block_store<float,16>(py,e::simd<float,16>(v*e::block_load<float,16>(s+t*16)));
 });
}
}
