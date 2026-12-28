// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
namespace h263 {
using xenithium::kernels::DenseWeights;
using xenithium::kernels::head243::dot;
class Maximum265;
class Cut265;
struct Aux {float* max;float* cut;};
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
   if(rank==goal-1)buf.cut[r]=v;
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
