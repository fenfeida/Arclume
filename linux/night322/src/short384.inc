// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Same walk over K as the full 16x16 prefill matrix. Reuse HC-up's
// exact 8-column packed bytes and keep the BF16 final step here.
namespace short384 {
namespace e=sycl::ext::intel::esimd;
namespace xmx=e::xmx;
using bf=sycl::ext::oneapi::bfloat16;
template<int M,int L,int G,bool Inner> class Up384;
template<int M,int L,int G,bool Inner>
sycl::event run(sycl::queue&q,int m,const bf*a,const int8_t*b,const float*sc,bf*y){
  constexpr int K=256,N=8192,P=N/8;
  int nr=(m+M-1)/M;
  return q.parallel_for<Up384<M,L,G,Inner>>(sycl::nd_range<1>(nr*P,G),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    int i=it.get_global_id(0);
    const int t=Inner ? i/nr : i%P, r0=(Inner ? i%nr : i/P)*M;
    const auto *w=b+size_t(t)*8*K;
    const int last=m-1;
    e::simd<float,M*8> acc(0.f);
#pragma unroll 2
    for(int g=0;g<4;g++){
      auto raw=e::block_load<int8_t,512>(w+g*512);
      e::simd<bf,M*64> x;
#pragma unroll
      for(int j=0;j<M;j++)
        x.template select<64,1>(j*64)=e::block_load<bf,64>(a+((r0+j)<last?r0+j:last)*K+g*64);
#pragma unroll
      for(int s=0;s<4;s++){
        e::simd<bf,M*16> aa;
#pragma unroll
        for(int j=0;j<M;j++)aa.template select<16,1>(j*16)=x.template select<16,1>(j*64+s*16);
        e::simd<int8_t,128> bi=raw.select<128,1>(s*128);
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> u=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf,128> bb=u.bit_cast_view<bf>();
        if constexpr(M==8&&L){
          if(s==0){
            e::simd<float,32> lo=acc.template select<32,1>(0),hi=acc.template select<32,1>(32);
            e::simd<bf,64> al=aa.template select<64,1>(0),ah=aa.template select<64,1>(64);
            acc.template select<32,1>(0)=xmx::dpas<8,4,float,float,bf,bf>(lo,bb,al);
            acc.template select<32,1>(32)=xmx::dpas<8,4,float,float,bf,bf>(hi,bb,ah);
          }else acc=xmx::dpas<8,8,float,float,bf,bf>(acc,bb,aa);
        }else acc=xmx::dpas<8,M,float,float,bf,bf>(acc,bb,aa);
      }
    }
    auto scale=e::block_load<float,8>(sc+t*8);
#pragma unroll
    for(int r=0;r<M;r++)if(r0+r<m){
      e::simd<bf,8> out=acc.template select<8,1>(r*8)*scale;
      e::block_store<bf,8>(y+(r0+r)*N+t*8,out);
    }
  });
}
}
