// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

// S296 isolated feasibility test. Only exactly FP16-representable input is accepted.
// Never used as a model path. V1 has the original BF16 code; V2/3 are FP16 upper bounds.
namespace fast296{
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
using hf=sycl::half;
class Image296;
inline sycl::event image(sycl::queue&q,const bf16*x,bf16*t){
  return q.parallel_for<Image296>(sycl::nd_range<1>(256,16),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL{
    int i=it.get_global_id(0),r=i%8,j=i/8;
    auto v=e::block_load<bf16,64>(x+r*2048+j*64);
#pragma unroll
    for(int m=0;m<4;m++)e::block_store<bf16,16>(t+(4*j+m)*128+r*16,v.select<16,1>(m*16).read());
  });
}
template<int V>inline auto expand(e::simd<int8_t,128> b) SYCL_ESIMD_FUNCTION{
  if constexpr(V==1){
    e::simd<float,128> f=b;
    e::simd<uint16_t,128> w=f.bit_cast_view<uint16_t>().select<128,2>(1);
    e::simd<bf16,128> ret=w.bit_cast_view<bf16>();
    return ret;
  }else if constexpr(V==2){
    e::simd<hf,128> v=b;
    return v;
  }else{
    e::simd<uint16_t,128> h=b.bit_cast_view<uint8_t>().read();
    h^=uint16_t(0x6480);
    e::simd<hf,128> v=h.bit_cast_view<hf>();
    return e::simd<hf,128>(v-hf(1152.0f));
  }
}
template<int KS,int V,int G=2> class Linear296;
template<int KS,int V,int G=2>
sycl::event project(sycl::queue&q,const void*packed,int N,float*out,const int8_t*b,const float*scale){
  constexpr int K=2048,M=4,GP=K/64/KS;
  using bf=std::conditional_t<V==1,bf16,hf>;
  auto x=static_cast<const bf*>(packed);
  return q.parallel_for<Linear296<KS,V,G>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*G*2),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*256*G>();
    int t=it.get_global_id(0)/(KS*2),p=it.get_local_id(0)%KS,r=(it.get_local_id(0)/KS)%2*4;
    unsigned pos=(t%G)*KS*256u+r*32u;
    e::simd<float,32> sum(0.f);
#pragma unroll 2
    for(int z=0;z<GP;z++){
      int g=p*GP+z;
      auto raw=e::block_load<int8_t,512>(b+size_t(t)*8*K+g*512);
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> wb=raw.select<128,1>(j*128);
        auto v=expand<V>(wb);
        auto a=e::block_load<bf,64>(x+(4*g+j)*128+r*16);
        sum=mx::dpas<8,4,float,float,bf,bf>(sum,v,a);
      }
    }
    e::slm_block_store<float,32>(pos+p*256u,sum);
    e::barrier();
    for(int row=p;row<4;row+=KS){
      e::simd<float,8> ans(0.f);
#pragma unroll
      for(int j=0;j<KS;j++)ans+=e::slm_block_load<float,8>(pos+j*256u+row*32u);
      if constexpr(V!=1)ans*=1.f/128.f;
      ans*=e::block_load<float,8>(scale+t*8);
      e::block_store<float,8>(out+(r+row)*N+t*8,ans);
    }
  });
}
}
} // xenithium::kernels
