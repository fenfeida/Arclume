// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
namespace gates401 {
namespace e=sycl::ext::intel::esimd;
using bf=sycl::ext::oneapi::bfloat16;
constexpr int H=2048,N=4*H;
class RefGate;
template<int V,int W>class Group401;
template<int V,int C>class Block401;
static sycl::event original(sycl::queue&q,int m,const float*partial,const float*scale,const bf*xn,bf*dst){
  return q.parallel_for<RefGate>(sycl::range<1>(size_t(m)*H),[=](sycl::id<1> ii){
    int i=int(ii[0]),c=i%H,r=i/H;
    float sum=0;
#pragma unroll
    for(int b=0;b<4;b++) {
      int col=b*H+c,at=r*N+col;
      bf gate=bf(partial[at]*scale[col]);
      float a=1.f/(1.f+sycl::exp(-float(gate)));
      sum=sycl::fma(a,float(xn[at]),sum);
    }
    dst[i]=bf(sum*.25f);
  });
}
template<int V,int W>
static sycl::event group(sycl::queue&q,int m,const float*partial,const float*scale,const bf*xn,bf*dst){
  constexpr int L=H/V;
  static_assert(L%W==0);
  return q.parallel_for<Group401<V,W>>(sycl::nd_range<1>(size_t(m)*L,W),[=](sycl::nd_item<1> it){
    const int at=it.get_global_id(0),r=at/L,c=at%L;
    float sum[V]={};
#pragma unroll
    for(int b=0;b<4;b++){
#pragma unroll
      for(int j=0;j<V;j++){
        const int col=b*H+c+j*L, at=r*N+col;
        bf gate=bf(partial[at]*scale[col]);
        float a=1.f/(1.f+sycl::exp(-float(gate)));
        sum[j]=sycl::fma(a,float(xn[at]),sum[j]);
      }
    }
#pragma unroll
    for(int j=0;j<V;j++)dst[r*H+c+j*L]=bf(sum[j]*.25f);
  });
}
template<int V,int C>
static sycl::event block(sycl::queue&q,int m,const float*partial,const float*scale,const bf*xn,bf*dst){
  return q.parallel_for<Block401<V,C>>(sycl::range<2>(m,H/V),[=](sycl::id<2> it) SYCL_ESIMD_KERNEL {
    const int r=it[0],c=it[1]*V;
    constexpr auto hint=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<4>};
    constexpr auto wh=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::write_back>,e::alignment<4>};
    e::simd<float,V> sum(0.f);
#pragma unroll
    for(int b=0;b<4;b++){
      const int col=b*H+c,at=r*N+col;
      e::simd<float,V> p,x;
      if constexpr(C&1) p=e::block_load<float,V>(partial+at,hint);
      else p=e::block_load<float,V>(partial+at);
      if constexpr(C&2)x=e::block_load<bf,V>(xn+at,hint);
      else x=e::block_load<bf,V>(xn+at);
      const e::simd<float,V> gate=e::simd<bf,V>(p*e::block_load<float,V>(scale+col));
      const auto a=e::inv(e::simd<float,V>(1.f)+e::exp(-gate));
      sum=a*x+sum;
    }
    auto result=e::simd<bf,V>(sum*.25f);
    if constexpr(C&4)e::block_store<bf,V>(dst+r*H+c,result,wh);
    else e::block_store<bf,V>(dst+r*H+c,result);
  });
}
}
