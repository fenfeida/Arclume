// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "xenithium/kernels/linear_attention/gdn_rows.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <stdexcept>
namespace xenithium::kernels::ab335 {
using bf=sycl::ext::oneapi::bfloat16;
namespace e=sycl::ext::intel::esimd;
template<int R,int J,int T,int F> class Dots;
template<int F,int N> inline float reduce(e::simd<float,N> x) SYCL_ESIMD_FUNCTION{
  if constexpr(N==1)return x[0];
  else{
    e::simd<float,N/2> a,b;
    if constexpr(F==0||N==2){a=x.template select<N/2,1>(0);b=x.template select<N/2,1>(N/2);}
    else {a=x.template select<N/2,2>(0);b=x.template select<N/2,2>(1);}
    return reduce<F,N/2>(a+b);
  }
}
template<int R,int J,int T,int F=0>
sycl::event run(sycl::queue&q,int m,const bf*x,const bf*wa,const bf*wb,float*y){
  constexpr int K=2048,N=64;
  static_assert((K%T)==0&&T%16==0&&32%J==0);
  const int n=((m+R-1)/R)*(N/J);
  return q.parallel_for<Dots<R,J,T,F>>(sycl::nd_range<1>((n+15)&~15,16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    const int g=int(it.get_global_id(0));
    if(g>=n)return;
    const int r0=(g/(N/J))*R,j0=(g%(N/J))*J;
    const bf *w=(j0<32?wa:wb)+(j0%32)*K;
    e::simd<float,16> z[R][J];
#pragma unroll
    for(int r=0;r<R;r++)
#pragma unroll
      for(int j=0;j<J;j++)z[r][j]=0.f;
#pragma unroll 1
    for(int k=0;k<K;k+=T){
      e::simd<bf,T> a[R],b[J];
#pragma unroll
      for(int r=0;r<R;r++)a[r]=e::block_load<bf,T>(x+(r0+r<m?r0+r:m-1)*K+k);
#pragma unroll
      for(int j=0;j<J;j++)b[j]=e::block_load<bf,T>(w+j*K+k);
#pragma unroll
      for(int i=0;i<T;i+=16){
        e::simd<float,16> av[R],wv[J];
#pragma unroll
        for(int r=0;r<R;r++)av[r]=e::simd<bf,16>(a[r].template select<16,1>(i));
#pragma unroll
        for(int j=0;j<J;j++)wv[j]=e::simd<bf,16>(b[j].template select<16,1>(i));
#pragma unroll
        for(int r=0;r<R;r++)
#pragma unroll
          for(int j=0;j<J;j++)z[r][j]=av[r]*wv[j]+z[r][j];
      }
    }
#pragma unroll
    for(int r=0;r<R;r++)if(r0+r<m){
      e::simd<float,J> data;
#pragma unroll
      for(int j=0;j<J;j++)data[j]=reduce<F,16>(z[r][j]);
      const e::simd<bf,J> tmp=data;
      e::block_store<float,J>(y+(r0+r)*N+j0,e::simd<float,J>(tmp));
    }
  });
}
}
