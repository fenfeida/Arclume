// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Small BF16 projections. Preserve the original 128 groups of sixteen.
namespace narrow387 {
namespace e=sycl::ext::intel::esimd;
namespace xmx=e::xmx;
using bf=sycl::ext::oneapi::bfloat16;
template<int M,int W,int U,bool Order> class BF387;
template<int M,int W,int U,bool Order>
sycl::event run(sycl::queue&q,int m,int n,const bf*a,int lda,const bf*w,float*y,int ld){
  constexpr int K=2048;
  const int nr=(m+M-1)/M,nt=n/W;
  const int all=nr*nt;
  return q.parallel_for<BF387<M,W,U,Order>>(sycl::nd_range<1>((all+7)/8*8,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    int id=it.get_global_id(0);
    if(id>=all)return;
    const int t=Order?id/nr:id%nt,r0=(Order?id%nr:id/nt)*M;
    const int tile=t/(16/W),half=t%(16/W);
    e::simd<float,M*8> left(0.f),right(0.f);
    for(int g=0;g<K/(16*U);g++){
      e::simd<bf,M*16*U> x;
#pragma unroll
      for(int r=0;r<M;r++){
        const int ri=r0+r<m?r0+r:m-1;
        x.template select<16*U,1>(r*(16*U))=e::block_load<bf,16*U>(a+ri*lda+g*(16*U));
      }
#pragma unroll
      for(int j=0;j<U;j++){
        const int s=g*U+j;
        auto raw=e::block_load<bf,256>(w+((s/8)*(n/16)+tile)*2048+(s%8)*256);
        e::simd<bf,128> b0,b1;
        e::simd<bf,M*16> aa;
#pragma unroll
        for(int r=0;r<M;r++)aa.template select<16,1>(r*16)=x.template select<16,1>(r*(16*U)+j*16);
#pragma unroll
        for(int u=0;u<8;u++){
          if constexpr(W==8){
            b0.select<16,1>(u*16)=raw.select<16,1>(u*32+half*16);
          }else{
            b0.select<16,1>(u*16)=raw.select<16,1>(u*32);
            b1.select<16,1>(u*16)=raw.select<16,1>(u*32+16);
          }
        }
        left=xmx::dpas<8,M,float,float,bf,bf>(left,b0,aa);
        if constexpr(W==16) right=xmx::dpas<8,M,float,float,bf,bf>(right,b1,aa);
      }
    }
#pragma unroll
    for(int r=0;r<M;r++)if(r0+r<m){
      auto out=y+(r0+r)*ld+t*W;
      e::block_store<float,8>(out,left.template select<8,1>(r*8));
      if constexpr(W==16)e::block_store<float,8>(out+8,right.template select<8,1>(r*8));
    }
  });
}
}
