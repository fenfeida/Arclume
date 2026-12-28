// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// One panel arranges consecutive 8-column DPAS operands at a fixed K.
// The reference is the unsplit DPAS chain of S355.  No reassociation.
class Pack416;
void pack416(sycl::queue &q, int n, const int8_t *src, int8_t *dst, int width) {
  if (n%16 || width<1 || width>256 || width&(width-1)) throw std::invalid_argument("pack416");
  const int T=n/16;
  q.parallel_for<Pack416>(sycl::range<1>(T*128),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    int s=id[0], k=s%128, t=s/128;
    auto v=e::block_load<int8_t,256>(src+((k/8)*T+t)*2048+k%8*256);
#pragma unroll
    for (int h=0;h<2;h++) {
      e::simd<int8_t,128> p;
#pragma unroll
      for(int r=0;r<8;r++)p.select<16,1>(r*16)=v.select<16,1>(r*32+h*16);
      int col=t*2+h;
      e::block_store<int8_t,128>(dst+((col/width*128+k)*width+col%width)*128,p);
    }
  });
}
template<int W,int NB,int WG,int P,int C,int GS> class Head416;
template<int W,int NB,int WG,int P,int C,int GS>
sycl::event head416(sycl::queue &q, const bf16 *x, const DenseWeights &w, float *y, bf16 *prep) {
  static_assert((NB==1||NB==2)&&W%NB==0&&64%GS==0);
  const int N=w.n,T=N/(8*NB);
  auto b=static_cast<const int8_t*>(w.w);
  const float *s=w.scale;
  if constexpr(P)image(q,x,prep);
  return q.parallel_for<Head416<W,NB,WG,P,C,GS>>(sycl::nd_range<1>((T+WG-1)/WG*WG,WG),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    int t=it.get_global_id(0); if(t>=T)return;
    int col=t*NB;
    const int8_t *bp=b+((col/W*128)*W+col%W)*128;
    constexpr auto cold=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
    constexpr auto stream=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<4>};
    e::simd<float,64> acc[NB];
#pragma unroll
    for(int i=0;i<NB;i++)acc[i]=0.f;
#pragma unroll 1
    for(int g0=0;g0<64;g0+=GS){
#pragma unroll
      for(int gg=0;gg<GS;gg++){
        const int g=g0+gg;
        e::simd<bf16,256> xa;
        if constexpr(!P) {
#pragma unroll
          for(int r=0;r<8;r++)xa.select<32,1>(r*32)=e::block_load<bf16,32>(x+r*2048+g*32);
        }
#pragma unroll
        for(int j=0;j<2;j++){
          const int k=g*2+j;
          e::simd<bf16,128> a;
          if constexpr(P)a=e::block_load<bf16,128>(prep+k*128);
          else{
#pragma unroll
            for(int r=0;r<8;r++)a.select<16,1>(r*16)=xa.select<16,1>(r*32+j*16);
          }
          const int8_t *p=bp+k*W*128;
          e::simd<int8_t,128*NB> v;
          if constexpr(C==0)v=e::block_load<int8_t,128*NB>(p);
          if constexpr(C==1)v=e::block_load<int8_t,128*NB>(p,stream);
          if constexpr(C==2)v=e::block_load<int8_t,128*NB>(p,cold);
#pragma unroll
          for(int i=0;i<NB;i++){
            e::simd<int8_t,128> bv=v.template select<128,1>(128*i);
            if(j==0)acc[i]=dot<0>(acc[i],a,bv);
            else acc[i]=dot<1>(acc[i],a,bv);
          }
        }
      }
    }
    auto scale=e::block_load<float,8*NB>(s+col*8);
#pragma unroll
    for(int r=0;r<8;r++){
      e::simd<float,8*NB> v;
#pragma unroll
      for(int i=0;i<NB;i++)v.template select<8,1>(i*8)=acc[i].template select<8,1>(r*8);
      e::block_store<float,8*NB>(y+r*N+col*8,e::simd<float,8*NB>(v*scale));
    }
  });
}
