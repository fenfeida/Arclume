// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int L,bool P,int WG,bool Wide,int Groups,int Hint> class Proj348;
template<int L,bool P,int WG,bool Wide,int Groups,int Hint>
sycl::event head348(sycl::queue&q,const bf16*x,const DenseWeights&w,float*y,bf16*prep){
 const int n=w.n,T=w.n/16;
 auto b=static_cast<const int8_t*>(w.w);
 const float*s=w.scale;
 if constexpr(P)image(q,x,prep);
 return q.parallel_for<Proj348<L,P,WG,Wide,Groups,Hint>>(sycl::nd_range<1>((T+WG-1)/WG*WG,WG),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
   int t=it.get_global_id(0);if(t>=T)return;
   e::simd<float,64> lo(0.f),hi(0.f);
   constexpr auto stream=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<4>};
   constexpr auto cold=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
   for(int g0=0;g0<64;g0+=Groups){
#pragma unroll
    for(int kg=0;kg<Groups;kg++){
      int g=g0+kg;
      const int8_t* wp=b+((g/4)*T+t)*2048+(g%4)*512;
      if constexpr(L>0){
        if(g+L<64){
          auto np=b+(((g+L)/4)*T+t)*2048+((g+L)%4)*512;
          #pragma unroll
          for(int j=0;j<2;j++)
            e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(np+256*j),
             e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
        }
      }
      e::simd<int8_t,512> whole;
      if constexpr(Wide){
        if constexpr(Hint==0)whole=e::block_load<int8_t,512>(wp);
        else {
#pragma unroll
          for(int j=0;j<2;j++){
            if constexpr(Hint==1)whole.select<256,1>(j*256)=e::block_load<int8_t,256>(wp+256*j,stream);
            else whole.select<256,1>(j*256)=e::block_load<int8_t,256>(wp+256*j,cold);
          }
        }
      }
      e::simd<bf16,256> xa;
      if constexpr(!P){
        #pragma unroll
        for(int r=0;r<8;r++) xa.select<32,1>(r*32)=e::block_load<bf16,32>(x+r*2048+g*32);
      }
      #pragma unroll
      for(int j=0;j<2;j++){
        e::simd<int8_t,256> v;
        if constexpr(Wide)v=whole.select<256,1>(j*256);
        else if constexpr(Hint==1)v=e::block_load<int8_t,256>(wp+j*256,stream);
        else if constexpr(Hint==2)v=e::block_load<int8_t,256>(wp+j*256,cold);
        else v=e::block_load<int8_t,256>(wp+j*256);
        e::simd<int8_t,128> l,h;
        e::simd<bf16,128> a;
        if constexpr(P)a=e::block_load<bf16,128>(prep+g*256+j*128);
        #pragma unroll
        for(int i=0;i<8;i++){
          if constexpr(!P)a.select<16,1>(i*16)=xa.select<16,1>(i*32+j*16);
          l.select<16,1>(16*i)=v.select<16,1>(32*i);
          h.select<16,1>(16*i)=v.select<16,1>(32*i+16);
        }
        if(j==0){lo=dot<0>(lo,a,l);hi=dot<0>(hi,a,h);}
        else {lo=dot<1>(lo,a,l);hi=dot<1>(hi,a,h);}
      }
   }
   }
   auto scale=e::block_load<float,16>(s+t*16);
   #pragma unroll
   for(int r=0;r<8;r++){
      e::simd<float,16> v;
      v.select<8,1>(0)=lo.select<8,1>(8*r);
      v.select<8,1>(8)=hi.select<8,1>(8*r);
      e::block_store<float,16>(y+r*n+t*16,e::simd<float,16>(v*scale));
   }
 });
}
