// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Paired adjacent sets of 16 vocabulary logits. Both Xe engines keep the
// exact 128-term accumulation order. No cross-device or subgroup waits.
template<bool Mixed,bool Stage,bool Both,int WG,int U> class Vox702;
template<bool Mixed,bool Stage,bool Both,int WG,int U>
sycl::event vox702(sycl::queue&q,const bf16*x,const DenseWeights&w,float*y,bf16*prep){
 const int n=w.n,T=n/16;
 if(w.k!=2048||n%32)throw std::invalid_argument("paired columns");
 auto *b=static_cast<const int8_t*>(w.w);
 auto *s=w.scale;
 if constexpr(Stage)image(q,x,prep);
 return q.parallel_for<Vox702<Mixed,Stage,Both,WG,U>>(sycl::nd_range<1>((T+WG-1)/WG*WG,WG),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
   const int t=it.get_global_id(0);
   if(t>=T)return;
   const int odd=t%2;
   e::simd<float,64> lo(0.f),hi(0.f);
   constexpr auto cold=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
#pragma unroll U
   for(int g=0;g<64;g++) {
     const int8_t*wp=b+((g/4)*T+t)*2048+(g%4)*512;
     e::simd<int8_t,256> w0,w1;
     if constexpr(Both){
       w0=e::block_load<int8_t,256>(wp,cold);
       w1=e::block_load<int8_t,256>(wp+256,cold);
     }
     e::simd<bf16,128> xa;
     if constexpr(!Stage && !Mixed) {
#pragma unroll
       for(int r=0;r<4;r++)xa.select<32,1>(r*32)=e::block_load<bf16,32>(x+(r+odd*4)*2048+g*32);
     }
#pragma unroll
     for(int j=0;j<2;j++){
       e::simd<int8_t,256> v;
       if constexpr(Both)v=j==0?w0:w1;
       else v=e::block_load<int8_t,256>(wp+j*256,cold);
       e::simd<bf16,64> av;
       if constexpr(Stage){
        const bf16 *src=prep+g*256+j*128;
        if(Mixed&&j==0){
          av.select<32,1>(0)=e::block_load<bf16,32>(src+odd*32);
          av.select<32,1>(32)=e::block_load<bf16,32>(src+64+odd*32);
        }else av=e::block_load<bf16,64>(src+odd*64);
       }else{
#pragma unroll
        for(int r=0;r<4;r++){
          if constexpr(Mixed){
            int row=j==0?r/2*4+2*odd+r%2:r+odd*4;
            av.select<16,1>(r*16)=e::block_load<bf16,16>(x+row*2048+g*32+j*16);
          }else av.select<16,1>(r*16)=xa.select<16,1>(r*32+j*16);
        }
       }
#pragma unroll
       for(int h=0;h<2;h++){
         e::simd<int8_t,128> raw;
#pragma unroll
         for(int i=0;i<8;i++)raw.select<16,1>(i*16)=v.select<16,1>(i*32+h*16);
         e::simd<float,128> floats=raw;
         e::simd<uint16_t,128> half=floats.bit_cast_view<uint16_t>().select<128,2>(1);
         e::simd<bf16,128> bv=half.bit_cast_view<bf16>();
         e::simd<float,64> sum=h?hi:lo;
         if(Mixed&&j==0){
#pragma unroll
           for(int p=0;p<2;p++){
             e::simd<float,32> cur=sum.select<32,1>(p*32);
             e::simd<bf16,32> a=av.select<32,1>(p*32);
             sum.select<32,1>(p*32)=mx::dpasw<8,4,float,bf16,bf16>(cur,bv,a);
           }
         }else sum=mx::dpasw<8,8,float,bf16,bf16>(sum,bv,av);
         if(h)hi=sum;else lo=sum;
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
