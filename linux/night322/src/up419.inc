// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// H=2048, 4 streams. Exactly the two 128-wide dot products from S96.
// Compare exchanging the partials by row with partitioning the halves per row.
template<int MODE,int B,int J,int ORDER,int HINT> class HCUp419;
template<int MODE,int B,int J,int ORDER,int HINT>
sycl::event up419(sycl::queue &q,const DenseWeights &up,const bf16 *xn,bf16 *out,
                  const int8_t *weights,const bf16 *a){
   static_assert(MODE>=0&&MODE<=4 && (J==128||J==256||J==512) && 256%B==0);
   auto *sc=up.scale;
   return q.parallel_for<HCUp419<MODE,B,J,ORDER,HINT>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
     e::slm_init<2048>();
     const int col=it.get_group(0),lid=it.get_local_id(0),stream=ORDER?(lid&3):(lid>>1),part=ORDER?(lid>>2):(lid&1);
     const int t=stream*256+col;
     constexpr bool HALF=MODE==4;
     constexpr int M=HALF?4:8, F=M*8;
     e::simd<float,F> acc(0.f);
     constexpr auto cold=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
#pragma unroll
     for(int sub=0;sub<(HALF?2:1);sub++){
       int h=HALF?sub:part;
       auto *aa=a+h*1024+(HALF?part*64:0);
       e::simd<float,F> half(0.f);
#pragma unroll
       for(int g=0;g<2;g++){
         e::simd<int8_t,512> raw;
#pragma unroll
         for(int j=0;j<512/J;j++){
           int off=0;
           if constexpr(B==1)off=t*2048+h*1024+g*512+j*J;
           else off=((col/B*1024/J+g*(512/J)+j)*B*8+(col%B)*8+stream*2+h)*J;
           if constexpr(HINT==0||J==512)raw.select<J,1>(j*J)=e::block_load<int8_t,J>(weights+off);
           else raw.select<J,1>(j*J)=e::block_load<int8_t,J>(weights+off,cold);
         }
#pragma unroll
         for(int j=0;j<4;j++){
           auto av=e::block_load<bf16,M*16>(aa+(g*4+j)*128);
           e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
           e::simd<float,128> fv=bi;
           e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
           e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
           if constexpr(HALF)half=mx::dpas<8,4,float,float,bf16,bf16>(half,bv,av);
           else if(j==0){
             e::simd<float,32> lo=half.template select<32,1>(0), hi=half.template select<32,1>(32);
             e::simd<bf16,64> al=av.template select<64,1>(0),ah=av.template select<64,1>(64);
             half.template select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
             half.template select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
           }else half=mx::dpas<8,8,float,float,bf16,bf16>(half,bv,av);
         }
       }
       if(!sub)acc=half;
       else acc+=half;
     }
     e::simd<float,8> mix(0.f);
     if constexpr(MODE==1||MODE==2){
       e::slm_block_store<float,64>((stream*2+part)*256u,acc);
       e::barrier();
       e::simd<float,32> scaled;
#pragma unroll
       for(int s=0;s<4;s++){
         auto lo=e::slm_block_load<float,8>(s*512u+lid*32u);
         auto hi=e::slm_block_load<float,8>(s*512u+256u+lid*32u);
         scaled.select<8,1>(8*s)=(lo+hi)*e::block_load<float,8>(sc+s*2048+col*8);
       }
       e::simd<float,32> gate=e::simd<bf16,32>(scaled);
       if constexpr(MODE==1)gate=sigmoid_v<32>(gate);
#pragma unroll
       for(int s=0;s<4;s++){
         e::simd<float,8> sg=gate.select<8,1>(s*8);
         if constexpr(MODE==2)sg=sigmoid_v<8>(sg);
         e::simd<float,8> v=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
         mix=sg*v+mix;
       }
     }else{
       if constexpr(MODE==3){
         auto off=stream*256u+(1-part)*128u;
         e::slm_block_store<float,32>(off,acc.template select<32,1>((1-part)*32).read());
         e::barrier();
         e::simd<float,32> other=e::slm_block_load<float,32>(stream*256u+part*128u);
         e::simd<float,32> v=acc.template select<32,1>(part*32);
         if(part)v=other+v;else v+=other;
         const auto scale=e::block_load<float,8>(sc+t*8);
#pragma unroll
         for(int r=0;r<4;r++)v.select<8,1>(r*8)=v.select<8,1>(r*8)*scale;
         e::simd<float,32> gate=e::simd<bf16,32>(v);
         e::slm_block_store<float,32>(1024+stream*256u+part*128u,sigmoid_v<32>(gate));
       }else if constexpr(HALF){
         const auto scale=e::block_load<float,8>(sc+t*8);
#pragma unroll
         for(int r=0;r<4;r++)acc.template select<8,1>(r*8)=acc.template select<8,1>(r*8)*scale;
         e::simd<float,32> gate=e::simd<bf16,32>(acc);
         e::slm_block_store<float,32>(1024+stream*256u+part*128u,sigmoid_v<32>(gate));
       }else{
         if(part)e::slm_block_store<float,64>(stream*256u,acc);
         e::barrier();
         if(!part) {
           acc+=e::slm_block_load<float,64>(stream*256u);
           const auto scale=e::block_load<float,8>(sc+t*8);
#pragma unroll
           for(int r=0;r<8;r++)acc.template select<8,1>(r*8)=acc.template select<8,1>(r*8)*scale;
           const e::simd<float,64> gate=e::simd<bf16,64>(acc);
           e::slm_block_store<float,64>(1024+stream*256u,sigmoid_v<64>(gate));
         }
       }
       e::barrier();
#pragma unroll
       for(int s=0;s<4;s++){
         auto sg=e::slm_block_load<float,8>(1024+s*256u+lid*32u);
         e::simd<float,8> v=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
         mix=sg*v+mix;
       }
     }
     e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
   });
}
