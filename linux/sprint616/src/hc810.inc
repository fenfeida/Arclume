// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<bool Balance,int Stage,bool Early>class Up810;
template<bool Balance,int Stage,bool Early>
sycl::event up810(sycl::queue &q,const float *l,int ld,const DenseWeights &up,const bf16*xn,bf16*out,
                const int8_t *weights,bf16 *a){
   auto *sc=up.scale;
   return q.parallel_for<Up810<Balance,Stage,Early>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
     e::slm_init<1024>();
     const int col=it.get_group(0),lid=it.get_local_id(0),stream=lid>>1,part=lid&1;
     const int t=stream*256+col;
     auto *b=weights+t*2048+part*1024;
     auto *aa=a+part*1024;
     e::simd<float,8> scv;
     if constexpr(Early)scv=e::block_load<float,8>(sc+t*8);
     e::simd<bf16,32> xv;
     auto grab = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
       for(int s=0;s<4;s++)xv.template select<8,1>(s*8)=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
     };
     if constexpr(Stage==1)grab();
     e::simd<float,64> acc(0.f);
#pragma unroll 2
     for(int g=0;g<2;g++){
        auto raw=e::block_load<int8_t,512>(b+512*g);
#pragma unroll
        for(int j=0;j<4;j++){
          const auto i=g*4+j;
          auto av=e::block_load<bf16,128>(aa+i*128);
          e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
          e::simd<float,128> fv=bi;
          e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
          e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
          if(j==0){
            e::simd<float,32> lo=acc.select<32,1>(0), hi=acc.select<32,1>(32);
            e::simd<bf16,64> al=av.select<64,1>(0),ah=av.select<64,1>(64);
            acc.select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
            acc.select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
          }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }
     }
     if constexpr(Stage==2)grab();
     if constexpr(!Early)scv=e::block_load<float,8>(sc+t*8);
     if constexpr(Balance){
       // Each of the two lane groups publishes its other 4 rows, reads the peer's
       // four rows, then overwrites only the slot it has just read.
       const unsigned my=stream*256u+part*128u,other=stream*256u+(part^1)*128u;
       const e::simd<float,32> first=acc.select<32,1>(0),last=acc.select<32,1>(32);
       e::slm_block_store<float,32>(other,part?first:last);
       e::barrier();
       const auto peer=e::slm_block_load<float,32>(my);
       e::simd<float,32> sums=part?(peer+last):(first+peer);
#pragma unroll
       for(int r=0;r<4;r++)sums.select<8,1>(r*8)=sums.select<8,1>(r*8)*scv;
       const e::simd<float,32> gate=e::simd<bf16,32>(sums);
       e::slm_block_store<float,32>(my,sigmoid_v<32>(gate));
     }else{
       if(part)e::slm_block_store<float,64>(stream*256u,acc);
       e::barrier();
       if(!part){
         acc+=e::slm_block_load<float,64>(stream*256u);
#pragma unroll
         for(int r=0;r<8;r++)acc.select<8,1>(r*8)=acc.select<8,1>(r*8)*scv;
         const e::simd<float,64> gate=e::simd<bf16,64>(acc);
         e::slm_block_store<float,64>(stream*256u,sigmoid_v<64>(gate));
       }
     }
     if constexpr(Stage==3)grab();
     e::barrier();
     if constexpr(Stage==0)grab();
     e::simd<float,8> mix(0.f);
#pragma unroll
     for(int s=0;s<4;s++){
        const auto sg=e::slm_block_load<float,8>(s*256u+lid*32u);
        const e::simd<bf16,8> vb=xv.template select<8,1>(s*8);
        const e::simd<float,8> v=vb;
        mix=sg*v+mix;
     }
     e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
   });
}