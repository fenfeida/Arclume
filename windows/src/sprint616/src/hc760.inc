// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int T>class Up760;
template<int T>
sycl::event up760(sycl::queue &q,const float *l,int ld,const DenseWeights &up,const bf16*xn,bf16*out,
                const int8_t *weights,bf16 *a){
   auto *sc=up.scale;
   return q.parallel_for<Up760<T>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
     e::slm_init<2048>();
     const int col=it.get_group(0),lid=it.get_local_id(0),stream=lid>>1,part=lid&1;
     const int t=stream*256+col;
     auto *b=weights+t*2048+part*1024;
     auto *aa=a+part*1024;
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
     e::simd<float,32> scales;
     e::simd<bf16,32> row;
     if constexpr(T==2 || T==5){
#pragma unroll
       for(int ss=0;ss<4;ss++){
         scales.template select<8,1>(ss*8)=e::block_load<float,8>(sc+(ss*256+col)*8);
         row.template select<8,1>(ss*8)=e::block_load<bf16,8>(xn+(lid*4+ss)*2048+col*8);
       }
     }
     if constexpr(T<4){
       e::slm_block_store<float,64>(lid*256u,acc);
     }else{
#pragma unroll
       for(int r=0;r<8;r++)
         e::slm_block_store<float,8>((r*8+part*4+stream)*32u,acc.template select<8,1>(r*8));
     }
     e::barrier();
     e::simd<float,32> lo,hi;
     if constexpr(T<4){
#pragma unroll
       for(int ss=0;ss<4;ss++){
         lo.template select<8,1>(ss*8)=e::slm_block_load<float,8>(ss*512u+lid*32u);
         hi.template select<8,1>(ss*8)=e::slm_block_load<float,8>(ss*512u+256u+lid*32u);
       }
     }else{
       lo=e::slm_block_load<float,32>(lid*256u);
       hi=e::slm_block_load<float,32>(lid*256u+128u);
     }
     if constexpr(T!=2 && T!=5){
#pragma unroll
       for(int ss=0;ss<4;ss++){
         scales.template select<8,1>(ss*8)=e::block_load<float,8>(sc+(ss*256+col)*8);
         row.template select<8,1>(ss*8)=e::block_load<bf16,8>(xn+(lid*4+ss)*2048+col*8);
       }
     }
     const e::simd<float,32> gates=e::simd<bf16,32>((lo+hi)*scales);
     e::simd<float,32> sg=sigmoid_v<32>(gates);
     e::simd<float,8> mix(0.f);
#pragma unroll
     for(int ss=0;ss<4;ss++){
       e::simd<float,8> v=row.template select<8,1>(ss*8);
       mix=sg.template select<8,1>(ss*8)*v+mix;
     }
     e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
   });
}