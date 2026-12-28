// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int Map>class Up347;
template<int Map>sycl::event fast347(sycl::queue &q,const float *l,int ld,const DenseWeights &up,const bf16*xn,bf16*out,
                const int8_t *weights,bf16 *a){
   auto *sc=up.scale;
   return q.parallel_for<Up347<Map>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
     e::slm_init<2048>();
     const int col=it.get_group(0),lid=it.get_local_id(0),stream=(Map&1)?lid&3:lid>>1,part=(Map&1)?lid>>2:lid&1;
     constexpr int ratio=(Map&2)?2:1;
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
     constexpr int offset=(Map&2)?1024:256;
     e::slm_block_store<float,64>(stream*(512u/ratio)+part*offset,acc);
     e::barrier();
     e::simd<float,32> mixg;
#pragma unroll
     for(int s=0;s<4;s++){
       const auto lo=e::slm_block_load<float,8>(s*(512u/ratio)+lid*32u);
       const auto hi=e::slm_block_load<float,8>(s*(512u/ratio)+lid*32u+offset);
       const auto scale=e::block_load<float,8>(sc+s*2048+col*8);
       mixg.select<8,1>(s*8)=(lo+hi)*scale;
     }
     const e::simd<float,32> rounded=e::simd<bf16,32>(mixg);
     auto gates=sigmoid_v<32>(rounded);
     e::simd<float,8> mix(0.f);
#pragma unroll
     for(int s=0;s<4;s++){
       e::simd<float,8> v=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
       e::simd<float,8> sg=gates.select<8,1>(s*8);
       mix=sg*v+mix;
     }
     e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
   });
}
