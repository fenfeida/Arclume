// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int K,int KS,int M,int B,int J> class Mul365;
template<int K,int KS,int M,int B,int J>
sycl::event pack365(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,bf16 *a96){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<Mul365<K,KS,M,B,J>>(sycl::nd_range<1>(size_t(N/M)*KS,KS),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*M*32>();
    const int tile=it.get_group(0)/(8/M),rb=(it.get_group(0)%(8/M))*M,part=it.get_local_id(0);
    e::simd<float,M*8> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      const int offset=tile/B*B*(8*K)+(tile%B*KS+part)*J;
      e::simd<int8_t,512> raw;
#pragma unroll
      for(int i=0;i<512/J;i++)
        raw.template select<J,1>(i*J)=e::block_load<int8_t,J>(
          b+offset+((g%(2*P))*512+i*J)*B*KS);
      e::simd<bf16,M*64> a;
#pragma unroll
      for(int r=0;r<M;r++) a.template select<64,1>(r*64)=e::block_load<bf16,64>(x+(r+rb)*K+g*64);
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
        e::simd<bf16,M*16> av;
#pragma unroll
        for(int r=0;r<M;r++){
          av.template select<16,1>(r*16)=a.template select<16,1>(r*64+j*16);
        }
        // All int8 codes are representable as BF16, no rounding needed.
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        if constexpr(M==8) {
          if(j==0){
            const e::simd<float,32> lo=acc.template select<32,1>(0), hi=acc.template select<32,1>(32);
            const e::simd<bf16,64> al=av.template select<64,1>(0), ah=av.template select<64,1>(64);
            acc.template select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
            acc.template select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
          }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        } else {
          acc=mx::dpas<8,M,float,float,bf16,bf16>(acc,bv,av);
        }
      }
    }
    e::slm_block_store<float,M*8>(part*(32u*M),acc);
    e::barrier();
    for(int rr=part;rr<M;rr+=KS){
      e::simd<float,8> sum(0.f);
#pragma unroll
      for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(p*(32u*M)+rr*32u);
      sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
      if(tile<32){
        const e::simd<float,8> x0=e::simd<float,8>(e::simd<bf16,8>(sum))*0.25f;
        e::block_store<bf16,8>(a96+(tile>>1)*128+(rb+rr)*16+(tile&1)*8,e::simd<bf16,8>(x0*sigmoid_v<8>(x0)));
      }
    }
  });
}

