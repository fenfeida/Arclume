// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int D,bool Paired,bool Early> class Mul679;
template<int D,bool Paired,bool Early>
sycl::event pack679(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,bf16 *a96){
  constexpr int K=8192, KS=16, M=4, B=2, J=256, N=272;
  constexpr int P=K/128/KS, Pair=Paired?2:1, R=M/Pair;
  static_assert(D==0 || D==1 || D==2 || D==4);
  const float *sc=w.scale;
  return q.parallel_for<Mul679<D,Paired,Early>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*Pair),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*M*32*Pair>();
    const int side=it.get_local_id(0)%Pair, part=it.get_local_id(0)/Pair;
    const int tile=it.get_group(0)/(8/M)*Pair+side, rb=it.get_group(0)%(8/M)*M;
    const unsigned area=side*KS*M*32u;
    e::simd<float,8> scale;
    if constexpr(Early) scale=e::block_load<float,8>(sc+tile*8);
    e::simd<float,M*8> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      const int offset=tile/B*B*(8*K)+(tile%B*KS+part)*J;
      e::simd<int8_t,512> raw;
#pragma unroll
      for(int i=0;i<512/J;i++)
        raw.template select<J,1>(i*J)=e::block_load<int8_t,J>(
          b+offset+((g%(2*P))*512+i*J)*B*KS);
      e::simd<bf16,R*64> a;
#pragma unroll
      for(int r=0;r<R;r++) a.template select<64,1>(r*64)=e::block_load<bf16,64>(x+(r+rb+side*R)*K+g*64);
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
        e::simd<bf16,R*16> av;
#pragma unroll
        for(int r=0;r<R;r++){
          av.template select<16,1>(r*16)=a.template select<16,1>(r*64+j*16);
        }
        // All int8 codes are representable as BF16, no rounding needed.
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        if constexpr(Paired) acc=mx::dpasw<8,M,float,bf16,bf16>(acc,bv,av);
        else acc=mx::dpas<8,M,float,float,bf16,bf16>(acc,bv,av);
      }
    }
    if constexpr(D==0) {
      e::slm_block_store<float,M*8>(area+part*(32u*M),acc);
    } else {
#pragma unroll
      for(int row=0;row<M;row+=D){
        const e::simd<float,D*8> tmp=acc.template select<D*8,1>(row*8);
        e::slm_block_store<float,D*8>(area+(row*KS+part*D)*32u,tmp);
      }
    }
    e::barrier();
    if(part<M) {
      const int rr=part;
      e::simd<float,8> sum(0.f);
      if constexpr(D==0) {
#pragma unroll
        for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(area+p*(32u*M)+rr*32u);
      } else {
        constexpr int A=8/D;
        const unsigned offset=area+(rr/D*D*KS)*32u;
#pragma unroll
        for(int p=0;p<KS;p+=A){
          const auto vals=e::slm_block_load<float,64>(offset+p*D*32u);
#pragma unroll
          for(int j=0;j<A;j++)sum+=vals.template select<8,1>((j*D+rr%D)*8);
        }
      }
      if constexpr(Early) sum*=scale;
      else sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
      if(tile<32){
        const e::simd<float,8> x0=e::simd<float,8>(e::simd<bf16,8>(sum))*0.25f;
        e::block_store<bf16,8>(a96+(tile>>1)*128+(rb+rr)*16+(tile&1)*8,e::simd<bf16,8>(x0*sigmoid_v<8>(x0)));
      }
    }
  });
}

