// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int G,int U,bool Mix> class Mul831;
template<int G,int U,bool Mix>
sycl::event pack831(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,bf16 *a96){
  constexpr int K=8192, KS=16, M=8, B=2, J=256, N=272, D=1;
  constexpr bool Paired=false, Early=true;
  constexpr int P=K/128/KS, Pair=Paired?2:1, R=M/Pair;
  static_assert(D==0 || D==1 || D==2 || D==4);
  const float *sc=w.scale;
  return q.parallel_for<Mul831<G,U,Mix>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*Pair),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*M*32*Pair>();
    const int side=it.get_local_id(0)%Pair, part=it.get_local_id(0)/Pair;
    const int tile=it.get_group(0)/(8/M)*Pair+side, rb=it.get_group(0)%(8/M)*M;
    const unsigned area=side*KS*M*32u;
    e::simd<float,8> scale;
    if constexpr(Early) scale=e::block_load<float,8>(sc+tile*8);
    e::simd<float,M*8> acc(0.f);
    constexpr int L=G*16;
    static_assert(G==2||G==4);
    const int offset=tile/B*B*(8*K)+(tile%B*KS+part)*J;
#pragma unroll U
    for(int chunk=0;chunk<512/L;chunk++){
      e::simd<int8_t,128*G> raw;
#pragma unroll
      for(int i=0;i<G/2;i++)
        raw.template select<256,1>(i*256)=e::block_load<int8_t,256>(b+offset+(chunk*G/2+i)*256*B*KS);
      e::simd<bf16,M*L> a;
#pragma unroll
      for(int r=0;r<M;r++)a.template select<L,1>(r*L)=e::block_load<bf16,L>(x+r*K+part*512+chunk*L);
#pragma unroll
      for(int j=0;j<G;j++){
        const e::simd<int8_t,128> bi=raw.template select<128,1>(j*128);
        const e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        const e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        e::simd<bf16,128> av;
#pragma unroll
        for(int r=0;r<M;r++)av.select<16,1>(r*16)=a.template select<16,1>(r*L+j*16);
        if(!Mix||j==0){
#pragma unroll
          for(int d=0;d<2;d++){
            const e::simd<float,32> v=acc.select<32,1>(32*d);
            const e::simd<bf16,64> ab=av.select<64,1>(64*d);
            acc.select<32,1>(32*d)=mx::dpas<8,4,float,float,bf16,bf16>(v,bv,ab);
          }
        }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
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
          auto vals=e::slm_block_load<float,64>(offset+p*D*32u);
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

