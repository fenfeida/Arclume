// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int K,int KS,int G,int L,int M,int B,int J,int Mode> class Draft846;
template<int K,int KS,int G,int L,int M,int B,int J,int Mode>
sycl::event draft846(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,U*tx,const U *epochs){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<Draft846<K,KS,G,L,M,B,J,Mode>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*G*(8/M)),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<(KS*256+(Mode==2?128:0))*G>();
    const int tile=it.get_global_id(0)/(KS*(8/M)),part=it.get_local_id(0)%KS;
    const int rb=(it.get_local_id(0)/KS)%(8/M)*M;
    static_assert((K==1024||K==3072||K==5120)&&KS==4);
    const U stamp=epochs[tile];
    const auto scale=e::block_load<float,8>(sc+tile*8);
    const unsigned off=(tile%G)*KS*256u+rb*32u;
    e::simd<float,M*8> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      e::simd<int8_t,512> raw;
      if constexpr(K==1024) {
        raw=e::block_load<int8_t,512>(b+tile*(8*K)+g*512);
      }else{
        const int within=g%(2*P);
        const int offs=tile/B*B*(8*K)+(tile%B*KS+part)*J;
#pragma unroll
        for(int u=0;u<512/J;u++)
          raw.template select<J,1>(u*J)=e::block_load<int8_t,J>(b+offs+(within*512+u*J)*B*KS);
      }
      e::simd<bf16,M*64> a;
#pragma unroll
      for(int r=0;r<M;r++) a.template select<64,1>(r*64)=e::block_load<bf16,64>(x+(rb+r)*K+g*64);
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
        // Break the repeated 8x8 src/dst read-suppression pattern at
        // entry to the dot group. The two 4x8 ops preserve the FMA order.
        if constexpr(M==8){if (j==0) {
          e::simd<float,32> lo=acc.template select<32,1>(0), hi=acc.template select<32,1>(32);
          e::simd<bf16,64> al=av.template select<64,1>(0), ah=av.template select<64,1>(64);
          acc.template select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
          acc.template select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
        } else {
          acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }}else{acc=mx::dpas<8,M,float,float,bf16,bf16>(acc,bv,av);}
      }
    }
    e::slm_block_store<float,M*8>(off+part*256u,acc);
    e::barrier();
    e::simd<bf16,64> packet;
    if constexpr(Mode==1){
      if(rb||part)return;
      e::simd<float,64> sum(0.f);
#pragma unroll
      for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,64>(off+p*256u);
#pragma unroll
      for(int rr=0;rr<8;rr++){
        const e::simd<float,8> val=sum.select<8,1>(rr*8)*scale;
        e::block_store<float,8>(out+rr*N+tile*8,val);
        packet.select<8,1>(rr*8)=e::simd<bf16,8>(val);
      }
    }else{
      constexpr unsigned post0=KS*256*G;
      const unsigned at=post0+(tile%G)*128u;
#pragma unroll
      for(int rr=part;rr<M;rr+=KS){
        e::simd<float,8> sum(0.f);
#pragma unroll
        for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(off+p*256u+rr*32u);
        sum*=scale;
        e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
        e::slm_block_store<bf16,8>(at+(rb+rr)*16u,e::simd<bf16,8>(sum));
      }
      e::barrier();
      if(rb||part)return;
      packet=e::slm_block_load<bf16,64>(at);
    }
    auto words=mail::pack_bf16<64>(packet);
    words.merge(e::simd<U,32>(mail::kNanPairWord),words==kPairMailEmpty);
    put<32>(tx+(stamp&1u)*S+tile*64,words,(stamp&2u)<<30);
  });
}
