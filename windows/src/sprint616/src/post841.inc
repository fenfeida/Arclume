// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int K,int KS,int Mode> class Proj839;
template<int K,int KS,int Mode>
sycl::event emit839(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,U *tx,const U *epoch){
  constexpr int B=Mode==4?8:Mode==3?4:1;
  static_assert((KS==4 || KS==8 || KS==16)&&K==2048);
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<Proj839<K,KS,Mode>>(sycl::nd_range<1>(size_t(N/8)*KS,KS*B),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*256*B+(Mode==2?128:0)>();
    const int tid=it.get_local_id(0),tile=it.get_group(0)*B+tid/KS,part=tid%KS;
    const auto scale=e::block_load<float,8>(sc+tile*8);
    U stamp=0;
    if constexpr(Mode<=2)stamp=epoch[tile];
    e::simd<float,64> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      auto *wb=b+size_t(tile)*(8*K)+g*512;
      auto raw=e::block_load<int8_t,512>(wb);
      e::simd<bf16,512> a;
#pragma unroll
      for(int r=0;r<8;r++) a.select<64,1>(r*64)=e::block_load<bf16,64>(x+r*K+g*64);
      if(g+1<(part+1)*(2*P)){
#pragma unroll
        for(int t=0;t<2;t++)e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(wb+512+256*t),e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
      }
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
        e::simd<bf16,128> av;
#pragma unroll
        for(int r=0;r<8;r++){
          av.select<16,1>(r*16)=a.select<16,1>(r*64+j*16);
        }
        // All int8 codes are representable as BF16, no rounding needed.
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        // Break the repeated 8x8 src/dst read-suppression pattern at
        // entry to the dot group. The two 4x8 ops preserve the FMA order.
        if (j==0) {
          e::simd<float,32> lo=acc.select<32,1>(0), hi=acc.select<32,1>(32);
          e::simd<bf16,64> al=av.select<64,1>(0), ah=av.select<64,1>(64);
          acc.select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
          acc.select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
        } else {
          acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }
      }
    }
    if constexpr(Mode<=2){
      e::slm_block_store<float,64>(part*256u,acc);
      e::barrier();
      e::simd<bf16,64> packet;
      if constexpr(Mode==1){
        if(part)return;
        e::simd<float,64> sum(0.f);
#pragma unroll
        for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,64>(p*256u);
#pragma unroll
        for(int rr=0;rr<8;rr++){
          const e::simd<float,8> scaled=sum.select<8,1>(rr*8)*scale;
          e::block_store<float,8>(out+rr*N+tile*8,scaled);
          packet.select<8,1>(rr*8)=e::simd<bf16,8>(scaled);
        }
      }else{
#pragma unroll
        for(int rr=part;rr<8;rr+=KS){
          e::simd<float,8> sum(0.f);
#pragma unroll
          for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(p*256u+rr*32u);
          sum*=scale;
          e::block_store<float,8>(out+rr*N+tile*8,sum);
          e::slm_block_store<bf16,8>(KS*256u+rr*16u,e::simd<bf16,8>(sum));
        }
        e::barrier();
        if(part)return;
        packet=e::slm_block_load<bf16,64>(KS*256u);
      }
      auto words=mail::pack_bf16<64>(packet);
      words.merge(e::simd<U,32>(mail::kNanPairWord),words==kPairMailEmpty);
      put<32>(tx+(stamp&1u)*S+tile*64,words,(stamp&2u)<<30);
    }else{
      constexpr int L=B*8;
#pragma unroll
      for(int rr=0;rr<8;rr++){
        const auto at=(part*8+rr)*L*4u+(tid/KS)*32u;
        e::slm_block_store<float,8>(at,e::simd<float,8>(acc.select<8,1>(rr*8)));
      }
      e::barrier();
      if(tid>=8)return;
      const int at=tid*N+it.get_group(0)*L;
      stamp=epoch[at/64];
      const auto sf=e::block_load<float,L>(sc+it.get_group(0)*L);
      e::simd<float,L> sum(0.f);
#pragma unroll
      for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,L>((p*8+tid)*L*4u);
      sum*=sf;
      e::block_store<float,L>(out+at,sum);
      auto words=mail::pack_bf16<L>(e::simd<bf16,L>(sum));
      words.merge(e::simd<U,L/2>(mail::kNanPairWord),words==kPairMailEmpty);
      put<L/2>(tx+(stamp&1u)*S+at,words,(stamp&2u)<<30);
    }
  });
}
template<int Mode>class Rx839;
template<int Mode>
sycl::event rx839(sycl::queue&q,const float*x,bf16*o,U*rx,U*epochs,U*error,uint64_t limit){
 return q.parallel_for<Rx839<Mode>>(sycl::range<1>(S/64),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL{
    const U i=U(id[0]),stamp=epochs[i],pos=i*64;
    U*const src=rx+(stamp&1u)*S+pos;
    e::simd<float,64> mine;
    if constexpr(Mode<=2){
#pragma unroll
      for(int r=0;r<8;r++)mine.select<8,1>(r*8)=e::block_load<float,8>(x+r*2048+i*8);
    }else mine=e::block_load<float,64>(x+pos);
    e::simd<U,32> words;
    if constexpr(Mode==3){
      words.select<16,1>(0)=take<16>(src,(stamp&2u)<<30,error,limit);
      words.select<16,1>(16)=take<16>(src+32,(stamp&2u)<<30,error,limit);
    }else words=take<32>(src,(stamp&2u)<<30,error,limit);
    const e::simd<float,64> local=e::simd<bf16,64>(mine);
    const e::simd<float,64> theirs=mail::unpack_bf16<64>(words);
    e::simd<bf16,64> total=local+theirs;
    if constexpr(Mode<=2){
#pragma unroll
      for(int r=0;r<8;r++)e::block_store<bf16,8>(o+r*2048+i*8,total.select<8,1>(r*8));
    }else e::block_store<bf16,64>(o+pos,total);
    epochs[i]=stamp+1;
 });
}
