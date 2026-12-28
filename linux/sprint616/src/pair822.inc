// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int K> class Post822;
template<int K> class Consume822;
template<int K>
sycl::event pair822(sycl::queue&q,const float* x,bf16*o,U*tx,U*rx,U*epochs,U*error,uint64_t limit,bf16 *res,const float *inj,int ld,const bf16 *w,bf16 *xn,float eps){
 constexpr int D=K/2,T=S/K;
 // Every word carries its generation. Slots are used in order A0, B0, A1, B1.
 // Before sending A1 the peer must have already sent B0, after its A0 receive.
 q.parallel_for<Post822<K>>(sycl::range<1>(T),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL{
    const U i=U(id[0]),t=epochs[i],pos=i*K;
    const auto value=e::block_load<float,K>(x+pos);
    auto words=mail::pack_bf16<K>(e::simd<bf16,K>(value));
    words.merge(e::simd<U,D>(mail::kNanPairWord),words==kPairMailEmpty);
    put<D>(tx+(t&1u)*S+pos,words,(t&2u)<<30);
 });
 static_assert(K==64);
 using bf=bf16;
 return q.parallel_for<Consume822<K>>(sycl::nd_range<1>(256,32),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    constexpr int L=64,V=1;
    constexpr bool STORE_EARLY=false;
    e::slm_init<4096+128>();
    const int r=it.get_group(0),lid=it.get_local_id(0),c=lid/8,p=lid%8,g=4*r+c;
    const U i=U(it.get_global_id(0)),t=epochs[i],pos=i*K;
    const e::simd<float,K> mine=e::simd<bf16,K>(e::block_load<float,K>(x+pos));
    const auto other=take<D>(rx+(t&1u)*S+pos,(t&2u)<<30,error,limit);
    const e::simd<float,K> theirs=mail::unpack_bf16<K>(other);
    const e::simd<bf16,K> summed=mine+theirs;
    e::block_store<bf16,K>(o+pos,summed);
    e::slm_block_store<bf16,K>(lid*(K*2u),summed);
    epochs[i]=t+1;
    e::barrier();
    const int within=p*256;
    auto *a=res+g*2048+within;
    const auto *ww=w+c*2048+within;
    e::simd<float,4*L> resident,bv,weight;
    #pragma unroll
    for(int j=0;j<4;j++){
       resident.template select<L,1>(j*L)=e::block_load<bf,L>(a+j*64);
       bv.template select<L,1>(j*L)=e::slm_block_load<bf,L>((within+j*64)*2u);
       weight.template select<L,1>(j*L)=e::block_load<bf,L>(ww+j*64);
    }
    const float l=static_cast<float>(bf(inj[r*ld+256+c]));
    const e::simd<float,1> lv(l/4.f);
    const float m=2.f*static_cast<float>(e::inv(e::simd<float,1>(1.f)+e::exp(-lv))[0]);
    e::simd<float,L> acc(0.f);
    #pragma unroll
    for(int j=0;j<4;j++){
       e::simd<float,L> v=resident.template select<L,1>(j*L);
       const e::simd<float,L> block_values=bv.template select<L,1>(j*L);
       const e::simd<bf,L> combined=block_values*m+v;
       v=combined;
       if constexpr(STORE_EARLY)e::block_store<bf,L>(a+j*64,combined);
       resident.template select<L,1>(j*L)=v;
       acc+=v*v;
    }
    e::slm_block_store<float,1>(4096u+lid*4u,e::simd<float,1>(e::reduce<float>(acc,std::plus<>())));
    e::barrier();
    auto parts=e::slm_block_load<float,8>(4096u+c*32u);
    float ss=0.f;
    #pragma unroll
    for(int j=0;j<8;j++)ss+=parts[j];
    const e::simd<float,1> mean(ss/2048.f+eps);
    const float rr=e::div_ieee(e::simd<float,1>(1.f),::arc_dg2::sqrt_norm(mean))[0];
    #pragma unroll
    for(int j=0;j<4;j++){
       const e::simd<float,L> v=resident.template select<L,1>(j*L);
       if constexpr(!STORE_EARLY)e::block_store<bf,L>(a+j*64,e::simd<bf,L>(v));
       const e::simd<float,L> y=v*rr;
       const e::simd<float,L> wf=weight.template select<L,1>(j*L);
       e::block_store<bf,L>(xn+g*2048+within+j*64,e::simd<bf,L>(y*wf+y));
    }
 });
}