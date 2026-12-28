// DG2, M=8 verification only. Both members of a pair operate on the
// same exact K partition and *different* aligned 8-column weight tiles.
// Keep the FP32 output, 32-word paired mailbox, exception area and epoch
// layout of emit839<2048,KS,2> so rx839<2> remains the only consumer.
template<int KS,int C,int W,int Strip,int Rows,int Policy>class ProjectPair842;
template<int KS,int C,int W,int Strip,int Rows,int Policy>
sycl::event pair_out842(sycl::queue& q,const bf16* x,const DenseWeights& w,float* out,
                         const int8_t* b,U* tx,const U* epoch){
    constexpr int K=2048,N=2048,Step=128*Strip,F=K/(16*Strip*KS);
    static_assert(KS==16||KS==4);
    static_assert(C==2||C==4||C==8);
    static_assert(Strip==2||Strip==4);
    static_assert(Rows==0||Rows==1||Rows==4||Rows==8);
    static_assert(W>=0&&W<=3&&Policy>=0&&Policy<8);
    static_assert(F*Strip*KS*16==K);
    const auto* scales=w.scale;
    if(!q.is_in_order()||!out||!b||!x||!tx||!epoch||!scales||w.n!=N||w.k!=K)
        throw std::invalid_argument("S842 paired projection input");
    return q.parallel_for<ProjectPair842<KS,C,W,Strip,Rows,Policy>>(
      sycl::nd_range<1>(size_t(N/8)*KS,KS*C),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr int One=256*KS+128;
        e::slm_init<One*C>();
        const int id=it.get_local_id(0),side=id&1;
        const int sub=(Policy&4)?id%C:((id/(2*KS))*2+side);
        const int part=(Policy&4)?id/C:(id/2)%KS;
        const int tile=it.get_group(0)*C+sub;
        const unsigned base=One*sub;
        const auto sc=e::block_load<float,8>(scales+tile*8);
        const U clock842=epoch[tile];
        e::simd<float,64> acc(0.f);
        constexpr int Uroll=(Policy&1)?1:2;
#pragma unroll Uroll
        for(int f=0;f<F;++f) {
            const int8_t* a0=b+tile*8*K+(part*F+f)*Step;
            auto codes=e::block_load<int8_t,Step>(a0);
            constexpr int M=W==0?8:4;
            e::simd<bf16,16*M*Strip> inputs;
#pragma unroll
            for(int j=0;j<M;j++){
                int y=W==0?j:W==2?(j/2*4+side*2+j%2):side*4+j;
                inputs.template select<Strip*16,1>(j*Strip*16)=e::block_load<bf16,Strip*16>(
                    x+y*K+(part*F+f)*16*Strip);
            }
            if(!(Policy&2)&&f+1<F){
#pragma unroll
                for(int m=0;m<Step/256;++m)
                    e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(a0+Step+256*m),
                        e::properties{e::cache_hint_L1<e::cache_hint::cached>,
                                      e::cache_hint_L2<e::cache_hint::cached>});
            }
#pragma unroll
            for(int j=0;j<Strip;++j){
                e::simd<int8_t,128> in=codes.template select<128,1>(128*j);
                e::simd<float,128> fval=in;
                e::simd<uint16_t,128> uval=fval.bit_cast_view<uint16_t>().select<128,2>(1);
                e::simd<bf16,128> wt=uval.bit_cast_view<bf16>();
                e::simd<bf16,16*M> act;
#pragma unroll
                for(int r=0;r<M;r++)act.template select<16,1>(16*r)=
                                      inputs.template select<16,1>((r*Strip+j)*16);
                if constexpr(W==2){
#pragma unroll
                    for(int s=0;s<2;s++){
                        e::simd<float,32> z=acc.select<32,1>(s*32);
                        e::simd<bf16,32> av=act.template select<32,1>(s*32);
                        acc.select<32,1>(s*32)=mx::dpasw<8,4,float,bf16,bf16>(z,wt,av);
                    }
                }else if constexpr(W==1){
                    acc=mx::dpasw<8,8,float,bf16,bf16>(acc,wt,act);
                }else{
                    if(j==0) {
#pragma unroll
                        for(int s=0;s<2;s++){
                            e::simd<float,32> z=acc.select<32,1>(s*32);
                            e::simd<bf16,64> av;
                            if constexpr(W==0)av=act.template select<64,1>(s*64);
                            else {
#pragma unroll
                                for(int r=0;r<4;r++)
                                   av.select<16,1>(r*16)=e::block_load<bf16,16>(
                                       x+(s*4+r)*K+(part*F+f)*16*Strip);
                            }
                            acc.select<32,1>(s*32)=mx::dpas<8,4,float,float,bf16,bf16>(z,wt,av);
                        }
                    }else if constexpr(W==0)acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,wt,act);
                    else acc=mx::dpasw<8,8,float,bf16,bf16>(acc,wt,act);
                }
            }
        }
        if constexpr(Rows==0)e::slm_block_store<float,64>(base+part*256u,acc);
        else {
#pragma unroll
            for(int r=0;r<8;r++){
                e::simd<float,8> row=acc.select<8,1>(r*8);
                e::slm_block_store<float,8>(base+(r*KS+part)*32u,row);
            }
        }
        e::barrier();
#pragma unroll
        for(int r=part;r<8;r+=KS){
            e::simd<float,8> sum(0.f);
            if constexpr(Rows==0){
#pragma unroll
                for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(base+p*256u+r*32u);
            }else{
                constexpr int D=Rows>KS?KS:Rows;
#pragma unroll
                for(int p=0;p<KS;p+=D){
                    auto partial=e::slm_block_load<float,8*D>(base+(r*KS+p)*32u);
#pragma unroll
                    for(int j=0;j<D;j++)sum+=partial.template select<8,1>(8*j);
                }
            }
            sum*=sc;
            e::block_store<float,8>(out+r*N+tile*8,sum);
            e::slm_block_store<bf16,8>(base+KS*256u+r*16u,e::simd<bf16,8>(sum));
        }
        e::barrier();
        if(part)return;
        auto packet=e::slm_block_load<bf16,64>(base+KS*256u);
        auto words=mail::pack_bf16<64>(packet);
        words.merge(e::simd<U,32>(mail::kNanPairWord),words==kPairMailEmpty);
        put<32>(tx+(clock842&1u)*S+tile*64,words,(clock842&2u)<<30);
      });
}
