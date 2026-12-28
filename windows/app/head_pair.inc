// Pair two adjacent vocabulary columns of width 8. For W=2, use two
// four-row products on the even DPAS iterations and one eight-row product
// on odd ones, preserving the head348 reduction schedule.
template<int Stripe,int WG,int W,bool Prep,int Chunk,int Hint,int U>class Vocab842p;
template<int Stripe,int WG,int W,bool Prep,int Chunk,int Hint,int U>
sycl::event vocab_pair842(sycl::queue& q,const bf16* x,const DenseWeights& w,float* y,bf16* prep) {
    static_assert(WG>=2 && !(WG%2));
    static_assert(W>=0&&W<=2&&Hint>=0&&Hint<=3);
    static_assert(Stripe==0||Stripe==1||Stripe==2||Stripe==8||Stripe==128);
    static_assert(Chunk==1||Chunk==2||Chunk==4);
    const int n=w.n,T=n/8;
    const float* s=w.scale;
    const auto* b=static_cast<const int8_t*>(w.w);
    if(n%16||w.k!=2048||!s||!b||!x||!y||!q.is_in_order()||(Prep&&(!prep||prep==x)))
        throw std::invalid_argument("S842 paired vocabulary projection");
    if constexpr(Prep)image(q,x,prep);
    return q.parallel_for<Vocab842p<Stripe,WG,W,Prep,Chunk,Hint,U>>(
       sycl::nd_range<1>(size_t((T+WG-1)/WG)*WG,WG),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
        const int i=it.get_global_id(0),side=i&1;
        if(i>=T)return; // Number of tiles is even. Both members reach every product.
        e::simd<float,64> sum(0.f);
        constexpr auto stream=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<64>};
        constexpr auto cold=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<64>};
        constexpr auto cached=e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<64>};
#pragma unroll U
        for(int g=0;g<128;g+=Chunk){
            e::simd<bf16,64*Chunk> acts;
            if constexpr(!Prep && W!=2){
#pragma unroll
                for(int r=0;r<4;r++){
                    const int row=W==1?(r/2*4+side*2+(r&1)):side*4+r;
                    acts.template select<16*Chunk,1>(r*Chunk*16)=
                        e::block_load<bf16,16*Chunk>(x+row*2048+g*16);
                }
            }
            e::simd<int8_t,128*Chunk> bundle;
            if constexpr(Hint==3 && Stripe>=Chunk && Stripe>0){
                auto p=b+((g/Stripe*T+i)*Stripe+g%Stripe)*128;
                // Xe HPG can receive at most 8 GRFs for a single LSC message.
                if constexpr(Chunk==4){
                    bundle.template select<256,1>(0)=e::block_load<int8_t,256>(p,cold);
                    bundle.template select<256,1>(256)=e::block_load<int8_t,256>(p+256,cold);
                }else bundle=e::block_load<int8_t,128*Chunk>(p,cold);
            }
#pragma unroll
            for(int j=0;j<Chunk;j++){
                const int k=g+j;
                e::simd<int8_t,128> bytes;
                if constexpr(Stripe==0){
                    // Existing 16-column weights. Both neighbors use the
                    // same cached read and select their own half.
                    const int8_t* p=b+((k/8)*(T/2)+i/2)*2048+(k%8)*256;
                    auto raw=e::block_load<int8_t,256>(p,cached);
#pragma unroll
                    for(int r=0;r<8;r++)bytes.select<16,1>(16*r)=raw.select<16,1>(r*32+side*16);
                }else if constexpr(Hint==3 && Stripe>=Chunk)
                    bytes=bundle.template select<128,1>(128*j);
                else{
                    const int8_t* p=b+((k/Stripe*T+i)*Stripe+k%Stripe)*128;
                    if constexpr(Hint==1)bytes=e::block_load<int8_t,128>(p,stream);
                    else if constexpr(Hint==2)bytes=e::block_load<int8_t,128>(p,cold);
                    else bytes=e::block_load<int8_t,128>(p);
                }
                e::simd<float,128> fp=bytes;
                e::simd<uint16_t,128> u=fp.bit_cast_view<uint16_t>().select<128,2>(1);
                e::simd<bf16,128> wt=u.bit_cast_view<bf16>();
                bool split=W==1||(W==2&&!(k&1));
                e::simd<bf16,64> act;
                if constexpr(Prep){
                    if(split){
#pragma unroll
                        for(int h=0;h<2;++h)
                           act.select<32,1>(h*32)=e::block_load<bf16,32>(prep+k*128+64*h+32*side);
                    }else act=e::block_load<bf16,64>(prep+k*128+side*64);
                }else{
#pragma unroll
                    for(int r=0;r<4;r++) {
                        if constexpr(W==2){
                            const int row=split?(r/2*4+side*2+(r&1)):side*4+r;
                            act.select<16,1>(r*16)=e::block_load<bf16,16>(x+row*2048+k*16);
                        }else act.select<16,1>(r*16)=acts.template select<16,1>((r*Chunk+j)*16);
                    }
                }
                if(split){
#pragma unroll
                    for(int h=0;h<2;h++){
                        e::simd<float,32> c=sum.select<32,1>(h*32);
                        e::simd<bf16,32> a=act.select<32,1>(h*32);
                        sum.select<32,1>(h*32)=mx::dpasw<8,4,float,bf16,bf16>(c,wt,a);
                    }
                }else sum=mx::dpasw<8,8,float,bf16,bf16>(sum,wt,act);
            }
        }
        auto scale=e::block_load<float,8>(s+i*8);
#pragma unroll
        for(int r=0;r<8;r++)
            e::block_store<float,8>(y+r*n+i*8,e::simd<float,8>(sum.select<8,1>(r*8)*scale));
    });
}
