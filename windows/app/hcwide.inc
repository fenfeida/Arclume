// Two neighboring streams share an A tile. The eight-lane subgroup keeps
// its original output tile. Each half-K still reduces in the same order.
template<int Path,bool Even,bool Pre> class WinHcWide;
template<int Path,bool Even,bool Pre>
sycl::event wide(sycl::queue& q,const float*,int,const DenseWeights& up,const bf16* xn,bf16* out,
                 const int8_t* weights,bf16* a) {
    const float* sc=up.scale;
    return q.parallel_for<WinHcWide<Path,Even,Pre>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
        e::slm_init<1024>();
        const int col=it.get_group(0), lid=it.get_local_id(0), stream=lid&3, part=lid>>2;
        const int t=stream*256+col, side=lid&1;
        auto* b=weights+t*2048+part*1024;
        auto* aa=a+part*1024;
        e::simd<float,8> scv;
        e::simd<bf16,32> xv;
        if constexpr(Pre) {
            scv=e::block_load<float,8>(sc+t*8);
#pragma unroll
            for(int s=0;s<4;s++)xv.template select<8,1>(s*8)=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
        }
        e::simd<float,64> acc(0.f);
#pragma unroll 2
        for(int g=0;g<2;g++){
            auto raw=e::block_load<int8_t,512>(b+512*g);
#pragma unroll
            for(int j=0;j<4;j++){
                auto* x=aa+(4*g+j)*128;
                const e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
                e::simd<float,128> fv=bi;
                e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
                const e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
                if constexpr(Path==0) {
                    auto av=e::block_load<bf16,128>(x);
                    if(j==0){
#pragma unroll
                        for(int k=0;k<2;++k){
                            const e::simd<float,32> slice=acc.select<32,1>(32*k);
                            const e::simd<bf16,64> vals=av.select<64,1>(64*k);
                            acc.select<32,1>(32*k)=mx::dpas<8,4,float,float,bf16,bf16>(slice,bv,vals);
                        }
                    }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
                }else if(Path==2 || (Path==1 && j==0)){
#pragma unroll
                    for(int k=0;k<2;++k){
                        const e::simd<float,32> slice=acc.select<32,1>(32*k);
                        const auto vals=e::block_load<bf16,32>(x+64*k+side*32);
                        acc.select<32,1>(32*k)=mx::dpasw<8,4,float,bf16,bf16>(slice,bv,vals);
                    }
                }else {
                    const auto av=e::block_load<bf16,64>(x+side*64);
                    acc=mx::dpasw<8,8,float,bf16,bf16>(acc,bv,av);
                }
            }
        }
        if constexpr(!Pre)scv=e::block_load<float,8>(sc+t*8);
        if constexpr(Even){
            const unsigned me=stream*256u+part*128u,other=stream*256u+(part^1)*128u;
            const e::simd<float,32> lo=acc.select<32,1>(0),hi=acc.select<32,1>(32);
            e::slm_block_store<float,32>(other,part?lo:hi);
            e::barrier();
            const auto peer=e::slm_block_load<float,32>(me);
            e::simd<float,32> sums=part?(peer+hi):(lo+peer);
#pragma unroll
            for(int r=0;r<4;r++)sums.select<8,1>(r*8)=sums.select<8,1>(r*8)*scv;
            const e::simd<float,32> gate=e::simd<bf16,32>(sums);
            e::slm_block_store<float,32>(me,sigmoid_v<32>(gate));
        }else{
            if(part)e::slm_block_store<float,64>(stream*256u,acc);
            e::barrier();
            if(!part) {
                acc+=e::slm_block_load<float,64>(stream*256u);
#pragma unroll
                for(int r=0;r<8;r++)acc.select<8,1>(r*8)=acc.select<8,1>(r*8)*scv;
                const e::simd<float,64> gate=e::simd<bf16,64>(acc);
                e::slm_block_store<float,64>(stream*256u,sigmoid_v<64>(gate));
            }
        }
        if constexpr(!Pre){
#pragma unroll
            for(int s=0;s<4;s++)xv.template select<8,1>(s*8)=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
        }
        e::barrier();
        e::simd<float,8> mix(0.f);
#pragma unroll
        for(int s=0;s<4;s++){
            const auto sg=e::slm_block_load<float,8>(s*256u+lid*32u);
            const e::simd<float,8> v=xv.template select<8,1>(s*8);
            mix=sg*v+mix;
        }
        e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
    });
}