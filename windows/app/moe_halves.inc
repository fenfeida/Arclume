// Routes with one to four active rows use two BF16 DPAS instructions per
// 16 columns. Generate their B fragments directly. K, row and accumulation
// order remain unchanged. Format on input: signed S4, four bytes per column.
template<int Format842>
inline esimd::simd<bf16,256> halves842(esimd::simd<uint8_t,128> src) SYCL_ESIMD_FUNCTION {
    if constexpr(Format842==0){
        auto v=widen218(src);
        esimd::simd<bf16,256> x;
#pragma unroll
        for(int i=0;i<8;++i){
            x.select<16,1>(i*16)=v.select<16,1>(i*32);
            x.select<16,1>(128+i*16)=v.select<16,1>(i*32+16);
        }
        return x;
    }else{
        using esimd::bfn_t;
        constexpr auto F=(bfn_t::x & bfn_t::y)^bfn_t::z;
        constexpr int width=Format842<=6?8:16;
        using V=esimd::simd<uint32_t,width>;
        using Floats=esimd::simd<float,width>;
        esimd::simd<uint32_t,128> packed;
        auto words=src.bit_cast_view<uint32_t>().read();
        constexpr int stride=Format842%3==1?1:2;
#pragma unroll
        for(int block=0;block<32/width;++block){
            constexpr bool grouped=Format842>=4 && width==8;
            const int k=width==16?block:(grouped?block%2:block/2);
            const int half=width==16?0:(grouped?block/2:block%2);
            V col=words.template select<width,1>(k*16+half*8);
#pragma unroll
            for(int j=0;j<4;++j){
                constexpr bool useint=Format842%3==0;
                V pair;
                if constexpr(useint){
                    esimd::simd<int32_t,width> a=col<<(28-j*8),b=col<<(24-j*8);
                    Floats lo=a>>28,hi=b>>28;
                    pair=hi.template bit_cast_view<uint32_t>();
                    pair.template bit_cast_view<uint16_t>().template select<width,2>(0)=
                        lo.template bit_cast_view<uint16_t>().template select<width,2>(1);
                }else{
                    int s=(j%stride)*8;
                    V word=col>>((j/stride)*stride*8);
                    V a=esimd::bfn<F>(word,V(15u<<s),V(0x4b000000u|(8u<<s)));
                    V b=esimd::bfn<F>(word,V(240u<<s),V(0x4b000000u|(128u<<s)));
                    Floats lo=a.template bit_cast_view<float>()*(s?1.f/256.f:1.f)-(s?32776.f:8388616.f);
                    Floats hi=b.template bit_cast_view<float>()*(s?1.f/4096.f:1.f/16.f)-(s?2056.f:524296.f);
                    pair=hi.template bit_cast_view<uint32_t>();
                    pair.template bit_cast_view<uint16_t>().template select<width,2>(0)=
                        lo.template bit_cast_view<uint16_t>().template select<width,2>(1);
                }
                if constexpr(width==8){
                    packed.select<8,1>(half*64+k*32+j*8)=pair;
                }else{
                    packed.select<8,1>(k*32+j*8)=pair.template select<8,1>(0);
                    packed.select<8,1>(64+k*32+j*8)=pair.template select<8,1>(8);
                }
            }
        }
        return packed.bit_cast_view<bf16>();
    }
}