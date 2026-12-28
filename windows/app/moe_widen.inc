// Gate storage contains signed two's complement nibbles in groups of
// 16 dwords. Down storage contains offset binary in groups of 16 bytes.
// All candidates yield adjacent k pairs, packed exactly as the BF16 DPAS B.
template<int Strategy,bool Gate>
inline esimd::simd<bf16,256> expand842(esimd::simd<uint8_t,128> bytes) SYCL_ESIMD_FUNCTION {
    if constexpr(Strategy==0){
        if constexpr(Gate)return widen218(bytes);
        else return move362(bytes);
    }else{
        using esimd::bfn_t;
        using I=esimd::simd<uint16_t,16>;
        using V=esimd::simd<uint32_t,16>;
        esimd::simd<uint32_t,128> result;
        I lut;
        if constexpr(Strategy==1){
            // BF16 representation of 0..7 followed by -8..-1.
            constexpr uint16_t table[16]={0,0x3f80,0x4000,0x4040,0x4080,0x40a0,0x40c0,0x40e0,
                0xc100,0xc0e0,0xc0c0,0xc0a0,0xc080,0xc040,0xc000,0xbf80};
#pragma unroll
            for(int i=0;i<16;++i)lut[i]=table[Gate?i:(i^8)];
        }
#pragma unroll
        for(int i=0;i<8;i++){
            V u;
            if constexpr(Gate){
                const V word=bytes.bit_cast_view<uint32_t>().select<16,1>(16*(i/4));
                u=word>>(8*(i%4));
            }else u=bytes.select<16,1>(16*i);
            if constexpr(Strategy==1){
                I lo=u&15u,hi=(u>>4)&15u;
                V pair;
                pair.bit_cast_view<uint16_t>().select<16,2>(0)=lut.iselect(lo);
                pair.bit_cast_view<uint16_t>().select<16,2>(1)=lut.iselect(hi);
                result.select<16,1>(16*i)=pair;
            }else if constexpr(Strategy==2){
                // Shift to signed byte positions then extend.
                if constexpr(!Gate)u^=0x88u;
                esimd::simd<int32_t,16> a=u<<28,b=u<<24;
                esimd::simd<float,16> lf=a>>28,hf=b>>28;
                V pair=hf.bit_cast_view<uint32_t>();
                pair.bit_cast_view<uint16_t>().select<16,2>(0)=lf.bit_cast_view<uint16_t>().select<16,2>(1);
                result.select<16,1>(16*i)=pair;
            }else if constexpr(Strategy==3){
                // FP32 magic constant representation in lane pairs.
                constexpr auto F=(bfn_t::x&bfn_t::y)^bfn_t::z;
                V lo=esimd::bfn<F>(u,V(15u),V(Gate?0x4b000008u:0x4b000000u));
                V hi=esimd::bfn<F>(u,V(240u),V(Gate?0x4b000080u:0x4b000000u));
                esimd::simd<float,16> f0=lo.bit_cast_view<float>()-8388616.f;
                esimd::simd<float,16> f1=hi.bit_cast_view<float>()*0.0625f-524296.f;
                V pair=f1.bit_cast_view<uint32_t>();
                pair.bit_cast_view<uint16_t>().select<16,2>(0)=f0.bit_cast_view<uint16_t>().select<16,2>(1);
                result.select<16,1>(16*i)=pair;
            }else{
                // Each nibble becomes a BF16 mantissa for 128..143.
                // A packed pair is widened, offset and truncated together.
                if constexpr(Gate)u^=0x88u;
                V both=(u&15u)|((u&240u)<<12)|0x43004300u;
                const esimd::simd<bf16,32> z=both.bit_cast_view<bf16>();
                esimd::simd<float,32> values=esimd::simd<float,32>(z)-136.f;
                esimd::simd<uint16_t,32> words=values.bit_cast_view<uint16_t>().select<32,2>(1);
                result.select<16,1>(16*i)=words.bit_cast_view<uint32_t>();
            }
        }
        return result.bit_cast_view<bf16>();
    }
}