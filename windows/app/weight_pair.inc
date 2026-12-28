// Four pairs (W4 k/k+1) per word. After repacking, the two
// signed offsets for a pair occupy corresponding nibbles in the low
// and high 16 bits. Lines stay 128 bytes and no extra bits are stored.
// Synthetic-screening kernel only, not a model format.
template<int Mode>
using Param270=std::conditional_t<(Mode&1)!=0,sycl::half,bf16>;

template<int Mode,int N>
inline esimd::simd<Param270<Mode>,N> input270(esimd::simd<bf16,N> x) SYCL_ESIMD_FUNCTION {
    if constexpr((Mode&1)==0)return x;
    else {
        constexpr float up=(Mode&16)?1.f:64.f;
        esimd::simd<sycl::half,N> out;
#pragma unroll
        for(int n=0;n<N;n+=16) {
            const esimd::simd<float,16> v=esimd::simd<bf16,16>(x.template select<16,1>(n));
            out.template select<16,1>(n)=esimd::simd<sycl::half,16>(v*up);
        }
        return out;
    }
}
template<int Mode>
inline esimd::simd<Param270<Mode>,256> weight270(esimd::simd<uint8_t,128> bytes) SYCL_ESIMD_FUNCTION {
    using esimd::bfn_t;
    using I=esimd::simd<uint32_t,16>;
    using W=Param270<Mode>;
    constexpr auto fn=(bfn_t::x&bfn_t::y)|bfn_t::z;
    constexpr int shift=((Mode&1)!=0&&(Mode&16)==0)?6:0;
    constexpr float unit=1.f/float(1<<shift);
    esimd::simd<W,256> r;
#pragma unroll
    for(int h=0;h<2;h++){
        const I word=bytes.bit_cast_view<uint32_t>().select<16,1>(h*16);
#pragma unroll
        for(int i=0;i<4;i++) {
            // The mantissa starts at bit 0 or 4. Adjustment of the base
            // exponent gives the same increment in both positions.
            constexpr int tweak=(Mode&2)?1:0;
            const int offset=tweak?0:(i%2)*4;
            const I x=word>>(4*i-offset);
            const uint32_t bias=uint32_t(25-shift-offset)*0x04000400u;
            I bits=esimd::bfn<fn>(x,I(0x000f000fu<<offset),I(bias));
            const float minus=unit*float((1024>>offset)+8);
            const esimd::simd<sycl::half,32> y=bits.bit_cast_view<sycl::half>();
            const esimd::simd<sycl::half,32> v=y-esimd::simd<sycl::half,32>(sycl::half(minus));
            const int target=h*128+i*32;
            if constexpr((Mode&1)!=0)r.template select<32,1>(target)=v;
            else {
                esimd::simd<float,32> a=v;
                esimd::simd<uint16_t,32> w=a.bit_cast_view<uint16_t>().select<32,2>(1);
                r.template select<32,1>(target)=w.bit_cast_view<bf16>();
            }
        }
    }
    return r;
}
