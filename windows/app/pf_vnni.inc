// An S714 work-item consumes two 8-column by 32-byte panels. In VNNI2,
// two consecutive 16-K tiles occupy exactly one 512-byte region. The
// low and high halves of each DPAS word come from the same column.
template<int Format>
inline void pf_bytes842(const int8_t* p, es::simd<int8_t,256>& left,
                        es::simd<int8_t,256>& right) SYCL_ESIMD_FUNCTION {
  static_assert(1<=Format && Format<=3);
  auto raw842=es::block_load<int8_t,512>(p);
  es::simd<uint16_t,256> v=raw842.template bit_cast_view<uint16_t>();
  if constexpr(Format==1) {
    es::simd<uint16_t,128> x,y;
#pragma unroll
    for(int i=0;i<8;++i) {
#pragma unroll
      for(int h=0;h<2;++h) {
        x.select<8,2>(i*16+h)=v.select<8,1>(i*32+h*16);
        y.select<8,2>(i*16+h)=v.select<8,1>(i*32+h*16+8);
      }
    }
    left=x.bit_cast_view<int8_t>();
    right=y.bit_cast_view<int8_t>();
  } else if constexpr(Format==2) {
    es::simd<uint16_t,128> x,y;
#pragma unroll
    for(int h=0;h<2;++h) {
      auto vv=v.bit_cast_view<uint16_t,16,16>();
      es::simd<uint16_t,64> lo=vv.template select<8,2,8,1>(h,0).read();
      es::simd<uint16_t,64> hi=vv.template select<8,2,8,1>(h,8).read();
      x.select<64,2>(h)=lo;
      y.select<64,2>(h)=hi;
    }
    left=x.bit_cast_view<int8_t>();
    right=y.bit_cast_view<int8_t>();
  } else {
    es::simd<uint32_t,64> x,y;
#pragma unroll
    for(int i=0;i<8;++i) {
      es::simd<uint32_t,16> lo=v.select<16,1>(i*32);
      es::simd<uint32_t,16> hi=v.select<16,1>(i*32+16);
      es::simd<uint32_t,16> w=lo|(hi<<16);
      x.select<8,1>(i*8)=w.select<8,1>(0);
      y.select<8,1>(i*8)=w.select<8,1>(8);
    }
    left=x.bit_cast_view<int8_t>();
    right=y.bit_cast_view<int8_t>();
  }
}
