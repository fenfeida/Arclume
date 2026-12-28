// Form a row-major BF16 view in a stream-local buffer. Each input tile
// holds eight K pairs in VNNI2 order. Conversion of signed bytes to BF16
// is exact. Raw 16-bit sources go through without numeric conversion.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <stdexcept>
namespace s842restore {
namespace e=sycl::ext::intel::esimd;
template<bool Raw,int B,int Order> class Expand;
template<bool Raw,int B,int Order=0>
inline sycl::event unpack(sycl::queue& q,int n,int k,const void* source,void* dest){
 static_assert(B==0||B==1||B==2||B==4);
 static_assert(Order==0||Order==1);
 if(!source||!dest||n<16||k<128||n%16||k%128||n>8192||k>8192||
    (reinterpret_cast<uintptr_t>(source)&3)||(reinterpret_cast<uintptr_t>(dest)&3)||
    source==dest||!q.is_in_order()||
    q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)
    throw std::invalid_argument("Unpack requires a contiguous device matrix and ordered stream");
 const int cols=n/16;
 auto dst=static_cast<uint16_t*>(dest);
 if constexpr(!B) {
  auto w=static_cast<const uint16_t*>(source);
  auto a=static_cast<const int8_t*>(source);
  return q.parallel_for<Expand<Raw,B,Order>>(sycl::range<1>(size_t(n)*k/16),[=](sycl::id<1> ix){
   int v=int(ix[0]);int i=v&15,t=(v>>4)%cols,j=(v>>4)/cols;
   size_t off=(size_t(j/8)*cols+t)*2048+(j&7)*256+i*2;
   const size_t row=size_t(16*t+i)*k+j*16;
   #pragma unroll
   for(int r=0;r<8;++r) {
    #pragma unroll
    for(int u=0;u<2;u++){
     if constexpr(Raw)dst[row+2*r+u]=w[off+32*r+u];
     else dst[row+2*r+u]=uint16_t(sycl::bit_cast<uint32_t>(float(a[off+32*r+u]))>>16);
    }
   }
  });
 }else{
  using Pair=std::conditional_t<Raw,uint32_t,uint16_t>;
  const auto* w=static_cast<const Pair*>(source);
  return q.parallel_for<Expand<Raw,B,Order>>(sycl::range<1>(size_t(n)*k/(256*B)),[=](sycl::id<1> ix) SYCL_ESIMD_KERNEL {
   const int task=int(ix[0]);
   const int j=Order?task/cols:(task%(8/B))+(task/((8/B)*cols))*(8/B);
   const int t=Order?task%cols:(task/(8/B))%cols;
   const int offset=((j/(8/B))*cols+t)*1024+(j%(8/B))*128*B;
   e::simd<Pair,128*B> z;
   #pragma unroll
   for(int h=0;h<B;h++)
     z.template select<128,1>(h*128)=e::block_load<Pair,128>(w+offset+h*128);
   #pragma unroll
   for(int r=0;r<16;r++){
     e::simd<Pair,8*B> x=z.template select<8*B,16>(r);
     e::simd<uint16_t,16*B> out;
     if constexpr(Raw)out=x.template bit_cast_view<uint16_t>();
     else {
       const e::simd<int8_t,16*B> bytes=x.template bit_cast_view<int8_t>();
       e::simd<float,16*B> f=bytes;
       out=f.template bit_cast_view<uint16_t>().template select<16*B,2>(1);
     }
     e::block_store<uint16_t,16*B>(dst+(16*t+r)*k+j*16*B,out);
   }
  });
 }
}
}
