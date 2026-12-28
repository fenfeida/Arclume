// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// One in-order queue per rank. All traffic flows through pinned host storage.
// A host queue join separates every producer and its consumer. No device waits
// on the other GPU, including after an exception or a late host submission.
#include "xenithium/kernels/comm/wire.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <stdexcept>
#include <algorithm>
#include <span>
#include <cstdint>
#include <array>
namespace xenithium::kernels::gx338 {
namespace e=sycl::ext::intel::esimd;
using U=uint32_t;
struct Field { U *dev,*host; U n,base; };
struct View {
  Field s[4]{};
  U nr=0,count=0;
  void add(U*d,U*h,size_t n){
    if(!d||!h||n==0||n>(16u<<20)||nr==4||((uintptr_t(d)|uintptr_t(h)|n)&3))
      throw std::invalid_argument("S338 span");
    s[nr++]={d,h,U(n/4),count};
    count+=U((n+255)/256);
  }
};
struct Bundle {
  View wr[2]{},rd[2]{};
  void bind(std::span<const SplitShare> sets,void*stage,size_t cap,int m){
    if(m<128||m>2560||sets.empty()||sets.size()>4||!stage)
      throw std::invalid_argument("S338 dimensions");
    size_t offs=0;
    for(const auto& z:sets){
      auto w=z.row_bytes;
      if(w==0||w>4096||(w&3)||!z.bufs||!z.bufs[0]||!z.bufs[1])throw std::invalid_argument("S338 stride");
      for(int r=0;r<2;r++){
        int lo=0,hi=0;
        pair_split_owner_rows(r,m,&lo,&hi,2);
        size_t start=size_t(lo)*w,len=size_t(hi-lo)*w;
        if(offs>cap||len>cap-offs)throw std::invalid_argument("S338 stage");
        auto*h=static_cast<U*>(stage)+offs/4;
        wr[r].add(static_cast<U*>(z.bufs[r])+start/4,h,len);
        rd[1-r].add(static_cast<U*>(z.bufs[1-r])+start/4,h,len);
        offs+=(len+63)&~size_t(63);
      }
    }
    if(offs>cap)throw std::invalid_argument("S338 padding");
  }
};
template<bool push> inline void transfer(const View& a,U i) SYCL_ESIMD_FUNCTION{
  const auto p=a.nr>3&&i>=a.s[3].base?a.s[3]:a.nr>2&&i>=a.s[2].base?a.s[2]:a.nr>1&&i>=a.s[1].base?a.s[1]:a.s[0];
  const U at=(i-p.base)*64;
  auto dev=p.dev+at,host=p.host+at;
  constexpr auto post=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
  constexpr auto uc=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
  if(at+64<=p.n){
    if constexpr(push)e::block_store<U,64>(host,e::block_load<U,64>(dev),post);
    else e::block_store<U,64>(dev,e::block_load<U,64>(host,uc));
  }else{
#pragma unroll
    for(U j=0;j<64;j+=32){
      e::simd<U,32> idx(j,1),off=idx*4;
      const auto valid=idx<(p.n-at);
      if constexpr(push)e::scatter<U,32>(host,off,e::gather<U,32>(dev,off,valid),valid,uc);
      else e::scatter<U,32>(dev,off,e::gather<U,32>(host,off,valid,uc),valid);
    }
  }
}
// Caller warrants: s[2] is a row of (two contiguous rank slices of 32)
// floats produced by gdn_rows_ab. Other slices of remote rows are not read.
// The staging offsets match the original host allocation exactly.
inline bool fits(const View& a){
   const auto n=a.s[1].n;
   return (a.nr==3 || (a.nr==4&&a.s[3].n==1024*n)) && n>=64&&n<=1280 &&
       a.s[0].n==512*n && a.s[2].n==64*n;
}
template<int mode,bool push>class Move338;
template<int mode,bool push>
static sycl::event move(sycl::queue&q,View a,U dest){
  static_assert(mode>=0 && mode<=4);
  if(!fits(a)||dest>1)throw std::invalid_argument("S338 size");
  constexpr U wg=16;
  // Modes 1 and 2 send all and half of the BF16 dots, respectively.
  // Mode 3 sends half of the FP32 dots. Mode 4 combines multiple rows.
  const U rows=a.s[1].n;
  const U gx=a.s[2].base;
  constexpr U nrow=mode==4?4:1;
  const U ng=(rows+nrow-1)/nrow;
  const U n=a.count-rows+ng;
  return q.parallel_for<Move338<mode,push>>(sycl::nd_range<1>((n+wg-1)&~(wg-1),wg),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    U id=U(it.get_global_id(0));if(id>=n)return;
    if constexpr(mode==0){transfer<push>(a,id);return;}
    if(id<gx){transfer<push>(a,id);return;}
    if(id>=gx+ng){transfer<push>(a,id+rows-ng);return;}
    const auto &p=a.s[2];
    constexpr auto post=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
    constexpr auto uc=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
    constexpr int cols=mode==1?64:32;
    U r=(id-gx)*nrow;
    U* dev=p.dev+64*r+(mode==1?0:32*dest);
    if constexpr(mode==3){
       auto*host=p.host+r*32;
       if constexpr(push)e::block_store<U,32>(host,e::block_load<U,32>(dev),post);
       else e::block_store<U,32>(dev,e::block_load<U,32>(host,uc));
    }else{
       U* host=p.host+r*(cols/2);
       using V=uint16_t;
       if constexpr(nrow>1){
         if(r+nrow<=rows){
           if constexpr(push){
             e::simd<V,nrow*cols> pack;
#pragma unroll
             for(int j=0;j<nrow;++j){
               auto bits=e::block_load<U,cols>(dev+64*j);
               pack.template select<cols,1>(j*cols)=bits.template bit_cast_view<V>().template select<cols,2>(1);
             }
             e::block_store<U,nrow*cols/2>(host,pack.template bit_cast_view<U>(),post);
           }else{
             auto pack=e::block_load<U,nrow*cols/2>(host,uc);
#pragma unroll
             for(int j=0;j<nrow;++j){
               e::simd<U,cols> bits(0u);
               bits.template bit_cast_view<V>().template select<cols,2>(1)=pack.template bit_cast_view<V>().template select<cols,1>(j*cols);
               e::block_store<U,cols>(dev+64*j,bits);
             }
           }
           return;
         }
       }
#pragma unroll
       for(int j=0;j<nrow;++j){
         if(r+j>=rows)continue;
         if constexpr(push){
           auto bits=e::block_load<U,cols>(dev+64*j);
           e::simd<V,cols> s=bits.template bit_cast_view<V>().template select<cols,2>(1);
           e::block_store<U,cols/2>(host+cols/2*j,s.template bit_cast_view<U>(),post);
         }else{
           auto s=e::block_load<U,cols/2>(host+cols/2*j,uc);
           e::simd<U,cols> bits(0u);
           bits.template bit_cast_view<V>().template select<cols,2>(1)=s.template bit_cast_view<V>();
           e::block_store<U,cols>(dev+64*j,bits);
         }
       }
    }
  });
}
static void join(sycl::queue&q0,sycl::queue&q1){
  q0.khr_flush();q1.khr_flush();
  q0.wait_and_throw();q1.wait_and_throw();
}

template<int v>static void test_both(sycl::queue&q0,sycl::queue&q1,const Bundle& b){
   move<v,true>(q0,b.wr[0],1); move<v,true>(q1,b.wr[1],0);
   join(q0,q1);
   move<v,false>(q0,b.rd[0],0); move<v,false>(q1,b.rd[1],1);
}
}
