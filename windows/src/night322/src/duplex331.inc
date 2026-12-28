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
namespace xenithium::kernels::duplex331 {
namespace e=sycl::ext::intel::esimd;
using U=uint32_t;
struct Field { U *dev,*host; U n,base; };
struct View {
  Field s[4]{};
  U nr=0,count=0;
  void add(U*d,U*h,size_t n){
    if(!d||!h||n==0||n>(16u<<20)||nr==4||((uintptr_t(d)|uintptr_t(h)|n)&3))
      throw std::invalid_argument("S331 span");
    s[nr++]={d,h,U(n/4),count};
    count+=U((n+255)/256);
  }
};
struct Bundle {
  View wr[2]{},rd[2]{};
  void bind(std::span<const SplitShare> sets,void*stage,size_t cap,int m){
    if(m<128||m>2560||sets.empty()||sets.size()>4||!stage)
      throw std::invalid_argument("S331 dimensions");
    size_t offs=0;
    for(const auto& z:sets){
      auto w=z.row_bytes;
      if(w==0||w>4096||(w&3)||!z.bufs||!z.bufs[0]||!z.bufs[1])throw std::invalid_argument("S331 stride");
      for(int r=0;r<2;r++){
        int lo=0,hi=0;
        pair_split_owner_rows(r,m,&lo,&hi,2);
        size_t start=size_t(lo)*w,len=size_t(hi-lo)*w;
        if(offs>cap||len>cap-offs)throw std::invalid_argument("S331 stage");
        auto*h=static_cast<U*>(stage)+offs/4;
        wr[r].add(static_cast<U*>(z.bufs[r])+start/4,h,len);
        rd[1-r].add(static_cast<U*>(z.bufs[1-r])+start/4,h,len);
        offs+=(len+63)&~size_t(63);
      }
    }
    if(offs>cap)throw std::invalid_argument("S331 padding");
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
template<int mode>class Xfer;
template<int mode>static sycl::event move(sycl::queue&q,View a,View b,U i0,U i1,U j0,U j1){
  static_assert(mode>=1 && mode<=4);
  if(i0>i1||i1>a.count||j0>j1||j1>b.count)throw std::invalid_argument("S331 slice");
  constexpr U wg=16;
  const U n=mode==4?2*std::max(i1-i0,j1-j0):std::max(i1-i0,j1-j0);
  if(!n)throw std::invalid_argument("S331 empty");
  return q.parallel_for<Xfer<mode>>(sycl::nd_range<1>((n+wg-1)&~(wg-1),wg),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    U id=U(it.get_global_id(0));
    if constexpr(mode==4){
      if((id&1)==0){if(i0+id/2<i1)transfer<true>(a,i0+id/2);}
      else if(j0+id/2<j1)transfer<false>(b,j0+id/2);
    }else{
      if constexpr(mode&1)if(i0+id<i1)transfer<true>(a,i0+id);
      if constexpr(mode&2)if(j0+id<j1)transfer<false>(b,j0+id);
    }
  });
}
static void join(sycl::queue&q0,sycl::queue&q1){
  q0.khr_flush();q1.khr_flush();
  q0.wait_and_throw();q1.wait_and_throw();
}
static void exchange(sycl::queue&q0,sycl::queue&q1,const Bundle& b,int parts,bool alt=false){
  if(parts<1||parts>16||!q0.is_in_order()||!q1.is_in_order())
    throw std::invalid_argument("S331 order");
  const auto cut=[&](U n,int k){return U(size_t(n)*k/parts);};
  for(int k=0;k<=parts;k++){
    for(int r=0;r<2;r++){
      sycl::queue &q=r?q1:q0;
      const auto&a=b.wr[r];const auto&d=b.rd[r];
      if(k==0)move<1>(q,a,d,0,cut(a.count,1),0,0);
      else if(k==parts)move<2>(q,a,d,0,0,cut(d.count,k-1),d.count);
      else {
        U i0=cut(a.count,k),i1=cut(a.count,k+1),j0=cut(d.count,k-1),j1=cut(d.count,k);
        if(alt)move<4>(q,a,d,i0,i1,j0,j1);
        else move<3>(q,a,d,i0,i1,j0,j1);
      }
    }
    // The final pull precedes its consumer in the same in-order queue.
    if(k!=parts)join(q0,q1);
  }
}
}
