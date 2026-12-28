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
}

#include <dlfcn.h>
#include <cstdio>
#include <array>
// Local DG2: tile fence on the single-tile GPU, uncached host mailboxes.
// Local DG2 port: bounded polling, including when device timestamps are paused.
// Xenithium · two-card sum of fp32 partials (see wire.hpp).
#include "xenithium/kernels/comm/wire.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "comm/mailbox_esimd.hpp"
#include "comm/split_sum_esimd.hpp"
#include "xenithium/util/transport.hpp"

namespace xenithium::kernels {
namespace bc214 {
namespace esimd = sycl::ext::intel::esimd;
using U=uint32_t;
class PairFlagK;
class PairWaitK;
constexpr auto kFlagUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                           esimd::alignment<16>};
// One word of the peer's (or shared host) flag line = seq, after this queue's earlier copies (in order).
sycl::event flag_store(sycl::queue &q, uint32_t *peer_line, uint32_t seq) {
  return q.parallel_for<PairFlagK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
    esimd::block_store<uint32_t, 4>(peer_line, esimd::simd<uint32_t, 4>(seq), kFlagUc);
  });
}
// One work-item spins until this card's (or partner's host) flag line holds seq (bounded: error + give up), so the
// kernels after it on the in-order queue see the peer's copy (one item polls the line, not every
// item of the sum kernel). span (diagnostic): null, or [entry, exit] rdtsc of this wait.
sycl::event flag_wait(sycl::queue &q, const uint32_t *line, uint32_t seq, uint64_t wait_cycles, uint32_t *error, uint64_t *span = nullptr,
                      bool host_staged = false, uint32_t spin_backoff = 0) {
  return q.parallel_for<PairWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint32_t, 4> v = host_staged ? esimd::block_load<uint32_t, 4>(line, split::kLineUc) : esimd::block_load<uint32_t, 4>(line, mail::kUc);
    const uint64_t t0 = esimd::rdtsc();
    uint32_t dg2_polls = 0;
    uint32_t delay = 0;
    while (v[0] != seq) {
      mail::spin_pause(delay, spin_backoff);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
      v = host_staged ? esimd::block_load<uint32_t, 4>(line, split::kLineUc) : esimd::block_load<uint32_t, 4>(line, mail::kUc);
      if (v[0] != seq && (++dg2_polls >= 32768u || esimd::rdtsc() - t0 > wait_cycles)) {
        error[0] = 1u;
        break;
      }
    }
    if (host_staged) esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
    if (span) {
      esimd::simd<uint64_t, 2> s;
      s[0] = t0;
      s[1] = esimd::rdtsc();
      s.copy_to(span);
    }
  });
}

template<bool>class Move;
struct Span{U* dev;U* host;U n,base;};
struct Packet {
 Span s[4]{}; U sz=0,nr=0;
 void add(void*d,void*h,size_t start,size_t bytes){
  if(nr>=4||!d||!h||!bytes||bytes>(16u<<20)||(((uintptr_t)d|(uintptr_t)h|start|bytes)&3)){std::fprintf(stderr,"bound214 nr=%u align=%zu/%zu at=%zu bytes=%zu null=%d/%d\\n",nr,(uintptr_t)d%64,(uintptr_t)h%64,start,bytes,!d,!h);throw std::runtime_error("packet bound");}
  s[nr++]={(U*)d+start/4,(U*)h+start/4,U(bytes/4),sz};
  sz+=U((bytes+255)/256);
 }
};
template<bool push> sycl::event move(sycl::queue&q,Packet a){
 auto n=(a.sz+15u)&~15u;
 if(!n)throw std::runtime_error("empty broadcast");
 return q.parallel_for<Move<push>>(sycl::nd_range<1>(n,16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
   const U i=it.get_global_id(0);if(i>=a.sz)return;
   // 256-byte device transactions. Quantized rows stream first,
   // followed by the corresponding per-group scales and optional routing tables.
   const auto p=a.nr>3&&i>=a.s[3].base?a.s[3]:a.nr>2&&i>=a.s[2].base?a.s[2]:a.nr>1&&i>=a.s[1].base?a.s[1]:a.s[0];
   U at=(i-p.base)*64;
   auto dev=p.dev+at;auto host=p.host+at;
   constexpr auto post=esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,esimd::cache_hint_L2<esimd::cache_hint::uncached>,esimd::alignment<4>};
   constexpr auto uc=esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,esimd::cache_hint_L2<esimd::cache_hint::uncached>,esimd::alignment<4>};
   if(at+64<=p.n){
     if constexpr(push)esimd::block_store<U,64>(host,esimd::block_load<U,64>(dev),post);
     else esimd::block_store<U,64>(dev,esimd::block_load<U,64>(host,uc));
   }else{
#pragma unroll
     for(U j=0;j<64;j+=32){
       esimd::simd<U,32> idx(j,1);esimd::simd<U,32> off=idx*4;
       auto m=idx<(p.n-at);
       if constexpr(push)esimd::scatter<U,32>(host,off,esimd::gather<U,32>(dev,off,m),m,uc);
       else esimd::scatter<U,32>(dev,off,esimd::gather<U,32>(host,off,m,uc),m);
     }
   }
 });
}
}

namespace gx338 {
static inline bool selected(const SplitHost::PendingShare& ps){
  // Only set in our paired Qwen38 launcher. With two ranks, the prefill
  // code addresses gx_ab[r*64 + rank*32 : +32], including its saved log.
  static const bool enabled=[](){
    const char *v=std::getenv("Q4_GX343");
    return v&&v[0]=='1'&&!v[1];
  }();
  return enabled&&ps.m>=128&&ps.m<=2560&&ps.tail==0&&
      (ps.n_sets==3||(ps.n_sets==4&&ps.sets[3].row_bytes==4096))&&
      ps.sets[0].row_bytes==2048&&ps.sets[1].row_bytes==4&&ps.sets[2].row_bytes==256;
}
template<bool push>
static sycl::event specialized(sycl::queue&q, const bc214::Packet&p,U dest){
   static const bool first=[](){
     std::fprintf(stderr,"Q4_GX343 %s mode=2\n",push?"publish":"consume");
     return true;
   }();
   (void)first;
   View v{};
   for(U i=0;i<p.nr;++i)v.add(p.s[i].dev,p.s[i].host,size_t(p.s[i].n)*4);
   return move<2,push>(q,v,dest);
}
}
sycl::event pair_split_share(sycl::queue &q, sycl::queue *side, int card, int m, std::span<const SplitShare> sets, const PairSplit &sp, uint32_t seq,
                             const sycl::event *after, int tail) {

  static auto orig=(decltype(&pair_split_share))dlsym(RTLD_NEXT,"_ZN9xenithium7kernels16pair_split_shareERN4sycl3_V15queueEPS3_iiSt4spanIKNS0_10SplitShareELm18446744073709551615EERKNS0_9PairSplitEjPKNS2_5eventEi");
  if(!orig)throw std::runtime_error("missing share");
  if(!sp.host||sp.cards!=2||tail||!q.is_in_order()||!sp.dg2_packet||m<128||sets.size()<3||sets.size()>4||sets[0].row_bytes!=2048)
     return orig(q,side,card,m,sets,sp,seq,after,tail);
  for(const auto&x:sets)if(x.row_bytes%4) return orig(q,side,card,m,sets,sp,seq,after,tail);
  static bool once=[](){std::fprintf(stderr,"Q4_PUSH214 active\n");return true;}();
  const bool quad = sp.cards == kWireCardsMax;
  if (sp.cards != 2 && !quad) throw std::invalid_argument("pair_split_share: two or four cards");
  if (card < 0 || card >= sp.cards || ((quad || sp.host) && card != sp.card))
    throw std::invalid_argument("pair_split_share: the card is not the split's");
  if (m < 1 || m > sp.rows_max || sets.empty()) throw std::invalid_argument("pair_split_share: rows / buffer sets");
  if (seq == 0 || seq >= kPairSplitSeqs || (side && !sp.seq_tab)) throw std::invalid_argument("pair_split_share: seq / its table");
  for (const SplitShare &set : sets) {
    bool named = set.bufs != nullptr && set.row_bytes > 0;
    for (int c = 0; named && c < sp.cards; ++c) named = set.bufs[c] != nullptr;
    if (!named) throw std::invalid_argument("pair_split_share: every card's buffer and the row size");
  }
  int lo = 0, hi = 0;
  pair_split_owner_rows(card, m, &lo, &hi, sp.cards);
  if (tail > 0) lo = std::max(lo, hi - tail);
  if (sp.host) {
    if (!sp.flags || !sp.host->share[0] || !sp.host->share[1] || sets.size() > static_cast<size_t>(SplitHost::kMaxShareSets))
      throw std::invalid_argument("pair_split_share: host-staged buffers / set count");
    const int slot = sp.host->share_slot(seq);
    SplitHost::PendingShare &ps = sp.host->pending[slot];
    size_t off = 0;
    ps.seq = seq;
    ps.m = m;
    ps.tail = tail;
    ps.n_sets = static_cast<int>(sets.size());
    for (size_t i = 0; i < sets.size(); ++i) {
      ps.sets[i].row_bytes = sets[i].row_bytes;
      ps.sets[i].host_off = off;
      for (int c = 0; c < sp.cards; ++c) ps.sets[i].bufs[c] = sets[i].bufs[c];
      const size_t bytes = static_cast<size_t>(m) * sets[i].row_bytes;
      const size_t cut=size_t(m/2)*sets[i].row_bytes; off += ((cut+63)&~size_t(63)) + ((bytes-cut+63)&~size_t(63));
    }
    if (off > sp.host->share_bytes) throw std::invalid_argument("pair_split_share: host-staged share buffer too small");
    auto *stage = static_cast<std::byte *>(sp.host->share[slot]);

    bc214::Packet p;
    for(int i=0;i<ps.n_sets;i++){
      auto&z=ps.sets[i];
      p.add(z.bufs[card],stage+z.host_off+((-size_t(lo)*z.row_bytes)&63),size_t(lo)*z.row_bytes,size_t(hi-lo)*z.row_bytes);
    }
    if(after)q.ext_oneapi_submit_barrier({*after});
    if(gx338::selected(ps))gx338::specialized<true>(q,p,1-card);
    else bc214::move<true>(q,p);
    return bc214::flag_store(q,sp.flags+kPairSplitHostOutWord+16*card,seq);
  }
  throw std::runtime_error("packet invariant");
}
sycl::event pair_split_wait(sycl::queue &q, const PairSplit &sp, uint32_t seq) {
  if (seq == 0 || seq >= kPairSplitSeqs || !sp.flags || !sp.error) throw std::invalid_argument("pair_split_wait: seq / flags");

 static auto orig=(decltype(&pair_split_wait))dlsym(RTLD_NEXT,"_ZN9xenithium7kernels15pair_split_waitERN4sycl3_V15queueERKNS0_9PairSplitEj");
 if(!orig)throw std::runtime_error("missing wait");
 if(!sp.host||sp.cards!=2||!sp.dg2_packet||!q.is_in_order())return orig(q,sp,seq);
 if(sp.card<0||sp.card>=2)throw std::runtime_error("bad rank");
 const int slot=sp.host->find_share_slot(seq);
 if(slot<0||sp.host->pending[slot].seq!=seq||!sp.host->share[slot])throw std::runtime_error("bad host share packet");
 auto& ps=sp.host->pending[slot];
 if(ps.n_sets<3||ps.n_sets>4||ps.sets[0].row_bytes!=2048||ps.tail||ps.m<128)return orig(q,sp,seq);
 for(int i=0;i<ps.n_sets;i++)if(ps.sets[i].row_bytes%4)return orig(q,sp,seq);
 auto *stage=static_cast<std::byte*>(sp.host->share[slot]);
 int lo,hi;pair_split_owner_rows(1-sp.card,ps.m,&lo,&hi,2);
 bc214::Packet p;
 for(int i=0;i<ps.n_sets;i++){
   auto&z=ps.sets[i];
   p.add(z.bufs[sp.card],stage+z.host_off+((-size_t(lo)*z.row_bytes)&63),size_t(lo)*z.row_bytes,size_t(hi-lo)*z.row_bytes);
 }
 bc214::flag_wait(q,sp.flags+kPairSplitHostOutWord+16*(1-sp.card),seq,sp.wait_cycles,sp.error,sp.wait_span?sp.wait_span+2:nullptr,true,sp.spin_backoff);
 if(gx338::selected(ps))return gx338::specialized<false>(q,p,sp.card);
 return bc214::move<false>(q,p);
}
}
