// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <dlfcn.h>
#include <cstdlib>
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
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
namespace arc_q8_152 {
class Pack;
class Ready;
template<bool,int> class Sum152;
bool use(int m,int n,const PairSplit&sp,sycl::queue*side) {
 return side && sp.host && sp.cards==2 && sp.bf16 && n==2048 && m>=128 && sp.stage && sp.flags && sp.seq_tab && sp.dg2_packet;
}
inline uint32_t* line(const PairSplit&sp,int card,int){return sp.flags+kPairSplitHostRecvWord+16*card;}
sycl::event wait(sycl::queue&q,const uint32_t*ptr,uint32_t seq,const PairSplit&sp) {
 uint64_t limit=sp.wait_cycles;uint32_t *err=sp.error;uint32_t spin=sp.spin_backoff;
 return q.parallel_for<Ready>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
   constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,esimd::alignment<16>};
   auto v=esimd::block_load<uint32_t,4>(ptr,uc);
   uint64_t t=esimd::rdtsc();uint32_t delay=0;
   for(unsigned i=0;v[0]!=seq && i<32768;++i) {
     mail::spin_pause(delay,spin);
     esimd::fence<esimd::memory_kind::global,esimd::fence_flush_op::none,esimd::fence_scope::tile>();
     v=esimd::block_load<uint32_t,4>(ptr,uc);
     if(esimd::rdtsc()-t>limit) break;
   }
   if(v[0]!=seq)err[0]=1u;
   esimd::fence<esimd::memory_kind::global,esimd::fence_flush_op::none,esimd::fence_scope::tile>();
 });
}
template<bool ADD,int G>
sycl::event merge(sycl::queue&q,int rn,int n,const float *a,const bf16 *b,bf16 *o,const float *ap,const float *as) {
 const size_t items=size_t(rn)*n/256;
 const auto *sx=reinterpret_cast<const int8_t*>(b);
 const auto *sy=reinterpret_cast<const float*>(sx+items*256);
 return q.parallel_for<Sum152<ADD,G>>(sycl::nd_range<1>(items,G?G:(items%16?1:16)),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
   const size_t base=it.get_global_id(0)*256;
   auto qt=split::peer_load<true,int8_t,256>(sx+base);
   constexpr auto uc=esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,esimd::cache_hint_L2<esimd::cache_hint::uncached>,esimd::alignment<16>};
   
    esimd::simd<float,4> temp;
    if constexpr(G){
      esimd::slm_init<G*16>();
      const unsigned lane=it.get_local_id(0);
      if(lane==0){
        auto sc=esimd::block_load<float,G*4>(sy+base/64,uc);
        esimd::slm_block_store<float,G*4>(0,sc);
      }
      esimd::barrier();
      temp=esimd::slm_block_load<float,4>(lane*16);
    }else temp=esimd::block_load<float,4>(sy+base/64,uc);
    const esimd::simd<float,4> scale=temp;
   esimd::simd<float,64> v[4];
#pragma unroll
   for(int p=0;p<4;++p)v[p]=esimd::block_load<float,64>(a+base+64*p);
#pragma unroll
   for(int p=0;p<4;++p){
     const size_t off=base+64*p;
     const esimd::simd<bf16,64> mine=v[p];
     esimd::simd<int8_t,64> qi=qt.select<64,1>(64*p);
     const esimd::simd<bf16,64> peer=esimd::simd<float,64>(qi)*scale[p];
     v[p]=esimd::simd<float,64>(mine)+esimd::simd<float,64>(peer);
     if constexpr(ADD)v[p]=esimd::block_load<float,64>(ap+off)*as[base/n]+v[p];
   }
#pragma unroll
   for(int p=0;p<4;++p){
     const esimd::simd<bf16,64> x=v[p];
     x.copy_to(o+base+p*64);
   }
 });
}

template<bool ADD>
sycl::event reduce(sycl::queue&q,int rn,int n,const float *a,const bf16 *b,bf16 *o,const float *ap,const float *as,int g=8){
 if(g==8 && n==2048)return merge<ADD,8>(q,rn,n,a,b,o,ap,as);
 if(g==4 && n==2048)return merge<ADD,4>(q,rn,n,a,b,o,ap,as);
 return merge<ADD,0>(q,rn,n,a,b,o,ap,as);
}
extern "C" void bench152(sycl::queue&q,int rn,int n,const float *a,const bf16 *b,bf16 *o,const float *ap,const float *as,int g){
 if(ap)reduce<true>(q,rn,n,a,b,o,ap,as,g);
 else reduce<false>(q,rn,n,a,b,o,ap,as,g);
}
PairSplitEvents consume(sycl::queue *const q[2],int m,int n,const float *const part[2],bf16 *const out[2],const PairSplit sp[2],uint32_t seq,const PairSplitAdd *add){
 PairSplitEvents ev;
 const int slot=sp[0].host->part_slot(seq);
 constexpr int count=1;
 for(int c=0;c<2;++c){
    int lo,hi;pair_split_owner_rows(c,m,&lo,&hi);
    const bf16 *b=reinterpret_cast<const bf16*>(sp[c].host->part[slot][1-c]);
    for(int j=0;j<count;++j){
       const int off=(hi-lo)*j/count, end=(hi-lo)*(j+1)/count, l=lo+off;
       ev.recv[c]=wait(*q[c],line(sp[c],1-c,j),seq,sp[c]);
       const float *pa=part[c]+size_t(l)*n;
       const bf16 *pb=b+size_t(off)*n;
       bf16 *po=out[c]+size_t(l)*n;
       ev.sum[c]=add?reduce<true>(*q[c],end-off,n,pa,pb,po,add[c].p+size_t(l)*n,add[c].scale+l)
                     :reduce<false>(*q[c],end-off,n,pa,pb,po,nullptr,nullptr);
    }
    ev.done[c]=ev.sum[c];
 }
 return ev;
}
}
PairSplitEvents pair_split_finish(sycl::queue *const q[2],sycl::queue *const side[2],int m,int n,const float *const part[2],bf16 *const out[2],const PairSplit sp[2],uint32_t seq,const PairSplitAdd *add,SplitRows rows){
 static auto old=reinterpret_cast<decltype(&pair_split_finish)>(dlsym(RTLD_NEXT,"_ZN9xenithium7kernels17pair_split_finishEPKPN4sycl3_V15queueES6_iiPKPKfPKPNS2_3ext6oneapi8bfloat16EPKNS0_9PairSplitEjPKNS0_12PairSplitAddENS0_9SplitRowsE"));
 if(!old)throw std::runtime_error("missing pair_split_finish");
 if(side && arc_q8_152::use(m,n,sp[0],side[0]) && arc_q8_152::use(m,n,sp[1],side[1]))
    {if(rows!=SplitRows::owner)throw std::runtime_error("DG2 PP Q8 requires row owner");return arc_q8_152::consume(q,m,n,part,out,sp,seq,add);}
 return old(q,side,m,n,part,out,sp,seq,add,rows);
}
}
