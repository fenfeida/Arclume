// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "lane411.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include <algorithm>
namespace xenithium::kernels::arc_q8_152 {
bool use(int,int,const PairSplit&,sycl::queue*);
sycl::event wait(sycl::queue&,const uint32_t*,uint32_t,const PairSplit&);
}
namespace xenithium::kernels::n411 {
// S383's host join has completed on both in-order queues, same as S152.
// Retain its packet eligibility, generation checks and error pointers.
extern "C" bool q4_prepare411(Call&call,sycl::queue *const q[],sycl::queue *const side[],int m,int n,
  const float *const part[],hc_bf16 *const out[],const PairSplit sp[],uint32_t seq,const PairSplitAdd *add){
  if(call.ready||m<128||m>2560||n!=2048||!side)return false;
  for(int c=0;c<2;c++){
    if(q[c]!=side[c]||!q[c]||!q[c]->is_in_order()||!arc_q8_152::use(m,n,sp[c],side[c])||
      sp[c].card!=c||!sp[c].error||sp[c].host!=sp[0].host||!part[c]||!out[c])return false;
    if(add&&(!add[c].p||!add[c].scale))return false;
  }
  const auto slot=sp[0].host->part_slot(seq);
  for(int c=0;c<2;++c){
    int lo,hi;pair_split_owner_rows(c,m,&lo,&hi);
    if(hi<=lo||lo<0||hi>m||!sp[c].host->part[slot][1-c])return false;
    size_t at=size_t(lo)*n;
    call.p[c]={part[c]+at,reinterpret_cast<const int8_t*>(sp[c].host->part[slot][1-c]),
      out[c]+at,add?add[c].p+at:nullptr,add?add[c].scale+lo:nullptr,lo,hi,q[c]};
  }
  for(int c=0;c<2;c++)
    arc_q8_152::wait(*q[c],sp[c].flags+kPairSplitHostRecvWord+16*(1-c),seq,sp[c]);
  return true;
}
static_assert(std::is_same_v<decltype(&q4_prepare411),Prepare>);
