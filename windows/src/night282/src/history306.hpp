// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include "far306.hpp"
#include <cstdlib>
#include <cstdio>
#include <memory>
#include <algorithm>
#include <array>
#include <vector>
#include <stdexcept>
#include <dlfcn.h>
namespace local306 {
// Experiment for one sequence. Only prompt keys/values on the drafter are
// copied out; a reset invalidates all older positions in the archive.
struct Archive{
  sycl::context context;
  uint32_t *host=nullptr,*backup=nullptr;
  int32_t *pages=nullptr,*rec=nullptr;
  int extent=-1;
  uint64_t rows=0,holes=0;
  Archive(sycl::queue&q):context(q.get_context()){}
  void alloc(sycl::queue&q,int cap,int F){
    if(!q.is_in_order())throw std::runtime_error("306 requires ordered queues");
    host=sycl::malloc_host<uint32_t>(size_t(10)*cap*64,q);
    backup=sycl::malloc_device<uint32_t>(size_t(10)*F*64,q);
    pages=sycl::malloc_host<int32_t>(64,q);
    rec=sycl::malloc_host<int32_t>(4*528,q);
    if(!host||!backup||!pages||!rec)throw std::bad_alloc();
    std::fill_n(rec,4*528,-1);
  }
  ~Archive(){if(host)sycl::free(host,context);if(backup)sycl::free(backup,context);if(pages)sycl::free(pages,context);if(rec)sycl::free(rec,context);}
};
struct State{
  Overlay306 swap;
  int cap,F,R;
  bool identity;
  uint64_t trials=0,real=0,stale=0,insuff=0,pagesUsed=0;
  std::unique_ptr<Archive> a[2];
  State(int m,int f,int r,bool same):cap(m),F(f),R(r),identity(same){
    swap=reinterpret_cast<Overlay306>(dlsym(RTLD_DEFAULT,"q4_swap306"));
    if(!swap||cap<8192||cap>262144||F<64||F>1024||F%64||R!=2560)
      throw std::runtime_error("306 parameters");
    std::fprintf(stderr,"Q4_FAR306 cap=%d ring=%d far=%d identity=%d\n",cap,R,F,int(identity));
  }
  ~State(){
    std::fprintf(stderr,"Q4_FAR_END306 trials=%llu placed=%llu pages=%llu stale=%llu insufficient=%llu\n",
     (unsigned long long)trials,(unsigned long long)real,(unsigned long long)pagesUsed,(unsigned long long)stale,(unsigned long long)insuff);
    for(int i=0;i<2;++i)if(a[i])std::fprintf(stderr,"Q4_FAR_CARD306 c=%d rows=%llu holes=%llu\n",i,
     (unsigned long long)a[i]->rows,(unsigned long long)a[i]->holes);
  }
  void init(int c,sycl::queue&q){
    a[c]=std::make_unique<Archive>(q);a[c]->alloc(q,cap,F);
  }
  void append(int c,sycl::queue&q,const Ring306&ring,int p,int n){
    auto &x=*a[c];
    if(p==0)x.extent=0;
    if(p!=x.extent||n<1||n>R||p+n>cap){x.extent=-1;x.holes++;return;}
    // These copies follow ordinary prefill work on its in-order device queue.
    const int begin=p%R,len=std::min(n,R-begin);
    for(int i=0;i<10;i++){
      auto *dst=x.host+(size_t(i)*cap+p)*64;
      q.memcpy(dst,ring.plane[i]+begin*64,size_t(len)*256);
      if(n>len)q.memcpy(dst+len*64,ring.plane[i],size_t(n-len)*256);
    }
    x.rows+=n;x.extent=p+n;
  }
  void record(sycl::queue&q,int ord,const int32_t*pos,const int32_t*sel,const int32_t*num){
    // Record only the known root. Positions and row count must match on all
    // scoring layers before even considering any token in the retrieval plan.
    if(ord<3||ord>=7)return;
    int32_t *p=a[0]->rec+(ord-3)*528;
    q.memcpy(p,sel,512*4);
    q.memcpy(p+512,num,4);
    q.memcpy(p+513,pos,4);
  }
  bool plan(int pos){
    int n=a[0]->extent;
    if(n<8192||pos<=n||n!=a[1]->extent||pos+1>=cap)return false;
    trials++;
    const int boundary=pos-2047;
    const int np=std::min(boundary,n)/64;
    std::array<int,4096> count{};std::array<unsigned,4096> layers{};
    std::vector<int> ids;ids.reserve(1024);
    const int latest=a[0]->rec[513];
    for(int l=0;l<4;++l){
      const int* row=a[0]->rec+l*528;
      if(row[512]!=512||row[513]!=latest||latest<n||latest>=pos||latest<pos-8){stale++;return false;}
      for(int j=0;j<512;j++){
        int u=row[j];
        if(u<0||u>=(latest+1)/4||(j&&row[j-1]>=u))throw std::runtime_error("306 source selection out of range");
        int i=u/16;
        if(i<np){
          if(!count[i]++)ids.push_back(i);
          layers[i]|=1u<<l;
        }
      }
    }
    const int need=F/64;
    if(int(ids.size())<need||(identity&&boundary+F>n)){insuff++;return false;}
    auto score=[&](int i){return count[i]+3*__builtin_popcount(layers[i]);};
    std::partial_sort(ids.begin(),ids.begin()+need,ids.end(),[&](int x,int y){
      int ax=score(x),ay=score(y);return ax!=ay?ax>ay:x>y;});
    std::sort(ids.begin(),ids.begin()+need);
    for(int j=0;j<need;j++){
      int u=identity?boundary+j*64:ids[j]*64;
      if(u<0||u+64>n||(!identity&&u+64>boundary))throw std::runtime_error("306 invalid archive access");
      for(auto&x:a)x->pages[j]=u;
    }
    if(real<4)std::fprintf(stderr,"Q4_FAR_SAMPLE306 start=%d first=%d last=%d pages=%d\n",pos,a[0]->pages[0],a[0]->pages[need-1],need);
    pagesUsed+=need;real++;
    return true;
  }
  void overlay(sycl::queue&q,int c,const Ring306&r,int pos,bool put){
    auto &x=*a[c];
    // The 2048-token causal window includes the anchor, hence 2047 context rows.
    swap(&q,r,x.host,x.backup,x.pages,cap,R,F,pos+1,x.extent,put);
  }
};
inline std::unique_ptr<State> history;
}
