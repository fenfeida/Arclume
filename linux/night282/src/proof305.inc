// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Temporary audit, not a timing mode. The independent calculation uses the
// original IQ order as emitted from prep, plus the unmodified S291 scorer and
// original ordered row selection. Primary output remains the input to attention.
struct Verdict305 {
  uint64_t calls,tree,keys,ids,diff,first;
};
struct Stat305{
  sycl::context ctx;
  Verdict305* h;
  int card;
  Stat305(sycl::queue&q,int c):ctx(q.get_context()),h(sycl::malloc_host<Verdict305>(1,q)),card(c) {
    if(!h)throw std::bad_alloc();
    *h=Verdict305{};
  }
  ~Stat305(){
    std::fprintf(stderr,"Q4_PROOF305 card=%d calls=%llu tree=%llu keys=%llu ids=%llu bad=%llu first=%llu\n",card,
      (unsigned long long)h->calls,(unsigned long long)h->tree,(unsigned long long)h->keys,(unsigned long long)h->ids,
      (unsigned long long)h->diff,(unsigned long long)h->first);
    sycl::free(h,ctx);
  }
};
Verdict305 *proof305(sycl::queue&q,int card){
  static std::mutex lock;
  static std::unique_ptr<Stat305> slots[2];
  std::lock_guard<std::mutex> l(lock);
  if(card<0||card>1)throw std::runtime_error("S305 card");
  if(!slots[card])slots[card]=std::make_unique<Stat305>(q,card);
  return slots[card]->h;
}
class Check305;
class Count305;
void verify305(sycl::queue&q,int stride,int bound,bool packed,const QsaScratch&sc,const QsaScratch&ref,Verdict305*proof){
  constexpr int W=256,NG=128;
  const uint32_t* x=sc.score,*y=ref.score;
  const int *blk=sc.nblk,*a=sc.sel,*an=sc.sel_n,*b=ref.sel,*bn=ref.sel_n;
  // 2x128 words inside the unused part of cand_id ([8,16,512]).
  int *errors=sc.cand_id+8192;
  q.parallel_for<Check305>(sycl::nd_range<1>(NG*W,W),[=](sycl::nd_item<1>it){
    const int r=it.get_group(0)%8;
    const int l=it.get_local_id(0),g=it.get_group(0);
    const int t=(g/8)*W+l;
    const int n=sycl::clamp(blk[r],0,bound),m=sycl::min(512,n);
    int bad=0,first=0x7fffffff;
    if(!t&&(blk[r]!=n||an[r]!=m||bn[r]!=m)){bad++;first=(1<<26)+r;}
    if(t<m&&a[r*512+t]!=b[r*512+t]){bad++;first=(1<<25)+r*512+t;}
    for(int i=t;i<n;i+=W*(NG/8)){
      const int idx=r*stride+i;
      if(x[idx]!=y[idx]||(x[idx]&0x7f800000u)==0x7f800000u){bad++;first=sycl::min(first,idx);}
    }
    bad=sycl::reduce_over_group(it.get_group(),bad,sycl::plus<int>());
    first=sycl::reduce_over_group(it.get_group(),first,sycl::minimum<int>());
    if(!l){errors[g]=bad;errors[NG+g]=first;}
  });
  q.single_task<Count305>([=](){
    Verdict305 v=*proof;
    v.calls++;v.tree+=int(packed);
    for(int i=0;i<8;i++){v.keys+=blk[i];v.ids+=an[i];}
    int first=0x7fffffff;
    for(int i=0;i<NG;i++){v.diff+=errors[i];first=sycl::min(first,errors[NG+i]);}
    if(!v.first&&first<0x7fffffff)v.first=(v.calls<<32)|uint64_t(first);
    *proof=v;
  });
}
