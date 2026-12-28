// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S304, same ordered exact top-512. WGs of 1024 with 32-lane subgroups.
// (i) A lower bound on the kth key from disjoint lane maxima.
// (ii) 1-2 ballots per lane describe the candidates in their original order.
// (iii) Compact using one scan. Heavy ties take a bounded exact path.
template<int V>class Top304;
template<int V>
sycl::event pick304(sycl::queue&q,int rows,const uint32_t*score,int stride,const int32_t*counts,int bound,int32_t*sel,int32_t*ns){
  constexpr int W=1024,SG=32,CAP=2048,K=512;
  static_assert(topk::kSelItems==W);
  return q.submit([&](sycl::handler&h){
    sycl::local_accessor<uint32_t,1> hist(sycl::range<1>(512),h),keys(sycl::range<1>(CAP),h);
    sycl::local_accessor<int32_t,1> sh(sycl::range<1>(8),h),idx(sycl::range<1>(CAP),h);
    h.parallel_for<Top304<V>>(sycl::nd_range<1>(size_t(W)*rows,W),[=](sycl::nd_item<1>it) [[sycl::reqd_sub_group_size(32)]]{
      const auto grp=it.get_group();
      const auto sg=it.get_sub_group();
      const int li=it.get_local_id(0),r=it.get_group(0);
      const int lane=sg.get_local_linear_id(),si=sg.get_group_linear_id();
      const uint32_t *a=score+size_t(r)*stride;
      const int n=sycl::clamp(counts[r],0,bound);
      int32_t *out=sel+r*K;
      const topk::SelSlm m{&hist[0],&sh[0]};
      auto all=[](int){return true;};auto ident=[](int i){return i;};auto key=[=](int i){return a[i];};
      if(n<=K){
        if(li<n)out[li]=li;
        if(li==0)ns[r]=n;
        return;
      }
      if(n<W||n>65536){
        topk::topk_wg<true>(it,m,n,all,key,ident,K,out,ns+r);return;
      }
      uint32_t vmax=0;
      for(int i=li;i<n;i+=W)vmax=sycl::max(vmax,a[i]);
      uint32_t floor=0,hi=0;
      if constexpr (V==1){
        floor=topk::kth_floor(it,m,vmax,K);
      }else{
        hi=sycl::reduce_over_group(grp,vmax,sycl::maximum<uint32_t>());
        uint32_t lo=sycl::reduce_over_group(grp,vmax,sycl::minimum<uint32_t>());
        floor=lo;
        if(hi!=lo){
          const int shift=sycl::max(0,24-int(sycl::clz(hi-lo)));
          if(li<256)hist[li]=0;
          sycl::group_barrier(grp,sycl::memory_scope::work_group);
          sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::work_group,sycl::access::address_space::local_space>(hist[(vmax-lo)>>shift]).fetch_add(1);
          sycl::group_barrier(grp,sycl::memory_scope::work_group);
          if(si==0)topk::digit_from_top(sg,&hist[0],255,K,&sh[0]);
          sycl::group_barrier(grp,sycl::memory_scope::work_group);
          floor+=uint32_t(sh[0])<<shift;
        }
      }
      const int blocks=(n+W-1)/W;
      const int factor=blocks>32?2:1;
      const int base=si*blocks*SG;
      uint32_t even=0,odd=0;
      for(int t=0;t<blocks;t++){
        int j=base+t*SG+lane;
        uint32_t z;
        auto mask=sycl::ext::oneapi::group_ballot(sg,j<n && a[j]>=floor);
        mask.extract_bits(z);
        if(lane*factor==t)even=z;
        if(factor==2&&lane*2+1==t)odd=z;
      }
      const int cnt=int(sycl::popcount(even)+sycl::popcount(odd));
      int at=sycl::exclusive_scan_over_group(grp,cnt,sycl::plus<int>());
      const int nc=sycl::group_broadcast(grp,at+cnt,W-1);
      if(nc>CAP){
        if constexpr(V!=1){
          if(floor==hi){
            for(int j=0;j<factor;++j){
              uint32_t mm=j?odd:even;
              while(mm&&at<K){
                out[at++]=base+(lane*factor+j)*SG+int(sycl::ctz(mm));mm&=mm-1;
              }
            }
            if(li==0)ns[r]=K;
            return;
          }
        }
        topk::topk_wg<true>(it,m,n,[=](int i){return a[i]>=floor;},key,ident,K,out,ns+r);return;
      }
      for(int j=0;j<factor;++j){
        uint32_t mm=j?odd:even;
        while(mm){
          const int i=base+(lane*factor+j)*SG+int(sycl::ctz(mm));
          idx[at]=i;keys[at]=a[i];at++;mm&=mm-1;
        }
      }
      sycl::group_barrier(grp,sycl::memory_scope::work_group);
      topk::topk_wg(it,m,nc,all,[&](int i){return keys[i];},[&](int i){return idx[i];},K,out,ns+r);
    });
  });
}
