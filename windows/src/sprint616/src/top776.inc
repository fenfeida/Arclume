// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S304, same ordered exact top-512. WGs of 1024 with 32-lane subgroups.
// (i) A lower bound on the kth key from disjoint lane maxima.
// (ii) 1-2 ballots per lane describe the candidates in their original order.
// (iii) Compact using one scan. Heavy ties take a bounded exact path.
template<int V776>class Top776;
template<int V776>
sycl::event pick776(sycl::queue&q,int rows,const uint32_t*score,int stride,const int32_t*counts,int bound,int32_t*sel,int32_t*ns){
  constexpr int W=1024,SG=32,CAP=2048,K=512;
  constexpr int V=3;
  constexpr bool small=V776!=1;
  constexpr int B=V776<=2?256:512,M=V776==4?8:4;
  static_assert(topk::kSelItems==W && (M==4||M==8) && (B==256||B==512));
  return q.submit([&](sycl::handler&h){
    sycl::local_accessor<uint32_t,1> hist(sycl::range<1>(512),h),keys(sycl::range<1>(small?CAP:B*32),h);
    sycl::local_accessor<int32_t,1> sh(sycl::range<1>(8),h),idx(sycl::range<1>(CAP),h);
    h.parallel_for<Top776<V776>>(sycl::nd_range<1>(size_t(W)*rows,W),[=](sycl::nd_item<1>it) [[sycl::reqd_sub_group_size(32)]]{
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
            if(n<=W*M){
        const int Shift=(n<1024?17:16)-(B==512?1:0);
        const int base776=li*M;
        uint32_t value[M],maximum=0;
#pragma unroll
        for(int i=0;i<M;i++){
          value[i]=base776+i<n?a[base776+i]:0u;
          maximum=sycl::max(maximum,value[i]);
        }
        if(li<B)hist[li]=0;
        if(li==0){sh[0]=-1;sh[2]=0;sh[5]=-1;sh[6]=0;}
        maximum=sycl::reduce_over_group(grp,maximum,sycl::maximum<uint32_t>());
        sycl::group_barrier(grp,sycl::memory_scope::work_group);
        // The lowest bin is not counted: missing the Kth entry falls back to S373.
        // All omitted keys are strictly below every counted key.
#pragma unroll
        for(int i=0;i<M;i++){
          int delta=int((maximum-value[i])>>Shift);
          if(base776+i<n && delta<B-1){
            const int bin=B-1-delta;
            const unsigned pos=sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,
              sycl::memory_scope::work_group,sycl::access::address_space::local_space>(hist[bin]).fetch_add(1);
            if constexpr(!small){if(pos<32)keys[bin*32+pos]=value[i];}
          }
        }
        sycl::group_barrier(grp,sycl::memory_scope::work_group);
        if(si==0)topk::digit_from_top(sg,&hist[0],B-1,K,&sh[0]);
        sycl::group_barrier(grp,sycl::memory_scope::work_group);
        const int bin=sh[0];
        if constexpr(small){
          if(bin>0 && !sh[2] && hist[bin]<=32){
#pragma unroll
            for(int j=0;j<M;j++){
              if(base776+j<n && int((maximum-value[j])>>Shift)==B-1-bin){
                const int at=sycl::atomic_ref<int32_t,sycl::memory_order::relaxed,
                  sycl::memory_scope::work_group,sycl::access::address_space::local_space>(sh[6]).fetch_add(1);
                if(at<32)keys[at]=value[j];
              }
            }
          }
          sycl::group_barrier(grp,sycl::memory_scope::work_group);
        }
        if(si==0 && bin>0){
          const int in=int(hist[bin]),wanted=K-sh[1];
          if(sh[2]){
            // The entire bucket fits, so eligibility is value >= its lowest possible key.
            // Use clamped subtraction at the lower endpoint.
            if(lane==0){
              uint32_t dist=(uint32_t(B-bin)<<Shift)-1;
              sh[4]=int(maximum-sycl::min(maximum,dist));
              sh[5]=K;
            }
          }else if(in<=32){
            const uint32_t own=lane<in?keys[(small?0:bin*32)+lane]:0u;
            int above=0,before=0;
#pragma unroll
            for(int j=0;j<32;j++){
              uint32_t other=sycl::group_broadcast(sg,own,j);
              above+=int(j<in && other>own);
              before+=int(j<lane && other==own);
            }
            // The arbitrary arrival order breaks ties in this tiny election ONLY.
            // The final equal-key prefix below is taken in the original row order.
            if(lane<in && above+before==wanted-1){sh[4]=int(own);sh[5]=wanted-above;}
          }
        }
        sycl::group_barrier(grp,sycl::memory_scope::work_group);
        const int eq_keep=sh[5];
        if(eq_keep>=0){
          const uint32_t pivot=uint32_t(sh[4]);
          int totals=0;
#pragma unroll
          for(int i=0;i<M;i++)if(base776+i<n)
             totals+=(int(value[i]==pivot)<<16)+int(value[i]>pivot);
          int at=sycl::exclusive_scan_over_group(grp,totals,sycl::plus<int>());
          int before=at>>16,write=(at&65535)+sycl::min(before,eq_keep);
#pragma unroll
          for(int i=0;i<M;i++){
            bool eq=value[i]==pivot;
            if(base776+i<n && (value[i]>pivot||(eq&&before<eq_keep)))out[write++]=base776+i;
            before+=int(eq);
          }
          if(li==0)ns[r]=K;
          return;
        }
        sycl::group_barrier(grp,sycl::memory_scope::work_group);
      }
if(n<W||n>65536){
        topk::topk_wg<true>(it,m,n,all,key,ident,K,out,ns+r);return;
      }
      uint32_t vmax=0;
      constexpr int U=(V==1||V==3)?4:(V==4?8:1);
      int vi=li;
      for(;vi+W*(U-1)<n;vi+=W*U){
#pragma unroll
        for(int j=0;j<U;j++)vmax=sycl::max(vmax,a[vi+W*j]);
      }
      for(;vi<n;vi+=W)vmax=sycl::max(vmax,a[vi]);
      uint32_t floor=0,hi=0;
      if constexpr (false){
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
      auto pass=[&](int t){
        int j=base+t*SG+lane;
        uint32_t z;
        auto mask=sycl::ext::oneapi::group_ballot(sg,j<n && a[j]>=floor);
        mask.extract_bits(z);
        if(lane*factor==t)even=z;
        if(factor==2&&lane*2+1==t)odd=z;
      };
      int t=0;
      for(;t+U<=blocks;t+=U){
#pragma unroll
        for(int u=0;u<U;u++)pass(t+u);
      }
      for(;t<blocks;t++)pass(t);
      const int cnt=int(sycl::popcount(even)+sycl::popcount(odd));
      int at=sycl::exclusive_scan_over_group(grp,cnt,sycl::plus<int>());
      const int nc=sycl::group_broadcast(grp,at+cnt,W-1);
      if(nc>CAP){
        if constexpr(true){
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
      if constexpr(V>=2){
        // The first pass guarantees at least K keys and bounds their
        // values. Handle groups with at most one candidate per lane here.
        if(nc<=W){
          if(nc<=K){
            if(li<nc)out[li]=idx[li];
            if(!li)ns[r]=nc;
            return;
          }
          const bool valid=li<nc;
          const uint32_t x=valid?keys[li]-floor:0;
          const int dest=valid?idx[li]:0;
          uint32_t prefix=0;
          int need=K;
          int left=hi==floor?0:32-int(sycl::clz(hi-floor));
          int buf=0;
          if(li<512)hist[li]=0;
          sycl::group_barrier(grp,sycl::memory_scope::work_group);
          while(left>0){
            const int width=sycl::min(left,8),shift=left-width;
            const uint32_t mask=(1u<<width)-1u;
            uint32_t*H=&hist[buf*256];
            int32_t*digit=&sh[buf*4];
            if(valid && (left==32||(x>>left)==(prefix>>left)))
              sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::work_group,sycl::access::address_space::local_space>(H[(x>>shift)&mask]).fetch_add(1);
            sycl::group_barrier(grp,sycl::memory_scope::work_group);
            if(si==0)topk::digit_from_top(sg,H,mask,need,digit);
            else if(li<288)hist[(buf^1)*256+(li-32)]=0;
            sycl::group_barrier(grp,sycl::memory_scope::work_group);
            prefix|=uint32_t(digit[0])<<shift;
            need-=digit[1];left=shift;buf^=1;
            if(digit[2]){
              // The complete final bucket fits. Taking all ties at its
              // lower boundary exactly matches the order of the input.
              need=K;break;
            }
          }
          const bool gt=valid&&x>prefix,eq=valid&&x==prefix;
          const int v=sycl::exclusive_scan_over_group(grp,(int(eq)<<16)+int(gt),sycl::plus<int>());
          const int bef=v>>16;
          if(gt||(eq&&bef<need))out[(v&65535)+sycl::min(need,bef)]=dest;
          if(!li)ns[r]=K;
          return;
        }
      }
      topk::topk_wg(it,m,nc,all,[&](int i){return keys[i];},[&](int i){return idx[i];},K,out,ns+r);
    });
  });
}
