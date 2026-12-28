// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
  auto &bank646=arc646::store;
  int use646=-1;
  int64_t take646=0;
  if(arc646::enabled()){
    if(!exact622() || spill_on_ || !kv_shared_ || m_.slots()!=1 || m_.snap_capacity()<11 ||
       m_.kv_page_tokens()!=64 || m_.snap_align()!=64 || busy(0) || !is_free(0) || cfg_.prefix_live ||
       best.src>0 || best.src<-1 || (bank646.owner && bank646.owner!=this))
      throw std::logic_error("S646 unsupported cache layout");
    bank646.owner=this;
    if(use_cache && TN<=32768){
      for(size_t i=0;i<bank646.prior.size();++i){
        const auto &old=bank646.prior[i];
        if(old.tier!=tier)continue;
        const int64_t L=lcp2(T,old.prefix.data(),old.prefix.size(),{});
        for(auto point:old.pts){
          const int64_t R=point.pos;
          if(R>take646 && R>best.R && R<L && R>=cfg_.prefix_min_tokens && R<=need &&
             (TN-R>=64 || R==(TN-1)/2560*2560) && matches622(old.n,TN,R,2560,64)){
            use646=int(i);take646=R;
          }
        }
      }
      if(use646>=0)best=PcCand{}; // reserve a fresh slot exactly like a cold request
    }
  }
