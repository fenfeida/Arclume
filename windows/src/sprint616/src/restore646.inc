// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
  if(use646>=0){
    if(best.src!=-1 || !dc.snaps.empty() || dst!=0 || !bank646.transfer || !bank646.model ||
       incoming646.tier!=tier || !use_cache || !matches622(incoming646.n,TN,take646,2560,64) ||
       take646>=lcp2(T,incoming646.prefix.data(),incoming646.prefix.size(),{}))
      throw std::logic_error("S646 restore invariant");
    if(!bank646.transfer(bank646.model,incoming646,take646,false))throw std::runtime_error("S646 image restore");
    int chosen=-1;
    for(auto p:incoming646.pts){
      if(p.pos==take646)chosen=p.id;
      if(p.pos<=take646){
        dc.snaps.push_back({p.pos,p.id,false});
        ++pc_count_;
      }else m_.snap_free(p.id);
    }
    if(chosen<0)throw std::logic_error("S646 missing snapshot");
    m_.snap_restore(dst,chosen);
    start=take646;
    if(std::getenv("Q4_VERIFY646"))std::fprintf(stderr,"Q4_REUSE646 pos=%lld n=%lld\n",(long long)take646,(long long)TN);
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.prefix_restores;
  }
