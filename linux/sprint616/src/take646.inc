// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
  arc646::Image incoming646;
  if(arc646::enabled() && use_cache && best.src==-1 && dst==0 && bank646.transfer && TN<=32768){
    if(use646>=0){
      auto it=bank646.prior.begin()+use646;
      incoming646=std::move(*it);
      bank646.prior.erase(it);
    }
    const int64_t L=lcp2(T,dc.hist.data(),dc.hist.size(),{});
    if(dc.pend>0 && dc.pend<=32768 && dc.tier==tier && L>=1537 && !dc.snaps.empty()){
      arc646::Image outgoing;
      for(const auto &p:dc.snaps)if(p.pos>=1536 && p.pos<=arc646::max_tokens && p.pos<L && p.pos<dc.pend &&
           p.pos%256==0 && matches622(dc.pend,dc.pend,p.pos,2560,64)){
        outgoing.pts.push_back({p.pos,p.id});
        if(outgoing.pts.size()>arc646::keep)outgoing.pts.erase(outgoing.pts.begin());
      }
      if(!outgoing.pts.empty()){
        outgoing.upto=outgoing.pts.back().pos;
        outgoing.tier=dc.tier;
        outgoing.n=dc.pend;
        outgoing.prefix.assign(dc.hist.begin(),dc.hist.begin()+outgoing.upto+1);
        if(bank646.prior.size()>=arc646::slots){
          for(auto p:bank646.prior.front().pts)m_.snap_free(p.id);
          bank646.prior.pop_front();
        }
        if(bank646.transfer(bank646.model,outgoing,outgoing.upto,true)){
          for(auto point:outgoing.pts){
            auto found=std::find_if(dc.snaps.begin(),dc.snaps.end(),[&](const auto &snap){return point.id==snap.id && point.pos==snap.pos;});
            if(found==dc.snaps.end() || pc_count_<=0)throw std::logic_error("S646 park ownership");
            dc.snaps.erase(found);
            --pc_count_;
          }
          bank646.prior.push_back(std::move(outgoing));
        }
      }
    }
  }
