// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
  if (arc646::enabled()) {
    auto &bank=arc646::store;
    if(bank.model && bank.model!=this)throw std::logic_error("S646 unexpected second model");
    bank.model=this;
    bank.transfer=[](void *raw,arc646::Image &img,int64_t R,bool save)->bool{
      auto &m=*static_cast<Model*>(raw);
      using Pages=model::KvPages;
      const int pages=Pages::pages_for(R),full=Pages::pages_for(img.upto);
      if(m.nc_!=2 || m.slots()!=1 || m.mtp_ || !m.dflash_ || R<=0 || R>img.upto || img.upto>arc646::max_tokens ||
         R%Pages::kPageTokens || img.upto%Pages::kPageTokens || (save && R!=img.upto) ||
         m.kvp_.held_pages(0)<pages || m.pf_run_slot()==0 || img.pts.empty())
         throw std::logic_error("S646 incompatible state");
      for(auto p:img.pts){
        if(p.id<0 || size_t(p.id)>=m.snaps_.size())throw std::logic_error("S646 snapshot id");
        auto &record=m.snaps_[p.id];
        if(!record.used || record.pos!=p.pos)throw std::logic_error("S646 stale snapshot");
        m.snap_wait(record);
      }
      struct Copy{unsigned char *dev;size_t offset,bytes;};
      std::array<std::vector<Copy>,2> spans;
      std::vector<std::pair<int,int>> runs;
      for(int j=0;j<pages;j++){
        int p=m.kvp_.page(0,j);
        if(p<0)throw std::logic_error("S646 unmapped KV");
        if(runs.empty() || runs.back().first+runs.back().second!=p)runs.emplace_back(p,1);
        else ++runs.back().second;
      }
      size_t moved=0;
      for(int c=0;c<2;c++){
        size_t off=0;
        for(auto [base,unit]:m.spill_page_bufs(c)){
          if(!base || !unit || unit>(arc646::per_card-off)/size_t(full)){
             if(save)return false;
             throw std::logic_error("S646 image layout");
          }
          size_t at=off;
          for(auto [p,n]:runs){
            spans[c].push_back({static_cast<unsigned char*>(base)+size_t(p)*unit,at,size_t(n)*unit});
            at+=size_t(n)*unit;
          }
          if(at-off!=size_t(pages)*unit)throw std::logic_error("S646 incomplete page map");
          moved+=at-off; off+=size_t(full)*unit;
        }
        if(!off || !m.fab_.compute(c).is_in_order())throw std::logic_error("S646 bad transfer queue");
        if(save){try{img.bytes[c].resize(off);}catch(const std::bad_alloc&){return false;}}
        else if(img.bytes[c].size()!=off)throw std::logic_error("S646 image size");
      }
      m.drafter_ctx_flush();
      auto drain=[&](){for(int c=0;c<2;c++)m.fab_.compute(c).wait_and_throw();};
      drain();
      auto fail=[&](){for(int c=0;c<2;c++)try{m.fab_.compute(c).wait();}catch(...){}};
      // Keep all backing arrays live until BOTH queues have drained, also on exception.
      try{
        for(int c=0;c<2;c++){
          auto &q=m.fab_.compute(c);
          for(auto part:spans[c]){
            auto *host=img.bytes[c].data()+part.offset;
            if(save)q.memcpy(host,part.dev,part.bytes);
            else q.memcpy(part.dev,host,part.bytes);
          }
        }
        drain();
      }catch(...){fail();throw;}
      if(!save && std::getenv("Q4_VERIFY646")){
        size_t checked=0;
        for(int c=0;c<2;c++){
          std::vector<unsigned char> test(img.bytes[c].size());
          try{
            for(auto z:spans[c])m.fab_.compute(c).memcpy(test.data()+z.offset,z.dev,z.bytes);
            m.fab_.compute(c).wait_and_throw();
          }catch(...){fail();throw;}
          for(auto z:spans[c]){
            if(std::memcmp(test.data()+z.offset,img.bytes[c].data()+z.offset,z.bytes))throw std::runtime_error("S646 KV comparison");
            checked+=z.bytes;
          }
        }
        std::fprintf(stderr,"Q4_V646 checked=%zu bad=0\n",checked);
      }
      auto &p=arc646::store;
      if(save){++p.writes;p.down+=moved;}else{++p.reads;p.recall+=R;p.up+=moved;}
      return true;
    };
  }
