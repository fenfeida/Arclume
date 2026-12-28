  // Read only existing route records at a completed verification boundary.
  // Emit token-to-slot masks only. Never serialize token IDs or pointers.
  if (rows==8 && ns==1 && util::env_flag("S842_ROUTE_SHAPES")) {
    if(nc_!=2 || cfg_.layers!=40 || cfg_.topk!=8 || !std::getenv("S842_PRIVATE_TAG"))
      throw std::runtime_error("S842 route shapes require a tagged TP2 diagnostic");
    static int measured842=0;
    if(measured842<512) {
      std::vector<k::MoeRoute> a(cfg_.layers),b(cfg_.layers);
      fab_.compute(0).memcpy(a.data(),cards_[0]->msc.route,a.size()*sizeof(k::MoeRoute));
      fab_.compute(1).memcpy(b.data(),cards_[1]->msc.route,b.size()*sizeof(k::MoeRoute));
      fab_.compute(0).wait_and_throw();fab_.compute(1).wait_and_throw();
      std::string line="S842_ROUTES "+std::to_string(measured842++);
      constexpr char hex[]="0123456789abcdef";
      for(int l=0;l<cfg_.layers;++l){
        auto &p=a[l],&other=b[l];
        if(p.count<8 || p.count>64 || p.count!=other.count)
          throw std::runtime_error("S842 route count");
        line.push_back(' ');
        int used[8]{};
        for(int u=0;u<p.count;++u) {
          uint32_t mask=p.mask[u];
          if(!mask||mask>=256||mask!=other.mask[u]||p.expert[u]!=other.expert[u])
            throw std::runtime_error("S842 route identity");
          for(int r=0;r<8;++r)if(mask&(1u<<r)){
            if(used[r]>=8||p.row_slot[8+u][r]!=used[r]||other.row_slot[8+u][r]!=used[r])
              throw std::runtime_error("S842 route order");
            ++used[r];
          }
          line.push_back(hex[mask>>4]);line.push_back(hex[mask&15]);
        }
        for(int n:used)if(n!=8)throw std::runtime_error("S842 routing coverage");
      }
      std::fprintf(stderr,"%s\n",line.c_str());
    }
  }