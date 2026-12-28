      // Optional per-head state fingerprints, on synthetic prompts only.
      // After an 8-row verification the persistent S and conv window contain
      // the *previously* accepted path, i.e. the prefix before this root.
      static const int gl842=[](){
        const char *s=std::getenv("S842_GDN_TRACE_LAYER");
        return s?std::atoi(s):-1;
      }();
      if(gl842>=0 && ns==1 && nc_==2 && rows==8){
        if(gl842>=cfg_.layers || cfg_.full_attention[gl842] || cfg_.hidden!=2048)
          throw std::runtime_error("S842 invalid GDN layer");
        const auto& st=cards_[c]->gst[gl842];
        if(st.slot_S!=16*128*128 || st.slot_win!=3*4096 || st.slot_ab!=8*32 || st.slot_y!=8*6144)
          throw std::runtime_error("S842 unexpected GDN layout");
        const int p=seg_words_[k::kSegParity]&1;
        const int pos=seg_words_[k::kSegPos];
        std::vector<uint64_t> state(st.slot_S/2),win(st.slot_win/4),ab(st.slot_ab/2),y(st.slot_y/2);
        auto& q=fab_.compute(c);
        q.memcpy(state.data(),st.S,state.size()*8);
        q.memcpy(win.data(),st.win[p],win.size()*8);
        q.memcpy(ab.data(),st.ab[p],ab.size()*8);
        q.memcpy(y.data(),st.y[p],y.size()*8);
        q.wait_and_throw();
        std::string log="S842_GSTATE "+std::to_string(c)+" "+std::to_string(gl842)+" "+std::to_string(pos);
        auto mix=[&](const uint64_t* data,size_t len){
          uint64_t a=0xf2c4f01133145baeULL,b=0;
          for(size_t i=0;i<len;++i){a+=data[i]*(2*i+1);b^=data[i];}
          char item[30];
          std::snprintf(item,sizeof(item)," %016llx",static_cast<unsigned long long>(a^(b>>11)^(b<<53)));
          log+=item;
        };
        for(int h=0;h<16;h++)mix(state.data()+h*8192,8192);
        for(int t=0;t<3;t++)mix(win.data()+t*1024,1024);
        for(int r=0;r<rows;++r){mix(y.data()+r*3072,2048);mix(ab.data()+r*16,16);}
        std::fprintf(stderr,"%s\n",log.c_str());
      }