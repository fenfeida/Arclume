  // Optional readback after the normal pass fence. Hash only rows in the
  // sliding window, in chronological order. Unwritten / old slots differ
  // legitimately across requests. No extra commands on the fast path.
  static const int trace842=[](){
    const char* s=std::getenv("S842_DRAFT_TRACE");
    return s?std::max(0,std::atoi(s)):0;
  }();
  static thread_local int calls842=0;
  if (trace842 && ns==1 && rb>0) {
    if (!ctx_rows)calls842=0;
    const auto& g=segs[0];
    const int step842=calls842++;
    if (!step842 || (trace842>1 && step842%trace842==0)) {
      const int start=static_cast<int>(g.start);
      const int begin=std::max(0,start-cfg_.window);
      const size_t per_row=static_cast<size_t>(hkv_)*k::kDfDim;
      for(size_t c=0;c<C;++c) {
        std::vector<uint16_t> words(ring_slot_bytes(static_cast<int>(c))/2);
        auto& q=fab_.compute(c);
        ring_copy(static_cast<int>(c),q,g.slot,words.data(),true);
        q.wait_and_throw();
        std::string parts;
        size_t bad=0,zero=0,mag=0;
        for(size_t l=0;l<cards_[c].layers.size()*2;++l) {
          uint64_t hash=14695981039346656037ull;
          for(int pos=begin;pos<start;++pos) {
            const auto* p=words.data()+(l*ring_+pos%ring_)*per_row;
            for(size_t i=0;i<per_row;++i) {
              const unsigned v=p[i];
              hash=(hash^v)*1099511628211ull;
              bad+=((v&0x7f80)==0x7f80);
              zero+=((v&0x7fff)==0);
              mag=std::max(mag,static_cast<size_t>(v&0x7fff));
            }
          }
          char hex[24];std::snprintf(hex,sizeof(hex)," %016llx",static_cast<unsigned long long>(hash));parts+=hex;
        }
        std::fprintf(stderr,"S842_RING i=%d start=%d rank=%d ctx=%d bad=%zu zero=%zu max=%zu%s\n",step842,start,static_cast<int>(c),ctx_rows,bad,zero,mag,parts.c_str());
      }
    }
    if(step842<4 || step842%32==0) {
      std::string seq;
      for(auto id:out[0])seq+=" "+std::to_string(id);
      std::fprintf(stderr,"S842_DRAFT i=%d start=%lld anchor=%d narrow=%d%s\n",step842,static_cast<long long>(g.start),g.anchor,int(sw827.narrow),seq.c_str());
    }
  }
