  // Diagnostics limited to DFlash prefill. No waits on the normal path.
  const auto flag842=[](const char* name){const char* v=std::getenv(name);return v?std::atoi(v):0;};
  static const int f842=flag842("S842_DF_FENCE");
  static const int trace842=flag842("S842_DF_CHECK");
  static const int host842=flag842("S842_DF_SUM");
  const auto fence842=[&](){
    for(size_t c=0;c<cards_.size();++c)fab_.compute(c).khr_flush();
    for(size_t c=0;c<cards_.size();++c)fab_.compute(c).wait_and_throw();
  };
  const auto check842=[&](bool write) {
    if(cards_.size()!=2||lend.size()!=2||!lend[0].split||!lend[1].split||H!=2048)
      throw std::runtime_error("S842 draft check requires split TP2");
    const bool as_bf16=lend[0].split->bf16;
    const size_t n=static_cast<size_t>(m)*H;
    std::vector<float> part[2];
    std::vector<uint16_t> dst[2];
    std::vector<uint16_t> feat[2];
    for(size_t c=0;c<2;++c){
      auto& q=fab_.compute(c);
      part[c].resize(n);dst[c].resize(n);
      q.memcpy(part[c].data(),lend[c].part,n*4);
      if(!write)q.memcpy(dst[c].data(),lend[c].t,n*2);
      if(trace842){
        feat[c].resize(static_cast<size_t>(m)*fcols_);
        q.memcpy(feat[c].data(),cards_[c].feat_pf+static_cast<size_t>(row0)*fcols_,feat[c].size()*2);
      }
    }
    fence842();
    if(trace842)for(size_t c=0;c<2;++c) {
      uint64_t input=14695981039346656037ull,proj=input,sum=input;
      size_t invalid=0,nan=0,zero=0,first=feat[c].size(),last=0;
      for(size_t i=0;i<feat[c].size();++i){
        const auto bits=feat[c][i];
        input=(input^bits)*1099511628211ull;
        if((bits&0x7f80)==0x7f80){
          ++invalid;
          first=std::min(first,i);last=i;
        }
        zero+=(bits&0x7fff)==0;
      }
      for(size_t i=0;i<n;++i){
        uint32_t v;std::memcpy(&v,&part[c][i],4);
        proj=(proj^v)*1099511628211ull;
        nan+=(v&0x7f800000u)==0x7f800000u;
        if(!write)sum=(sum^dst[c][i])*1099511628211ull;
      }
      std::fprintf(stderr,"S842_FC pos=%lld m=%d rank=%zu input=%016llx proj=%016llx sum=%016llx zero=%zu f_invalid=%zu first=%zu last=%zu p_invalid=%zu\n",
        static_cast<long long>(pos0),m,c,input,proj,sum,zero,invalid,first/fcols_,last/fcols_,nan);
    }
    const auto rnd=[](float x){
      uint32_t u;std::memcpy(&u,&x,4);
      return static_cast<uint16_t>((u+0x7fffu+((u>>16)&1u))>>16);
    };
    const auto widen=[](uint16_t b){
      uint32_t u=uint32_t(b)<<16;
      float f;std::memcpy(&f,&u,4);return f;
    };
    size_t mism[2]{},unequal=0,invalid=0;
    for(size_t i=0;i<n;++i){
      const auto x=part[0][i],y=part[1][i];
      const uint16_t want=as_bf16?rnd(widen(rnd(x))+widen(rnd(y))):rnd(x+y);
      invalid+=(want&0x7f80)==0x7f80;
      if(write)dst[0][i]=want;
      else{mism[0]+=want!=dst[0][i];mism[1]+=want!=dst[1][i];unequal+=dst[0][i]!=dst[1][i];}
    }
    if(trace842)std::fprintf(stderr,"S842_FC_SUM m=%d b16=%d host=%d invalid=%zu mism0=%zu mism1=%zu unequal=%zu\n",
      m,int(as_bf16),int(write),invalid,mism[0],mism[1],unequal);
    if(write){
      if(invalid)throw std::runtime_error("nonfinite DFlash prefill projection");
      for(int c=0;c<2;++c)fab_.compute(c).memcpy(lend[c].t,dst[0].data(),n*2);
      fence842();
    }
  };
  if(f842&1)fence842();
