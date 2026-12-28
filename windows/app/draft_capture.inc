  // Offline calibration only. Capture fixed, synthetic benchmark passes.
  // The prompt and user text never enter this file. It contains token ids
  // and hidden projections, so diagnostics are disabled for the local client.
  static const bool capture842=util::env_flag("S842_TREE_DUMP");
  if(capture842 && ns==1 && tree==7 && rb==8 && cfg_.kind!=DFlashConfig::Kind::dspine){
    if(cfg_.sel_rank!=256 || k::kDfTopK!=16 || k::kTreeRows<8)
      throw std::runtime_error("S842_TREE_DUMP unexpected shape");
    static std::FILE* stream842=[](){
      const char* raw=std::getenv("S842_PRIVATE_TAG");
      const std::string key=raw?raw:"";
      if(key.empty() || key.size()>72 || key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)
        throw std::runtime_error("S842_TREE_DUMP requires a local run tag");
      auto* f=std::fopen(("logs/"+key+".trees").c_str(),"wbx");
      if(!f)throw std::runtime_error("Cannot open S842_TREE_DUMP");
      return f;
    }();
    const auto hp842=read_hp(rb);
    const auto *w=host_+kDraftOff;
    const auto &g=segs[0];
    int32_t block[24]={0x37544644,static_cast<int32_t>(g.start),g.anchor,sw827.narrow?98176:sub_k_,sub_s0_,static_cast<int>(opt_.tree_temp*1000+0.5),w[0],ctx_rows};
    for(int i=0;i<std::min(7,w[0]);++i){
      block[8+i]=w[1+i];block[16+i]=w[1+k::kTreeRows+i];
    }
    if(std::fwrite(block,sizeof(block),1,stream842)!=1 ||
       std::fwrite(host_+kKeysOff,8*16*8,1,stream842)!=1 ||
       std::fwrite(hp842.data(),8*256*4,1,stream842)!=1)
        throw std::runtime_error("S842_TREE_DUMP write error");
  }
