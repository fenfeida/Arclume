  // Detect nonfinite BF16 elements and cross-adapter disagreements in the
  // merged TP2 projection before using it for draft K/V. The full independent
  // CPU comparison (S842_DF_CHECK) is separate and is much more expensive.
  static const bool guard842=[](){
    const char *p=std::getenv("S842_DF_GUARD");
    return p?std::atoi(p)!=0:true;
  }();
  if(guard842 && cards_.size()==2 && lend.size()==2) {
    const size_t words842=static_cast<size_t>(m)*H/2;
    auto *status842=reinterpret_cast<uint32_t*>(host_+kGuardOffset842);
    for(size_t c=0;c<2;++c) {
      auto *src=reinterpret_cast<const uint32_t*>(lend[c].t);
      auto *dst=status842+kGuardPitch842*c;
      fab_.compute(c).parallel_for<ProjectionGuard842>(
          sycl::nd_range<1>(kGuardPitch842,128),[=](sycl::nd_item<1> it){
        const size_t i=it.get_global_id(0);
        uint32_t h=2166136261u;
        bool valid=true;
        for(size_t j=i;j<words842;j+=kGuardPitch842) {
          const uint32_t x=src[j];
          valid&=(x&0x7f800000u)!=0x7f800000u && (x&0x7f80u)!=0x7f80u;
          h=(h^x)*16777619u;
        }
        dst[i]=valid?(h?h:1u):0u;
      });
    }
    fence842();
    for(size_t i=0;i<kGuardPitch842;++i) {
      if(!status842[i]||!status842[kGuardPitch842+i]||status842[i]!=status842[kGuardPitch842+i]){
        std::fprintf(stderr,"S842 projection guard failed pos=%lld m=%d index=%zu left=%08x right=%08x\n",
            static_cast<long long>(pos0),m,i,status842[i],status842[i+kGuardPitch842]);
        throw std::runtime_error("S842 projection guard failed");
      }
    }
  }