      // Diagnostic-only reference input for a separate offline proposal model.
      // TP2, slot 0, ≤ 2048 prefix rows, decoded synthetic benchmarks only.
      static const bool spine_probe=util::env_flag("S842_SP_CAPTURE");
      if(spine_probe && c==0) {
        if(ns!=1 || nc_!=2 || segs[0].slot!=0 || cfg_.layers!=40 ||
            cfg_.hidden!=2048 || qs_.shape_of(0).kv!=k::QsaKv::i8v4 ||
            qs_.shape_of(0).hkv()!=1 || qs_.shape_of(0).kv_ways()!=1 ||
            k::kQsaV4Scales!=8 || k::kQsaPage!=64)
          throw std::logic_error("SP capture geometry");
        struct HistSP {
          int last=-1,front=0,count=0,record=0,idx=0;
          uint16_t prev[8][8][2048]={};
          uint16_t aux[6][2048]={};
          uint16_t tail[2][3][2048]={};
          std::FILE *stream=nullptr;
          bool ready=false;
        };
        static HistSP z;
        static const std::string name=[](){
          const char *t=std::getenv("S842_PRIVATE_TAG");
          const std::string key=t?t:"";
          if(key.empty()||key.size()>60||key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)
            throw std::invalid_argument("SP capture needs a diagnostic ID");
          return "logs/"+key;
        }();
        if(!z.ready) {
          if(auto *m=std::fopen((name+".ready").c_str(),"rb")){std::fclose(m);z.ready=true;}
        }
        if(z.ready) {
          constexpr int H=2048;
          const int pos=seg_words_[k::kSegPos],a=seg_words_[k::kSegAccept];
          if(pos<0 || pos>cap_ || a<0 || a>8)throw std::runtime_error("SP record outside request");
          if(rows!=8 || a==0 || z.last<0 || z.last+a!=pos){
            z.count=0;z.front=pos;z.idx=0;
          }else{
            auto mask=k::rec_word(seg_words_,k::kSegPath,k::kSegPathHi);
            for(int i=0;i<a;i++){
              const int r=k::path_row(mask,i);
              if(r<0||r>=8)throw std::runtime_error("SP invalid path");
              for(int j=0;j<6;j++)std::memcpy(z.aux[j],z.prev[j][r],2*H);
              for(int l=0;l<2;l++){
                std::memmove(z.tail[l][0],z.tail[l][1],4*H);
                std::memcpy(z.tail[l][2],z.prev[6+l][r],2*H);
              }
              z.count++;
            }
            z.idx++;
          }
          z.last=rows==8?pos:-1;
          static const int stride=[](){const char*p=std::getenv("S842_SP_STRIDE");return p?std::clamp(std::atoi(p),1,1024):12;}();
          static const int maxframes=[](){const char*p=std::getenv("S842_SP_LIMIT");return p?std::clamp(std::atoi(p),1,256):48;}();
          if(rows==8 && z.count>=3 && pos<=2048 && z.idx%stride==0 && z.record<maxframes) {
            if(!z.stream)z.stream=std::fopen((name+".spine").c_str(),"wbx");
            if(!z.stream)throw std::runtime_error("SP output open failed");
            auto put=[&](const void*p,size_t len){
              if(std::fwrite(p,1,len,z.stream)!=len)throw std::runtime_error("SP write error");
            };
            int32_t rec[8]={0x31505357,z.record,z.front,pos,segs[0].tokens[0],z.idx,a,2};
            put(rec,sizeof(rec));put(z.aux,sizeof(z.aux));put(z.tail,sizeof(z.tail));
            for(int rank=0;rank<2;++rank) {
              auto& qq=fab_.compute(rank);
              const auto& KK=*cards_[rank];
              std::vector<int32_t> page((pos+63)/64);
              qq.memcpy(page.data(),kv_table_[rank],page.size()*4).wait_and_throw();
              std::vector<uint8_t> data((2<<20)+size_t(pos)*404*5);
              uint8_t* out=data.data();
              auto add=[&](const void *src,size_t bytes) {
                if(!src || bytes>size_t(data.data()+data.size()-out))throw std::runtime_error("SP staging bounds");
                qq.memcpy(out,src,bytes).wait_and_throw();out+=bytes;
              };
              for(int l : {34,38}){
                const auto& g=KK.gst[l];
                if(g.slot_S!=16*128*128)throw std::runtime_error("SP GDN shape");
                add(g.S,4*g.slot_S);
              }
              for(int l : {23,27,31,35,39}) {
                const auto& kv=KK.qc[l];
                int left=pos;
                for(int n:page){
                  if(n<0 || n>=kv.slot_pages || n>=kvp_.limit())throw std::runtime_error("SP physical page index");
                  const size_t start=size_t(n)*64,rows_now=static_cast<size_t>(std::min(64,left));
                  add(kv.k+start*256,rows_now*256);
                  add(kv.ks+start,rows_now*4);
                  add(kv.v+start*128,rows_now*128);
                  add(kv.vs+start*4,rows_now*16);
                  left-=static_cast<int>(rows_now);
                }
              }
              qq.wait_and_throw();
              if(out!=data.data()+data.size())throw std::runtime_error("incomplete SP frame");
              put(data.data(),data.size());
            }
            std::fflush(z.stream);
            std::fprintf(stderr,"S842_SP_CAPTURE index=%d pos=%d start=%d step=%d\n",z.record,pos,z.front,z.idx);
            ++z.record;
          }
          if(rows==8 && pos<=2048 && z.record<maxframes) {
            fab_.compute(0).memcpy(z.prev[0],head_->card(0).out,8*H*2).wait_and_throw();
            const int lids[7]={20,24,28,32,36,34,38};
            for(int j=0;j<7;++j)std::memcpy(z.prev[j+1],raw.data()+size_t(lids[j])*4*8*words,8*H*2);
          }
        }
      }