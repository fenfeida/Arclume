// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "testgr446.inc"
int main()try{
  Fixture f;
  auto &q=f.q;
  const auto &sh=f.sh;
  constexpr int maxm=512,N=7;
  const int kw=sh.key_w(),cc=sh.conv_ch(),vh=sh.vh(),ld=sh.qkvz_n(),ab=sh.ab_n();
  k::GdnWeights w{};
  w.qkvz.n=ld;
  w.conv=f.init<bf>(cc*4,.8f);
  w.a_log=f.init<bf>(vh,2.f);
  w.dt_bias=f.init<bf>(vh,3.f,-2.f);
  k::GdnRowsState st{};
  st.win_in=f.init<bf>(cc*3,1.2f);
  st.log_y=f.init<float>(4*ld,1.5f);
  st.log_ab=f.init<float>(4*ab,3.5f);
  auto acp=f.alloc<int32_t>(1);
  st.accept=acp;
  k::GdnRowsScratch sc{};
  sc.yq=f.init<float>(maxm*ld,1.85f);
  sc.ab=f.init<float>(maxm*ab,6.f);
  auto own=f.init<float>(maxm*ab*2,26.f);
  constexpr size_t pad=512;
  auto count=[&](size_t t){return t*(cc+kw*2+vh*3)+6*pad;};
  auto buf=f.alloc<float>(count(maxm+4));
  unsigned bad=0;
  size_t cases=0,bytes=0;
  for(auto c:std::vector<std::array<int,4>>{
      {1,0,0,0},{3,5,4,1},{13,12,2,1},{16,-1,3,0},{24,0,0,1},{31,32,1,1},{53,0,0,1},
      {59,63,4,1},{60,68,4,1},{63,3,2,1},{64,0,0,1},{69,0,0,1},{95,123,3,0},
      {127,0,0,1},{174,0,0,1},{191,197,4,1},{255,1025,1,1},{256,1024,0,1},{512,1024,0,1}}){
    const int m=c[0],ac=c[2],t=m+4,T=m+ac;
    st.pos=c[1];
    sc.ab_in=c[3]?own:nullptr;
    sc.ab_ld=c[3]?2*ab:ab;
    q.memcpy(acp,&ac,4).wait_and_throw();
    sc.cv=buf+pad;
    sc.qn=sc.cv+t*cc+pad;
    sc.kn=sc.qn+t*kw+pad;
    sc.gate=sc.kn+t*kw+pad;
    sc.lgate=sc.gate+t*vh*2+pad;
    size_t use=count(t);
    if(sc.lgate+t*vh+pad!=buf+use||m>maxm||ac>4)throw std::runtime_error("bounds");
    auto run=[&](int mode)->sycl::event{
      switch(mode){
        case 0:return k::prep446_ref(q,sh,m,w,st,sc);
        case 1:return k::prep448<1,1,128>(q,sh,m,w,st,sc);
        case 2:return k::prep448<1,1,64>(q,sh,m,w,st,sc);
        case 3:return k::prep448<1,1,32>(q,sh,m,w,st,sc);
        case 4:return k::prep448<1,4,32>(q,sh,m,w,st,sc);
        case 5:return k::prep448<1,4,64>(q,sh,m,w,st,sc);
        case 6:return k::prep448<2,2,32>(q,sh,m,w,st,sc);
        default:throw std::runtime_error("bad id");
      }
    };
    std::vector<float> ref(use),got(use);
    for(int i=-1;i<N;i++){
      if(i>=0&&(bad&(1u<<i)))continue;
      q.memset(buf,255,use*4).wait_and_throw();
      run(std::max(0,i)).wait_and_throw();
      q.memcpy(got.data(),buf,use*4).wait_and_throw();
      if(i<0){
        ref=got;
        const bool lg=st.pos>=0 && k::gdn_scan_max_chunks(m)>0;
        size_t n=0;
        auto span=[&](size_t cnt,bool valid){
          if(n+cnt>use)throw std::runtime_error("overflow");
          for(size_t j=0;j<cnt;j++){
            if(valid){if(!std::isfinite(ref[n]))throw std::runtime_error("invalid reference");}
            else {uint32_t val;std::memcpy(&val,&ref[n],4);if(val!=0xffffffffu)throw std::runtime_error("pad");}
            n++;
          }
        };
        span(pad,false);
        for(int r=0;r<T;r++){span(2*kw,false);span(cc-2*kw,true);}
        span((t-T)*cc+pad,false);
        for(int pitch:{kw,kw,2*vh}){span(T*pitch,true);span((t-T)*pitch+pad,false);}
        span(T*vh,lg);span((t-T)*vh+pad,false);
        if(n!=use)throw std::runtime_error("layout");
        continue;
      }
      cases++;bytes+=use*4;
      if(!equal_bytes(ref,got,448,i,m))bad|=1u<<i;
    }
    if(!ac||m==13||m==255)f.times<N>(448,m,st.pos,ac,bad,run);
  }
  printf("RESULT448 cases=%zu bytes=%zu reject=%u\n",cases,bytes,bad);
  return 0;
}catch(std::exception&e){fprintf(stderr,"fail %s\n",e.what());return 1;}
