// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "testgr446.inc"
int main()try{
  Fixture f;
  auto &q=f.q;
  const auto &sh=f.sh;
  constexpr int maxm=180,N=3;
  const int kw=sh.key_w(),vw=sh.val_w(),cc=sh.conv_ch(),vh=sh.vh();
  const size_t n=vw*128, pad=4096;
  k::GdnRowsState st{};
  auto acp=f.alloc<int32_t>(1);
  st.accept=acp;
  k::GdnRowsScratch sc{};
  sc.cv=f.init<float>((maxm+4)*cc,1.f);
  sc.qn=f.init<float>((maxm+4)*kw,.011f);
  sc.kn=f.init<float>((maxm+4)*kw,.146f);
  std::vector<float> gate((maxm+4)*vh*2),seed(n);
  for(size_t i=0;i<gate.size();i++)gate[i]=(i/vh)%2==0?.91f+.089f*f.random():.5f+.49f*f.random();
  for(auto &v:seed)v=f.random()*.4f;
  sc.gate=f.alloc<float>(gate.size());
  q.memcpy(sc.gate,gate.data(),gate.size()*4).wait_and_throw();
  auto buf=f.alloc<uint8_t>(pad*3+n*4+maxm*vw*2);
  st.S=reinterpret_cast<float*>(buf+pad);
  sc.o=reinterpret_cast<bf*>(buf+pad*2+n*4);
  size_t bytes=0,cases=0;
  unsigned bad=0;
  for(auto c:std::vector<std::array<int,4>>{
      {1,0,0,0},{7,6,1,0},{13,0,0,0},{24,0,0,0},{31,38,4,0},{53,0,0,0},{59,0,0,0},
      {60,64,4,1},{64,0,0,2},{68,5,3,1},{69,0,0,2},{125,0,0,2},
      {126,63,4,1},{127,0,0,2},{130,113,3,2},{174,0,0,2},{176,1023,1,2}}){
    const int m=c[0],pos=c[1],ac=c[2],which=c[3],T=m+ac;
    st.pos=pos;
    q.memcpy(acp,&ac,4).wait_and_throw();
    const size_t use=pad*3+n*4+m*vw*2;
    if(m>maxm||ac>4||pos<ac)throw std::runtime_error("bounds");
    auto select=[&]<int mode>(int i)->sycl::event{
      switch(i){
        case 0:return k::launch_row_core<mode>(q,sh,m,pos,st,sc);
        case 1:return k::row447<mode,1>(q,sh,m,pos,st,sc);
        case 2:return k::row447<mode,2>(q,sh,m,pos,st,sc);
        default:throw std::runtime_error("invalid");
      }
    };
    auto run=[&](int i){
      if(which==1)return select.template operator()<1>(i);
      if(which==2)return select.template operator()<2>(i);
      return select.template operator()<0>(i);
    };
    int lead,full;
    k::gdn_scan_split(pos-ac,T,lead,full);
    const int lo=which==2?lead+full*64:0,hi=which==1?lead:T;
    std::vector<uint8_t> ref(use),got(use);
    auto reset=[&](){
      q.memset(buf,255,use).wait_and_throw();
      q.memcpy(st.S,seed.data(),n*4).wait_and_throw();
    };
    for(int i=-1;i<N;i++){
      if(i>=0&&(bad&(1u<<i)))continue;
      reset();
      run(std::max(0,i)).wait_and_throw();
      q.memcpy(got.data(),buf,use).wait_and_throw();
      if(i<0){
        ref=got;
        for(size_t j=0;j<pad;j++)
          if(got[j]!=255||got[pad+n*4+j]!=255||got[use-pad+j]!=255)throw std::runtime_error("invalid pad");
        if((hi<=lo)!=(std::memcmp(got.data()+pad,seed.data(),n*4)==0))throw std::runtime_error("state write");
        for(size_t j=0;j<n;j++){
          float v;std::memcpy(&v,got.data()+pad+j*4,4);
          if(!std::isfinite(v))throw std::runtime_error("state reference");
        }
        for(int j=0;j<m*vw;j++){
          uint16_t val;std::memcpy(&val,got.data()+pad*2+n*4+j*2,2);
          const int t=j/vw+ac;
          if((t>=lo&&t<hi)?(val&0x7f80u)==0x7f80u:val!=0xffffu)throw std::runtime_error("output reference");
        }
        continue;
      }
      cases++;bytes+=use;
      if(!equal_bytes(ref,got,447,i,m))bad|=1u<<i;
    }
    if(hi>lo){reset();f.times<N>(447,m,pos,ac,bad,run);}
  }
  printf("RESULT447 cases=%zu bytes=%zu reject=%u\n",cases,bytes,bad);
  return 0;
}catch(std::exception&e){fprintf(stderr,"fail %s\n",e.what());return 1;}
