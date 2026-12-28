// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

}
}
#include <cstdio>
#include <vector>
#include <chrono>
#include <sycl/ext/oneapi/experimental/graph.hpp>
using namespace xenithium::kernels;
namespace sx=sycl::ext::oneapi::experimental;
using namespace std::chrono;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  unsigned seed=923951;auto rd=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  constexpr int cap=262144,N=cap/64,R=2560,BS=cap/4;
  std::vector<void*> refs;
  auto dev=[&](size_t bytes){void*p=sycl::aligned_alloc_device(4096,bytes,q);if(!p)throw std::bad_alloc();refs.push_back(p);return p;};
  auto up=[&](auto&v){auto p=dev(v.size()*sizeof(v[0]));q.memcpy(p,v.data(),v.size()*sizeof(v[0])).wait_and_throw();return (decltype(v.data()))p;};
  auto gen=[&](size_t n){std::vector<qsa_bf16> x(n);for(auto&v:x)v=qsa_bf16(std::ldexp(float(int(rd()%1025)-512),int(rd()%15)-15));return up(x);};
  std::vector<int> idx(N*2);
  for(int i=0;i<N;i++){idx[i]=(i*73+613)%N;idx[i+N]=(i*917+731)%N;}
  QsaCache c;c.pages=up(idx);c.max_tokens=cap;c.slot_pages=N;c.kc=gen(size_t(BS)*128);
  auto iq=gen(size_t(R+4)*512);
  auto scores=(uint32_t*)dev((size_t(64)*BS+1024)*4);
  auto rec=(int32_t*)dev((R/4)*kSegRec*4);
  std::vector<int32_t> words(R/4*kSegRec);
  auto part=(qsa_bf16*)dev((size_t(BS)*128+size_t(R)*512+8192)*2);
  Packed295 z{part+2048,part+2048+BS*128};
  size_t checked=0,cases=0;
  auto go=[&](int last,int m,int slot,bool timed){
    int p=last-m;
    if(p<0||m>R||m<64||last>cap)throw std::runtime_error("bound");
    int keys=last/4;
    int stride=(keys+15)&~15;
    for(int i=0;i<R/4;i++){words[i*kSegRec+kSegPos]=p+i*4;words[i*kSegRec+kSegSlot]=slot;}
    q.memcpy(rec,words.data(),words.size()*4).wait_and_throw();
    const SegW first{rec,kSegRec,0};
    auto pack=[&](){reformat295(q,c,first,iq,m,keys,z);};
    auto run=[&](int v,int b){
      const SegW step{rec+b/4*kSegRec,kSegRec,0};QsaScratch sc;sc.iq=iq+b*512;sc.score=scores+512;
      const int n=(p+b+64)/4;
      if(v==0){score290<false,4>(q,64,c,step,n,sc,stride);return;}
      if(v==1){batch295<4,8>(q,z,b,p+b,n,stride,sc.score);return;}
      if(v==2){batch295<8,8>(q,z,b,p+b,n,stride,sc.score);return;}
      if(v==3){batch295<4,16>(q,z,b,p+b,n,stride,sc.score);return;}
      if(v==4){batch295<8,16>(q,z,b,p+b,n,stride,sc.score);return;}
      throw std::runtime_error("v");
    };
    const int nout=64*stride+1024;
    constexpr uint32_t magic=0xfeedf00d;
    std::vector<uint32_t> a(nout),test(nout);
    const int tail=m-64; std::vector<int> offsets{0,tail/2/4*4,tail};
    q.memset(part,0x8a,(size_t(BS)*128+size_t(R)*512+8192)*2);
    pack();q.wait_and_throw();
    for(int b:offsets) {
      if(b&1) --b;
      if(b%4)b-=b%4;
      for(int v=0;v<=4;v++){
        auto& out=v?test:a;
        for(int trial=0;trial<(v?2:1);trial++){
          q.fill(scores,magic,size_t(nout));run(v,b);
          q.memcpy(out.data(),scores,nout*4).wait_and_throw();
          for(int i=0;i<nout;i++){
            bool expect=i>=512&&i<nout-512;
            if(expect){
              int row=(i-512)/stride,blk=(i-512)%stride;
              expect=(blk&~7)<(p+b+4*(row/4+1))/4;
            }
            if((v&&out[i]!=a[i])||(expect?((out[i]&0x7f800000u)==0x7f800000u||out[i]==magic):out[i]!=magic)){
              printf("diff p=%d m=%d b=%d v=%d t=%d i=%d %08x vs %08x\n",p,m,b,v,trial,i,out[i],a[i]);throw std::runtime_error("wrong");
            }
          }
          if(v){checked+=nout;cases++;}
        }
      }
    }
    std::vector<uint8_t>g(4096);
    for(auto ptr:{part,part+2048+BS*128+R*512}){
      q.memcpy(g.data(),ptr,4096).wait_and_throw();
      if(std::any_of(g.begin(),g.end(),[](uint8_t x){return x!=0x8a;}))throw std::runtime_error("guard");
    }
    if(!timed)return;
    const int k=m/128;
    auto graph=[&](int v){
      sx::command_graph cg(q.get_context(),q.get_device());cg.begin_recording(q);
      if(v)pack();
      for(int i=0;i<k;i++)run(v,(i+k)*64);
      cg.end_recording();return cg.finalize();
    };
    using G=decltype(graph(0));std::vector<G> gs;
    for(int v=0;v<=4;v++)gs.emplace_back(graph(v));
    std::vector<double>ts[5];
    for(int rep=0;rep<10;rep++)for(int j=0;j<5;j++){
      int v=rep&1?4-j:j;
      auto t=steady_clock::now();q.ext_oneapi_graph(gs[v]).wait_and_throw();
      if(rep>=2)ts[v].push_back(duration<double,std::micro>(steady_clock::now()-t).count()/k);
    }
    printf("p=%d m=%d groups=%d",p,m,k);
    for(int i=0;i<5;i++){auto &v=ts[i];std::sort(v.begin(),v.end());printf(" v%d=%.3f",i,(v[3]+v[4])/2);}puts("");fflush(stdout);
  };
  for(int last:{8192,32768,65536,131072,262144})go(last,2560,0,true);
  for(int last:{4097,12277,32821,65519,132067,262143})for(int m:{64,255,783,1280,2559})go(last,m,1,false);
  for(auto p:refs)sycl::free(p,q);
  printf("QSCORE_OK cases=%zu words=%zu diff=0 nf=0\n",cases,checked);
  return 0;
}catch(std::exception&e){fprintf(stderr,"ex: %s\n",e.what());return 1;}
