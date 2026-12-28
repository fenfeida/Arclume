// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <cstdio>
#include <chrono>
#include <array>
namespace k=xenithium::kernels;
using bf=k::df_bf16;
namespace sx=sycl::ext::oneapi::experimental;
using namespace std::chrono;
int main()try{
  setenv("XEN_DG2_DFLASH","1",1);
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  constexpr int MODES=0,Q=64,D=128,NC=65,CAP=2176,H=Q*D,P=NC*Q*(D+2),A=512;
  constexpr std::array<int,MODES> layout={0,0,1,2,0,0,0,0,0,0,2,2,2,2,2,2,1,2};
  unsigned seed=77304621;
  auto rand=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  std::vector<void*> all;
  auto alloc=[&]<class T>(size_t n){auto p=sycl::aligned_alloc_device<T>(4096,n,q);if(!p)throw std::bad_alloc();all.push_back(p);return p;};
  auto bfmem=[&](size_t n,float factor){
    auto p=alloc.template operator()<bf>(n);
    std::vector<bf> v(n);for(auto &x:v)x=bf((int(rand()%16385)-8192)*factor);
    q.memcpy(p,v.data(),n*2).wait_and_throw();return p;
  };
  auto qb=bfmem(H,1.f/4096),kb=bfmem(8*D,1.f/4096),vb=bfmem(8*D,1.f/1024);
  k::DfRing ring{bfmem(2*D*CAP,1.f/4096),bfmem(2*D*CAP,1.f/1024),CAP,1};
  auto storage=alloc.template operator()<float>(P+2*A);
  auto tmp=alloc.template operator()<bf>(H+2*A);
  auto part=storage+A;
  auto out=tmp+A;
  auto rec=alloc.template operator()<int32_t>(64);
  auto call=[&](int j,bool causal)->sycl::event {
    switch(j){
    case 0:return k::df_attn(q,8,8,rec,8,1,qb,kb,vb,ring,2048,part,out,causal);
    //CALLS
    }
    throw std::invalid_argument("unknown");
  };
  constexpr int iters=24;
  auto record=[&](int j,bool causal){
    sx::command_graph g(q.get_context(),q.get_device());
    g.begin_recording(q);
    for(int i=0;i<iters;i++)call(j,causal);
    g.end_recording();return g.finalize();
  };
  std::array<size_t,MODES> diff{},pdiff{},nf{};
  std::array<uint32_t,64> hrec{};
  auto context=[&](int pos){
    hrec[k::kDfRecSlot]=(pos&1);
    hrec[k::kDfRecStart]=pos;
    q.memcpy(rec,hrec.data(),hrec.size()*4).wait_and_throw();
  };
  size_t contexts=0;
  std::vector<bf> result(H+2*A),gold;
  std::vector<float> parts(P+2*A),ref;
  for(int pos:{0,1,7,23,31,32,33,64,159,255,256,257,511,901,1984,2016,2026,2046,2047,2048,2051,2173,2175,2182,3165,16384,63293,262130}){
    context(pos);
    for(bool causal:{false,true}){
      contexts++;
      for(int j=0;j<MODES;j++){
        q.memset(storage,255,parts.size()*4);q.memset(tmp,255,result.size()*2);
        call(j,causal);
        q.memcpy(result.data(),tmp,result.size()*2);
        bool deep=(pos==0||pos==33||pos==2047||pos==2175||pos==262130);
        if(deep)q.memcpy(parts.data(),storage,parts.size()*4);
        q.wait_and_throw();
        if(j==0){gold=result;if(deep)ref=parts;}
        for(int z=0;z<A;z++)for(auto x:{z,A+H+z}){
          uint16_t v;std::memcpy(&v,&result[x],2);if(v!=65535)return 10;
        }
        for(int x=A;x<A+H;x++){
          if(!std::isfinite(float(result[x])))nf[j]++;
          if(std::memcmp(&result[x],&gold[x],2))diff[j]++;
        }
        if(deep){
          for(int z=0;z<A;z++)for(auto x:{z,A+P+z}){
            uint32_t v;std::memcpy(&v,&parts[x],4);if(v!=0xffffffffu)return 11;
          }
          for(int c=0;c<NC;c++)for(int n=0;n<Q;n++){
            int a=c*Q+n,b=n*NC+c;
            int os=layout[j]?b:a,ms=layout[j]==2?b:a;
            if(std::memcmp(&ref[A+a*D],&parts[A+os*D],D*4))pdiff[j]++;
            if(std::memcmp(&ref[A+Q*NC*D+a*2],&parts[A+Q*NC*D+ms*2],2*4))pdiff[j]++;
          }
        }
      }
    }
  }
  unsigned rejects=0;
  for(int j=0;j<MODES;j++){
    printf("CHECK430 id=%d cases=%zu output=%zu diff=%zu chunks=%zu nonfinite=%zu\n",j,contexts,contexts*H,diff[j],pdiff[j],nf[j]);
    if(nf[j]||pdiff[j]||diff[j])rejects|=1u<<j;
  }
  fflush(stdout);
  if(rejects&1u)return 12;
  for(int pos:{53,467,4079,251876}){
    context(pos);
    std::vector<decltype(record(0,false))> graphs;
    for(int j=0;j<MODES;j++)graphs.emplace_back(record(j,false));
    std::vector<double> timing[MODES];
    for(int i=0;i<40;i++)for(int k=0;k<MODES;k++){
      int j=i%2?k:MODES-1-k;if(rejects&(1u<<j))continue;
      auto start=steady_clock::now();
      q.ext_oneapi_graph(graphs[j]).wait_and_throw();
      if(i>=4)timing[j].push_back(duration<double,std::micro>(steady_clock::now()-start).count()/iters);
    }
    printf("TIME430 pos=%d",pos);
    for(int j=0;j<MODES;j++)if(timing[j].size()){
      auto &pt=timing[j];std::sort(pt.begin(),pt.end());printf(" v%d=%.3f",j,(pt[17]+pt[18])/2);
    }
    puts("");fflush(stdout);
  }
  for(auto p:all)sycl::free(p,q);
  printf("RESULT430 reject=%u\n",rejects);return 0;
}catch(std::exception&e){std::fprintf(stderr,"430 %s\n",e.what());return 9;}
