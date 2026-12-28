// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// The exact production tile kernel is the oracle. Paged cache, both chain and tree,
// compressed and uncompressed tails, top512 and all-block selection.
}}
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <array>
#include <cstring>
#include <chrono>
#include <numeric>
namespace k=xenithium::kernels;
namespace sx=sycl::ext::oneapi::experimental;
using bf=k::qsa_bf16;
using namespace std::chrono;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  constexpr int M=8,G=8,D=256,NC=33,A=256,H=M*G*D,P=M*NC*G*(D+16),MODES=0,T=8,S=8192;
  static_assert(k::kQsaTopBlocks==512&&k::kQsaCompress==4&&k::kQsaV4Scales==8&&k::kQsaPage==64);
  k::QsaShape shape{2048,16,2,2,0,1e-6f,k::QsaKv::i8v4};
  std::vector<void*> all;
  auto dev=[&]<class T_>(size_t n){auto p=sycl::aligned_alloc_device<T_>(4096,n,q);if(!p)throw std::bad_alloc();all.push_back(p);return p;};
  auto dest=dev.template operator()<float>((P+2*A)*T);
  auto sel=dev.template operator()<int32_t>(M*512),sn=dev.template operator()<int32_t>(M);
  auto rec=dev.template operator()<int32_t>(k::kSegRec),pages=dev.template operator()<int32_t>(S/64);
  auto queries=dev.template operator()<bf>(H*T);
  auto key=dev.template operator()<uint8_t>(S*D*T),val=dev.template operator()<uint8_t>(S*D*T/2);
  auto ks=dev.template operator()<float>(S*T),vs=dev.template operator()<float>(S*T*4);
  unsigned seed=18110099;
  auto rnd=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  std::vector<bf> q0(H*T),vs0(S*T*8);
  std::vector<float> ks0(S*T);
  std::vector<uint8_t> kb(S*D*T),vb(S*D*T/2);
  std::vector<float> got(T*(P+2*A)),ref;
  for(auto &v:kb)v=uint8_t(int(rnd()%255)-127);
  for(auto &v:vb)v=uint8_t(rnd());
  std::vector<int> map(S/64);for(int i=0;i<S/64;i++)map[i]=(i*101+33)%(S/64);
  q.memcpy(pages,map.data(),map.size()*4);q.memcpy(key,kb.data(),kb.size());q.memcpy(val,vb.data(),vb.size()).wait_and_throw();
  auto data=[&](int style){
    for(auto &v:q0)v=bf(std::ldexp(float(int(rnd()%2049)-1024),style==0?-10:int(rnd()%15)-21));
    for(auto &v:vs0)v=bf((1+rnd()%400)/1024.f);
    for(auto &v:ks0)v=(1+rnd()%400)/std::ldexp(1.f,style?12:14);
    q.memcpy(queries,q0.data(),q0.size()*2);q.memcpy(vs,vs0.data(),vs0.size()*2);q.memcpy(ks,ks0.data(),ks0.size()*4).wait_and_throw();
  };
  auto ctx=[&](int start,bool tree){
    std::array<int32_t,k::kSegRec> r{};r[k::kSegPos]=start;
    int par[16]={0,0,1,1,0,4,5,5,0,0,0,0,0,0,0,0};
    if(tree){auto word=k::tree_word(par,8);r[k::kSegTree]=int32_t(word);r[k::kSegTreeHi]=int32_t(word>>32);}
    std::array<int32_t,M> n{};n.fill(512);
    std::array<int32_t,M*512> list{};
    for(int i=0;i<M;i++){
      int depth=0;for(int h=i;h;h=par[h])depth++;
      int nb=std::max(512,(start+(tree?depth:i)+1)/4);
      for(int j=0;j<512;j++)list[i*512+j]=((j+1)*nb)/512-1;
    }
    q.memcpy(rec,r.data(),sizeof(r));q.memcpy(sn,n.data(),sizeof(n));q.memcpy(sel,list.data(),sizeof(list)).wait_and_throw();
  };
  auto call=[&]<bool TREE>(int j,int t)->sycl::event{
    k::SegW sw{rec,k::kSegRec,M};k::QsaScratch sc{};k::QsaCache c{};
    sc.part=dest+t*(P+2*A)+A;sc.q=queries+t*H;sc.sel_n=sn;sc.sel=sel;
    c.k=key+t*S*D;c.v=val+t*S*D/2;c.ks=ks+t*S;c.vs=vs+t*S*4;c.pages=pages;c.slot_pages=S/64;
    switch(j){
    case 0:return k::attn2<k::QsaKv::i8v4,8,1,TREE,false>(q,shape,M,c,sw,sc);
    //CALLS
    }
    throw std::runtime_error("mode");
  };
  unsigned reject=0;
  std::array<size_t,MODES> mismatch{};
  size_t checks=0;
  for(bool tree:{true,false}){
    auto record=[&](int j){
      sx::command_graph g(q.get_context(),q.get_device());g.begin_recording(q);
      for(int t=0;t<T;t++)if(tree)call.template operator()<true>(j,t);else call.template operator()<false>(j,t);
      g.end_recording();return g.finalize();
    };
    std::vector<decltype(record(0))> graphs;
    for(int j=0;j<MODES;j++)graphs.emplace_back(record(j));
    for(int style:{0,1}){
      data(style);
      for(int pos:{0,3,14,28,59,63,64,127,238,509,511,954,1023,1482,1975,2040,2047,2048,4079,4096,8183}){
        ctx(pos,tree);checks++;
        for(int j=0;j<MODES;j++){
          q.memset(dest,255,got.size()*4);q.ext_oneapi_graph(graphs[j]);
          q.memcpy(got.data(),dest,got.size()*4).wait_and_throw();
          if(!j)ref=got;
          for(size_t i=0;i<got.size();i++){
            const int off=i%(P+2*A);
            uint32_t v;std::memcpy(&v,&got[i],4);
            if(off<A||off>=P+A){if(v!=0xffffffffu)throw std::runtime_error("guard");}
            else if(v!=0xffffffffu&&!std::isfinite(got[i]))throw std::runtime_error("nonfinite");
            if(std::memcmp(&got[i],&ref[i],4)){
              if(!mismatch[j])printf("DIFF811 mode=%d tree=%d style=%d pos=%d idx=%zu old=%.10g new=%.10g\n",j,tree,style,pos,i,ref[i],got[i]);
              mismatch[j]++;
            }
          }
          if(mismatch[j])reject|=1u<<j;
        }
      }
    }
    for(int start:{53,247,541,1170,2048,7171}){
      ctx(start,tree);
      std::vector<double> tm[MODES];
      for(int rep=0;rep<40;rep++)for(int k=0;k<MODES;k++){
        int j=(rep&1)?k:MODES-k-1;if(reject&(1u<<j))continue;
        auto t0=steady_clock::now();q.ext_oneapi_graph(graphs[j]).wait_and_throw();
        if(rep>=6)tm[j].push_back(duration<double,std::micro>(steady_clock::now()-t0).count()/T);
      }
      printf("TIME811 tree=%d pos=%d",tree,start);
      for(int j=0;j<MODES;j++)if(tm[j].size()){
        auto &v=tm[j];std::sort(v.begin(),v.end());printf(" v%d=%.3f",j,(v[16]+v[17])/2);
      }
      puts("");fflush(stdout);
    }
  }
  for(auto p:all)sycl::free(p,q);
  for(int i=0;i<MODES;i++)printf("CHECK811 id=%d cases=%zu words_including_guards=%zu diff=%zu\n",i,checks,checks*got.size(),mismatch[i]);
  printf("RESULT811 reject=%u\n",reject);
  return 0;
}catch(std::exception &e){std::fprintf(stderr,"811 %s\n",e.what());return 6;}
