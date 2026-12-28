// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cmath>
using namespace xenithium::kernels;
using namespace n409;
template<bool FLOAT> class Orig414;
class Packet414;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order{}});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  constexpr int H=2048,M=8,LD=272,N=H*M,COUNT=24,STEP=256;
  using bf=hc_bf16;
  uint32_t seed=431915;
  auto rng=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  std::vector<void*> all;
  auto data=[&]<class T>(int n,float scale){
    auto p=sycl::aligned_alloc_device<T>(4096,n,q);
    if(!p)throw std::bad_alloc();all.push_back(p);
    if(scale!=0.f){
      std::vector<T> x(n);for(auto &v:x)v=T(scale*(int(rng()%8193)-4096)/4096.f);
      q.memcpy(p,x.data(),x.size()*sizeof(T)).wait_and_throw();
    }
    return p;
  };
  auto part=data.template operator()<float>(N,7.f);
  auto mine=data.template operator()<bf>(N,5.f);
  auto remote=data.template operator()<bf>(N*COUNT,7.f);
  auto weights=data.template operator()<bf>(8192,2.f);
  auto inj=data.template operator()<float>(M*LD,6.f);
  auto res0=data.template operator()<bf>(4*N,3.f);
  auto res=data.template operator()<bf>(4*N+1024,0.f);
  auto out=data.template operator()<bf>(N+1024,0.f);
  auto norm=data.template operator()<bf>(4*N+1024,0.f);
  auto epoch=data.template operator()<uint32_t>(STEP*COUNT,0.f);
  auto err=data.template operator()<uint32_t>(1,0.f);
  auto rx=sycl::aligned_alloc_host<uint32_t>(4096,N*2*COUNT,q);
  if(!rx)throw std::bad_alloc();all.push_back(rx);
  HcShape shape{4,H,256,1e-6f};
  std::vector<bf> orig,got;
  std::vector<uint32_t> steps(STEP*COUNT);
  uint64_t checked=0;
  unsigned reject=0;
  namespace ext=sycl::ext::oneapi::experimental;
  for(bool fp:{false,true}){
    auto call=[&](int i,int rep){
      Args414 a{part,mine,out,rx+rep*2*N,epoch+rep*STEP,err,200000000ull,res,inj,LD,weights,shape.eps,norm};
      auto run=[&]<bool FP>(){
        if(!i){
          q.parallel_for<Orig414<FP>>(sycl::range<1>(STEP),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL{
            load414<FP>(a,int(it[0]));
          });
          hc_combine_norm_fast(q,shape,M,res,out,inj,LD,256,weights,norm);
        }else if(i==1)run414<FP,1>(q,a);
        else if(i==2)run414<FP,2>(q,a);
        else if(i==3)run414<FP,3>(q,a);
      };
      if(fp)run.template operator()<true>();else run.template operator()<false>();
    };
    auto record=[&](int i){
      ext::command_graph g(q.get_context(),q.get_device());g.begin_recording(q);
      for(int rep=0;rep<COUNT;rep++)call(i,rep);
      g.end_recording(q);return g.finalize();
    };
    constexpr int MODES=4;
    auto graph=std::array{record(0),record(1),record(2),record(3)};
    auto packet=[&](int t){
      q.memset(rx,0xff,2*N*COUNT*4);
      q.parallel_for<Packet414>(sycl::range<1>(STEP*COUNT),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL{
        const int at=int(it[0]),rep=at/STEP, i=at%STEP;
        const auto z=esimd::block_load<bf,64>(remote+at*64);
        auto words=mail::pack_bf16<64>(z);
        v179::put<32>(rx+2*rep*N+(t&1)*N+i*64,words,(uint32_t(t)&2u)<<30);
      }).wait_and_throw();
    };
    auto init=[&](int t){
      q.fill(epoch,uint32_t(t),STEP*COUNT);
      q.memset(err,0,4);
      q.memcpy(res,res0,N*8).wait_and_throw();
    };
    auto check=[&](int t){
      uint32_t e=0;q.memcpy(&e,err,4);
      q.memcpy(steps.data(),epoch,steps.size()*4).wait_and_throw();
      if(e||std::count(steps.begin(),steps.end(),uint32_t(t+1))!=STEP*COUNT)throw std::runtime_error("epoch");
    };
    got.resize(N*9+3072);
    for(int t=0;t<8;t++){
      packet(t);
      for(int i=0;i<MODES;i++){
        if(reject&(1u<<i))continue;
        q.memset(out,0xa5,(N+1024)*2);
        q.memset(norm,0xa5,(4*N+1024)*2);
        q.memset(res+4*N,0xa5,2048);
        init(t);
        q.ext_oneapi_graph(graph[i]);
        q.memcpy(got.data(),out,(N+1024)*2);
        q.memcpy(got.data()+N+1024,res,(4*N+1024)*2);
        q.memcpy(got.data()+5*N+2048,norm,(4*N+1024)*2).wait_and_throw();
        check(t);
        for(int j=0;j<1024;j++)for(int k:{N,5*N+1024,9*N+2048}){
          uint16_t b;std::memcpy(&b,got.data()+j+k,2);if(b!=0xa5a5)return 7;
        }
        if(!i){
          orig=got;
          for(auto v:got)if(!std::isfinite(float(v)))return 8;
        }
        checked+=got.size();
        if(std::memcmp(orig.data(),got.data(),got.size()*2)){
          printf("reject v%d epoch=%d float=%d\n",i,t,int(fp));
          reject|=1u<<i;
        }
      }
    }
    std::vector<double> tm[MODES];
    packet(0);
    for(int t=0;t<64;t++)for(int k=0;k<MODES;k++){
      int i=t%2?k:MODES-1-k;
      if(reject&(1u<<i))continue;
      init(0);
      auto start=std::chrono::steady_clock::now();
      q.ext_oneapi_graph(graph[i]).wait_and_throw();
      const auto end=std::chrono::steady_clock::now();check(0);
      if(t>=5)tm[i].push_back(std::chrono::duration<double,std::micro>(end-start).count()/COUNT);
    }
    printf("RX414 float=%d",fp);
    for(int i=0;i<MODES;i++)if(tm[i].size()){
      auto &v=tm[i];std::sort(v.begin(),v.end());printf(" v%d=%.3f",i,v[29]);
    }
    puts("");fflush(stdout);
  }
  for(auto p:all)sycl::free(p,q);
  printf("REVIEW414 words=%llu reject_mask=%u\n",(unsigned long long)checked,reject);return 0;
}catch(std::exception &e){fprintf(stderr,"failure %s\n",e.what());return 6;}
