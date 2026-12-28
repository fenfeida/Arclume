// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// GDN test fixture. Plain single in-order queue, device allocations and synchronous host copies.
#include <array>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <stdexcept>
namespace k=xenithium::kernels;
using bf=k::gdn_bf16;
struct Fixture {
  sycl::queue q;
  const k::GdnShape sh{2048,16,32,128,128,2,0};
  std::vector<void*> all;
  uint32_t seed=21057382;
  Fixture():q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}}){
    if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)throw std::runtime_error("wrong device");
  }
  ~Fixture(){for(auto p:all)sycl::free(p,q);}
  template<class T>T* alloc(size_t n){
    auto p=sycl::aligned_alloc_device<T>(4096,n,q);
    if(!p)throw std::bad_alloc();
    all.push_back(p);
    return p;
  }
  float random(){
    seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
    return (int(seed%65537)-32768)/32768.f;
  }
  template<class T>T* init(size_t n,float mul,float bias=0.f){
    auto p=alloc<T>(n);
    std::vector<T> v(n);
    for(size_t i=0;i<n;++i)v[i]=T(mul*random()+bias);
    q.memcpy(p,v.data(),n*sizeof(T)).wait_and_throw();
    return p;
  }
  template<int N,class F>void times(int id,int m,int pos,int ac,unsigned bad,F run){
    std::array<std::vector<double>,N> t;
    for(int rep=0;rep<20;++rep)for(int j=0;j<N;++j){
      const int i=(rep&1)?N-j-1:j;
      if(bad&(1u<<i))continue;
      auto e=run(i);e.wait_and_throw();
      auto en=e.template get_profiling_info<sycl::info::event_profiling::command_end>();
      auto st=e.template get_profiling_info<sycl::info::event_profiling::command_start>();
      if(st>=en)throw std::runtime_error("profiling timestamps");
      if(rep>=4)t[i].push_back((en-st)/1000.);
    }
    printf("TIME%d m=%d pos=%d ac=%d",id,m,pos,ac);
    for(int i=0;i<N;++i)if(t[i].size()){
      auto &v=t[i];std::sort(v.begin(),v.end());
      printf(" v%d=%.3f",i,.5*(v[7]+v[8]));
    }
    puts("");fflush(stdout);
  }
};
template<class T>bool equal_bytes(const std::vector<T>&a,const std::vector<T>&b,int id,int mode,int m){
  if(a.size()!=b.size())throw std::runtime_error("length");
  size_t bytes=a.size()*sizeof(T);
  if(!std::memcmp(a.data(),b.data(),bytes))return true;
  size_t nf=0,first=bytes;
  auto x=reinterpret_cast<const uint8_t*>(a.data()),y=reinterpret_cast<const uint8_t*>(b.data());
  for(size_t i=0;i<bytes;++i)if(x[i]!=y[i]){nf++;first=std::min(first,i);}
  printf("FAIL%d mode=%d m=%d diff=%zu first=%zu\n",id,mode,m,nf,first);
  fflush(stdout);
  if(!mode)throw std::runtime_error("unstable reference");
  return false;
}
