// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <vector>
#include <array>
#include <cstring>
#include <numeric>
#include <cmath>
#include <chrono>
namespace k=xenithium::kernels;
int main()try{
  using bf=k::moe_bf16;
  constexpr int MODES=0,H=2048,M=2560,K=8,N=M*K,G=64;
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(!q.is_in_order()||q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  std::vector<void*> all;
  auto dev=[&]<class T>(size_t n){
    auto p=sycl::aligned_alloc_device<T>(4096,n,q);
    if(!p)throw std::bad_alloc();all.push_back(p);return p;
  };
  auto*ids=dev.template operator()<int32_t>(N);
  auto*slots=dev.template operator()<int32_t>(N);
  auto*ws=dev.template operator()<float>(N);
  auto*ys=dev.template operator()<bf>(size_t(N)*H);
  auto*z=dev.template operator()<float>(M*H+2*G);
  k::MoeRowsScratch sc{};
  sc.ids=ids;sc.slot=slots;sc.topw=ws;sc.y=ys;sc.part=z+G;
  k::MoeShape s{};s.hidden=H;s.topk=K;s.experts=256;s.cards=2;s.tp=true;
  auto call=[&](int v,int base,int count)->sycl::event{
    switch(v){
    case 0:return k::combine<false,true>(q,s,base,count,0,M,sc,k::MoeRowsWire{},0,nullptr);
// modes441
    default:throw std::logic_error("id");
    }
  };
  uint32_t seed=456137;
  auto rnd=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  std::vector<bf> y(size_t(N)*H);
  for(auto&v:y)v=bf(float(int(rnd()%65535)-32767)*(1.f/4096));
  q.memcpy(ys,y.data(),y.size()*2).wait_and_throw();
  std::vector<int32_t> is(N),slot(N),perm(N);
  std::vector<float> w(N),ref(M*H+2*G),out(ref.size());
  std::array<size_t,MODES> bad{};
  size_t values=0,cases=0;
  auto data=[&](int shape){
    for(int r=0;r<M;r++){
      float total=0.f;
      for(int j=0;j<K;j++){
        int t=r*K+j;
        int id=shape==0?j:shape==1?255-j:shape==2?int((r*17+j*3)%256):shape==3?int(rnd()%3):int(rnd()%256);
        if(shape>=4)while(std::find(is.begin()+r*K,is.begin()+t,id)!=is.begin()+t)id=(id+1)&255;
        is[t]=id;w[t]=float(1+rnd()%65535);total+=w[t];
      }
      for(int j=0;j<K;j++)w[r*K+j]/=total;
    }
    std::iota(perm.begin(),perm.end(),0);
    if(shape>=3)for(int u=N-1;u>0;u--)std::swap(perm[u],perm[rnd()%(u+1)]);
    std::stable_sort(perm.begin(),perm.end(),[&](int a,int b){return is[a]<is[b];});
    for(int i=0;i<N;i++)slot[perm[i]]=i;
    q.memcpy(ids,is.data(),N*4);
    q.memcpy(slots,slot.data(),N*4);
    q.memcpy(ws,w.data(),N*4).wait_and_throw();
  };
  constexpr uint32_t guard=0x49494949u;
  for(int shape=0;shape<6;shape++){
    data(shape);
    for(auto [base,count]:std::array<std::pair<int,int>,6>{{{0,1},{7,13},{123,129},{M-17,17},{0,1280},{1280,1280}}}){
      size_t at=size_t(base)*H;
      // Use the actual guard rows of the allocation, even on partial ranges.
      const size_t n=size_t(count)*H+2*G;
      for(int i=0;i<MODES;i++){
        q.fill<uint32_t>(reinterpret_cast<uint32_t*>(z),guard,out.size());
        call(i,base,count);
        q.memcpy(out.data(),z+at,n*4).wait_and_throw();
        for(int j=0;j<G;j++){
          if(std::memcmp(&out[j],&guard,4)||std::memcmp(&out[n-G+j],&guard,4))return 3;
        }
        if(i==0){
          std::copy_n(out.begin(),n,ref.begin());
          for(size_t j=G;j<n-G;j++)if(!std::isfinite(out[j])||std::memcmp(&out[j],&guard,4)==0)return 4;
        }
        if(std::memcmp(out.data(),ref.data(),n*4))
          for(size_t j=0;j<n;j++)bad[i]+=std::memcmp(&out[j],&ref[j],4)!=0;
      }
      cases++;values+=size_t(count)*H;
    }
  }
  unsigned reject=0;
  for(int i=0;i<MODES;i++){
    printf("CHECK441 id=%d cases=%zu values=%zu diff=%zu\n",i,cases,values,bad[i]);
    if(bad[i])reject|=1u<<i;
  }
  for(int count:{128,512,1024,1280}){
    std::array<std::vector<double>,MODES> times;
    for(int k=0;k<13;k++)for(int j=0;j<MODES;j++){
      const int i=(j*3+k*5)%MODES;
      if(bad[i])continue;
      q.wait_and_throw();
      auto start=std::chrono::steady_clock::now();
      for(int f=0;f<14;f++)call(i,(f%2)*count,count);
      q.wait_and_throw();
      auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/14.;
      if(k>1)times[i].push_back(us);
    }
    printf("TIME441 rows=%d",count);
    for(int i=0;i<MODES;i++)if(!bad[i]){
      auto &v=times[i];std::sort(v.begin(),v.end());printf(" v%d=%.3f",i,v[v.size()/2]);
    }
    printf("\n");
  }
  for(auto p:all)sycl::free(p,q);
  printf("RESULT441 reject=%u\n",reject);return 0;
}catch(const std::exception&e){fprintf(stderr,"error %s\n",e.what());return 9;}
