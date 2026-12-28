// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>
using namespace xenithium::kernels;
using bf=hc_bf16;
using namespace n409;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order{}});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  using B152=void(*)(sycl::queue&,int,int,const float*,const bf*,bf*,const float*,const float*,int);
  auto base=reinterpret_cast<B152>(dlsym(RTLD_DEFAULT,"bench152"));
  if(!base)return 3;
  int H=2048,M=1280,LD=272,N=H*M;
  uint32_t seed=402661;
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
  auto extra=data.template operator()<float>(N,8.f);
  auto mult=data.template operator()<float>(M,1.f);
  auto weights=data.template operator()<bf>(8192,2.f);
  auto inj=data.template operator()<float>(M*LD,6.f);
  auto res0=data.template operator()<bf>(4*N,3.f);
  auto res=data.template operator()<bf>(4*N+1024,0.f);
  auto out=data.template operator()<bf>(N+1024,0.f);
  auto norm=data.template operator()<bf>(4*N+1024,0.f);
  auto packet=sycl::aligned_alloc_host<int8_t>(4096,N*17/16,q);
  if(!packet)throw std::bad_alloc();all.push_back(packet);
  HcShape shape{4,H,256,1e-6f};
  std::vector<bf> orig,got;
  uint64_t checked=0;
  unsigned reject=0;
  for(int rows:{64,65,511,1024,1280})for(bool add:{false,true}){
    const int size=rows*H;
    for(int j=0;j<size;j++)packet[j]=int8_t(int(rng()%255)-127);
    auto *scale=reinterpret_cast<float*>(packet+size);
    for(int j=0;j<size/64;j++)scale[j]=(rng()%1024)*.00008f;
    Inputs z{rows,part,packet,out,add?extra:nullptr,add?mult:nullptr,res,inj,LD,weights,shape.eps,norm};
    auto call=[&](int i){
      if(!i){
        base(q,rows,H,part,reinterpret_cast<bf*>(packet),out,z.extra,z.extra_scale,8);
        hc_combine_norm_fast(q,shape,rows,res,out,inj,LD,256,weights,norm);
      }else{
        auto pick=[&]<bool A>(){
          switch(i){
            case 1:fuse<A,256>(q,z);break;
            case 2:fuse<A,128>(q,z);break;
            case 3:fuse<A,64>(q,z);break;
            case 4:fuse<A,256,true>(q,z);break;
            default:throw std::runtime_error("mode");
          }
        };
        if(add)pick.template operator()<true>();else pick.template operator()<false>();
      }
    };
    constexpr int MODES=5;
    got.resize(size*9+3072);
    for(int i=0;i<MODES;i++){
      if(reject&(1u<<i))continue;
      q.memset(out,0xa5,(size+1024)*2);
      q.memset(norm,0xa5,(4*size+1024)*2);
      q.memset(res+4*size,0xa5,2048);
      q.memcpy(res,res0,size*8);
      call(i);
      q.memcpy(got.data(),out,(size+1024)*2);
      q.memcpy(got.data()+size+1024,res,(4*size+1024)*2);
      q.memcpy(got.data()+5*size+2048,norm,(4*size+1024)*2).wait_and_throw();
      for(int j=0;j<1024;j++)for(int k:{size,5*size+1024,9*size+2048}){
        uint16_t b;std::memcpy(&b,got.data()+j+k,2);if(b!=0xa5a5)return 7;
      }
      if(!i){
        orig=got;
        for(auto v:got)if(!std::isfinite(float(v)))return 8;
      }
      checked+=got.size();
      if(std::memcmp(orig.data(),got.data(),got.size()*2)){
        int bad[3]{};
        for(int j=0;j<int(got.size());j++)if(std::memcmp(&orig[j],&got[j],2))bad[(j>=size+1024)+(j>=5*size+2048)]++;
        printf("reject v%d rows=%d add=%d changed=%d/%d/%d\n",i,rows,add,bad[0],bad[1],bad[2]);
        reject|=1u<<i;
      }
    }
    std::vector<double> tm[MODES];
    for(int t=0;t<18;t++)for(int k=0;k<MODES;k++){
      int i=t%2?k:MODES-1-k;
      if(reject&(1u<<i))continue;
      q.memcpy(res,res0,size*8).wait_and_throw();
      auto start=std::chrono::steady_clock::now();
      for(int rep=0;rep<4;rep++)call(i);
      q.wait_and_throw();
      if(t>=3)tm[i].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/4.);
    }
    printf("FUSE409 rows=%d add=%d",rows,add);
    for(int i=0;i<MODES;i++)if(tm[i].size()){
      auto &v=tm[i];std::sort(v.begin(),v.end());printf(" v%d=%.3f",i,v[7]);
    }
    puts("");fflush(stdout);
  }
  for(auto p:all)sycl::free(p,q);
  printf("REVIEW409 words=%llu reject_mask=%u\n",(unsigned long long)checked,reject);return 0;
}catch(std::exception &e){fprintf(stderr,"failure %s\n",e.what());return 6;}
