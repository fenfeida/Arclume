// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <algorithm>
#include <vector>
#include <array>
#include <cstdio>
#include <cstring>
#include <cmath>
namespace k=xenithium::kernels;
using bf=k::gdn_bf16;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  std::vector<void*> all;
  auto mem=[&]<class T>(size_t n){
    auto p=sycl::aligned_alloc_device<T>(4096,n,q);
    if(!p)throw std::bad_alloc();
    all.push_back(p);return p;
  };
  uint32_t seed=35751371;
  auto val=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return (int(seed%4097)-2048)*0.00048828125f;};
  auto input=[&]<class T>(size_t n,float mul,float bias=0){
    auto p=mem.template operator()<T>(n);
    std::vector<T> x(n);for(auto &a:x)a=T(bias+val()*mul);
    q.memcpy(p,x.data(),n*sizeof(T)).wait_and_throw();return p;
  };
  const k::GdnShape sh{2048,16,32,128,128,2,0};
  constexpr size_t S=16*128*128,V=2048;
  auto z=k::gdn_scan_sizes(sh,2560);
  k::GdnScanScratch sc;
  sc.wk=input.template operator()<bf>(z.wk,.008f);
  sc.qg=input.template operator()<bf>(z.wk,.004f);
  sc.kt=input.template operator()<bf>(z.wk,.016f);
  sc.kt_lo=input.template operator()<bf>(z.wk,.00004f);
  sc.mt=input.template operator()<bf>(z.mt,.025f);
  sc.uv=input.template operator()<float>(z.uv,.09f);
  sc.gc=input.template operator()<float>(z.gc,.035f,.86f);
  auto in=input.template operator()<float>(S,.03f);
  auto st=mem.template operator()<float>(S);
  auto accept=mem.template operator()<int32_t>(1);
  auto o=mem.template operator()<bf>(V*2560);
  int count=0;
  for(auto c:std::vector<std::array<int,4>>{{64,0,0,0},{65,1,1,0},{127,64,3,0},{128,4,4,0},{255,8174,2,0},
      {511,131023,1,0},{512,8192,0,0},{1024,2147,4,0},{1536,65536,0,0},{2304,245760,0,0},{2557,6,2,0},
      {2560,2560,3,0},{2560,4096,0,1},{2560,4096,0,2},{2560,0,0,0}}){
    int m=c[0],pos=c[1],ac=c[2],part=c[3],snap=pos+1024;
    q.memcpy(accept,&ac,4).wait_and_throw();
    auto run=[&](int mode){
      q.memcpy(st,in,S*4);q.memset(o,0,V*2560*2);
      if(mode<0){
        // part 2 consumes the prepared B blocks; a snapshot before the
        // first full block makes the whole chunk live without recomputing B.
        return k::gdn_scan(q,sh,m,pos,accept,nullptr,nullptr,nullptr,nullptr,nullptr,st,o,sc,{},2,part==0?pos-ac:snap);
      }
      auto go=[&]<int M>(){
        return k::scan372<M>(q,sh,m,pos,accept,nullptr,nullptr,nullptr,nullptr,nullptr,st,o,sc,{},part,snap,nullptr,nullptr,0);
      };
      if(mode==0)return go.template operator()<0>();
      if(mode==1)return go.template operator()<1>();
      if(mode==2)return go.template operator()<2>();
      return go.template operator()<3>();
    };
    std::vector<float> a(S),b(S);
    std::vector<bf> u(2560*V),v(u.size());
    auto copy=[&](auto &s,auto &y){
      q.memcpy(s.data(),st,S*4);q.memcpy(y.data(),o,y.size()*2).wait_and_throw();
    };
    run(part==1?0:-1);copy(a,u);
    size_t nz=0,bad=0,nf=0;
    for(float x:a)nf+=!std::isfinite(x);
    for(bf x:u){nf+=!std::isfinite(float(x));nz+=float(x)!=0;}
    if(!nz||nf)throw std::runtime_error("reference result");
    std::vector<double> times[4];
    for(int t=0;t<26;t++)for(int i=0;i<4;i++){
      int mode=(t&1)?3-i:i;
      auto e=run(mode);e.wait_and_throw();
      if(t<2){
        copy(b,v);
        if(std::memcmp(a.data(),b.data(),S*4)||std::memcmp(u.data(),v.data(),u.size()*2)){
          printf("mismatch m=%d pos=%d ac=%d part=%d mode=%d\n",m,pos,ac,part,mode);return 4;
        }
      }else{
        auto end=e.get_profiling_info<sycl::info::event_profiling::command_end>();
        auto start=e.get_profiling_info<sycl::info::event_profiling::command_start>();
        times[mode].push_back(double(end-start)/1000.);
      }
    }
    printf("G372 m=%d pos=%d ac=%d part=%d nz=%zu bad=%zu nf=%zu",m,pos,ac,part,nz,bad,nf);
    for(int i=0;i<4;i++){
      auto &p=times[i];std::sort(p.begin(),p.end());
      printf(" v%d=%.3f",i,.5*(p[11]+p[12]));
    }
    puts("");fflush(stdout);++count;
  }
  for(auto p:all)sycl::free(p,q);
  printf("G372 OK %d\n",count);return 0;
}catch(std::exception &e){fprintf(stderr,"failed %s\n",e.what());return 1;}
