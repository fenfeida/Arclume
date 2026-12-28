// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <array>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <dlfcn.h>
namespace k=xenithium::kernels;
using bf=k::gdn_bf16;
int main()try{
  Dl_info info{};
  if(!dladdr(reinterpret_cast<const void*>(&k::gdn_scan_pack_dg2),&info)||
     !info.dli_fname||!strstr(info.dli_fname,"/bin/arc-opt276/libpack195.so"))throw std::runtime_error("wrong reference library");
  sycl::queue q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  std::vector<void*> all;
  auto mem=[&]<class T>(size_t n){
    auto p=sycl::aligned_alloc_device<T>(4096,n,q);
    if(!p)throw std::bad_alloc();
    all.push_back(p);return p;
  };
  uint32_t seed=578693;
  auto val=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return (int(seed%4097)-2048)*0.00048828125f;};
  auto input=[&](size_t n,float mul,float bias=0){
    auto p=mem.template operator()<float>(n);
    std::vector<float> x(n);for(auto &a:x)a=bias+val()*mul;
    q.memcpy(p,x.data(),n*4).wait_and_throw();return p;
  };
  const k::GdnShape sh{2048,16,32,128,128,2,0};
  constexpr int T=2560+4;
  auto qn=input(T*sh.key_w(),.013f),kn=input(T*sh.key_w(),.154f),cv=input(T*sh.conv_ch(),.2f);
  auto gate=input(T*2*sh.vh(),.499f,.5f),lgate=input(T*sh.vh(),.024f,-.025f);
  auto accept=mem.template operator()<int32_t>(1);
  auto sz=k::gdn_scan_sizes(sh,2560);
  constexpr size_t pad=4096;
  const size_t unit=sz.gc,per=4*8192*2+4096*2+8192*4+4,bytes=per*unit+pad*2;
  auto buf=mem.template operator()<unsigned char>(bytes);
  std::vector<unsigned char> orig(bytes),got(bytes);
  unsigned invalid=0;
  size_t tests=0,compared=0;
  for(auto c:std::vector<std::array<int,3>>{{64,0,0},{70,61,1},{127,4,4},{256,258,2},{511,102403,3},
      {512,1024,0},{1024,4096,0},{1536,10240,0},{2304,5120,0},{2557,14447,1},{2560,2560,3},{2560,0,0}}){
    int m=c[0],pos=c[1],ac=c[2];
    q.memcpy(accept,&ac,4).wait_and_throw();
    auto z=k::gdn_scan_sizes(sh,m);
    const size_t used=z.gc*per+2*pad;
    if(!z.gc || used>bytes)throw std::runtime_error("bounds");
    auto head=buf+pad;
    k::GdnScanScratch sc{};
    sc.wk=reinterpret_cast<bf*>(head);sc.qg=sc.wk+z.wk;
    sc.kt=sc.qg+z.wk;sc.kt_lo=sc.kt+z.wk;sc.mt=sc.kt_lo+z.wk;
    sc.uv=reinterpret_cast<float*>(sc.mt+z.mt);sc.gc=sc.uv+z.uv;
    if(reinterpret_cast<unsigned char*>(sc.gc+z.gc)!=buf+used-pad)throw std::runtime_error("size");
    auto run=[&](int mode){
#define IN374 q,sh,m,pos,accept,qn,kn,cv,gate,lgate,nullptr,nullptr,sc,{},0,-1,nullptr,nullptr,0
      if(!mode)return k::gdn_scan_pack_dg2(IN374);
      if(mode==1)return k::pack374<1>(IN374);
      if(mode==2)return k::pack374<2>(IN374);
      if(mode==3)return k::pack374<3>(IN374);
      if(mode==4)return k::pack374<4>(IN374);
      return k::pack374<5>(IN374);
#undef IN374
    };
    constexpr int n=6;
    std::vector<double> tm[n];
    for(int mode=0;mode<n;mode++){
      if(invalid&(1u<<mode))continue;
      for(int pass=0;pass<2;pass++){
        q.memset(buf,0,used);
        q.memset(buf,0xd6,pad);q.memset(buf+used-pad,0xd6,pad);
        run(mode);q.memcpy(got.data(),buf,used).wait_and_throw();
        for(size_t i=0;i<pad;i++)if(got[i]!=0xd6||got[used-pad+i]!=0xd6)
          throw std::runtime_error("pack overran storage");
        if(!pass&&!mode){
          std::copy_n(got.data(),used,orig.data());
          size_t nz=0,nf=0;
          for(size_t i=pad;i<used-pad;){
            if(i<pad+(4*z.wk+z.mt)*2){bf v;std::memcpy(&v,got.data()+i,2);nf+=!std::isfinite(float(v));nz+=float(v)!=0;i+=2;}
            else{float v;std::memcpy(&v,got.data()+i,4);nf+=!std::isfinite(v);nz+=v!=0;i+=4;}
          }
          if(!nz||nf)throw std::runtime_error("bad reference");
        }
        tests++;compared+=used;
        if(std::memcmp(got.data(),orig.data(),used)){
          size_t count=0,first=used;
          for(size_t j=0;j<used;j++)if(got[j]!=orig[j]){count++;first=std::min(first,j);}
          printf("G374 reject v%d m=%d bytes=%zu first=%zu\n",mode,m,count,first);fflush(stdout);
          if(!mode)throw std::runtime_error("unstable reference");
          invalid|=1u<<mode;break;
        }
      }
    }
    for(int t=0;t<32;t++)for(int j=0;j<n;j++){
      const int i=(t&1)?n-1-j:j;
      if(invalid&(1u<<i))continue;
      auto e=run(i);e.wait_and_throw();
      if(t>=4){
        auto en=e.get_profiling_info<sycl::info::event_profiling::command_end>();
        auto st=e.get_profiling_info<sycl::info::event_profiling::command_start>();
        tm[i].push_back(double(en-st)/1000);
      }
    }
    printf("G374 m=%d pos=%d ac=%d",m,pos,ac);
    for(int i=0;i<n;i++)if(tm[i].size()){
      auto &p=tm[i];std::sort(p.begin(),p.end());
      printf(" v%d=%.3f",i,.5*(p[13]+p[14]));
    }
    puts("");fflush(stdout);
  }
  for(auto p:all)sycl::free(p,q);
  printf("REVIEW374 cases=%zu bytes=%zu reject_mask=%u\n",tests,compared,invalid);
  return 0;
}catch(std::exception &e){fprintf(stderr,"failed %s\n",e.what());return 1;}
