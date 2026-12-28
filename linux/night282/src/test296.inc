// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <cstdio>
#include <numeric>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstring>
namespace k=xenithium::kernels;
namespace sx=sycl::ext::oneapi::experimental;
using namespace std::chrono;
using bf=sycl::ext::oneapi::bfloat16;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  std::vector<void*> all;
  auto dev=[&](size_t n){auto p=sycl::aligned_alloc_device(4096,n,q);if(!p)throw std::bad_alloc();all.push_back(p);return p;};
  unsigned r=11389;auto rnd=[&](){r^=r<<13;r^=r>>17;r^=r<<5;return r;};
  constexpr int W=6144,K=2048,M=8,T=30,D=M*K,P=W*K;
  auto b=static_cast<int8_t*>(dev(size_t(P)*T));
  std::vector<int8_t> ww(P*2);for(auto&v:ww)v=int8_t(rnd()&255);
  for(int i=0;i<T;i+=2)q.memcpy(b+size_t(i)*P,ww.data(),ww.size());
  auto x=static_cast<bf*>(dev(D*T*2));auto xb=static_cast<bf*>(dev(D*T*2));
  auto xh=static_cast<sycl::half*>(dev(D*T*2));auto tmp=static_cast<bf*>(dev(D*2));
  std::vector<bf> in(D*T);
  std::vector<sycl::half> hh(D*T);
  for(int t=0;t<T;t++)for(int j=0;j<M;j++)for(int l=0;l<K;l++){
    const int i=t*D+j*K+l,p=t*D+(l/16)*128+j*16+l%16;
    float f=std::ldexp(float(int(rnd()%511)-255),int(rnd()%18)-19);
    in[i]=bf(f);hh[p]=sycl::half(float(in[i])*128.f);
    if(float(hh[p])!=float(in[i])*128.f)throw std::runtime_error("source not representable");
  }
  auto sc=static_cast<float*>(dev(W*4));std::vector<float> hs(W);for(auto&v:hs)v=1.f/(80+rnd()%127);
  q.memcpy(sc,hs.data(),W*4);q.memcpy(x,in.data(),D*T*2);q.memcpy(xh,hh.data(),D*T*2);
  for(int i=0;i<T;i++)k::fast296::image(q,x+i*D,xb+i*D);
  auto y=static_cast<float*>(dev(size_t(M)*W*T*4));
  q.wait_and_throw();
  unsigned failed=0;
  auto test=[&]<int KS>(int n){
    const size_t count=size_t(M)*n*T;
    auto make=[&](int id){
      sx::command_graph g(q.get_context(),q.get_device());g.begin_recording(q);
      for(int t=0;t<T;t++){
        auto w=b+size_t(t)*P;auto o=y+t*M*n;
        k::DenseWeights d{w,sc,k::DenseKind::i8,n,K};
        switch(id){
         case 0: k::b176::down<K,KS,2,0,4>(q,x+t*D,d,o,w);break;
         case 1: k::fast296::project<KS,1>(q,xb+t*D,n,o,w,sc);break;
         case 2: k::fast296::project<KS,2>(q,xh+t*D,n,o,w,sc);break;
         case 3: k::fast296::project<KS,3>(q,xh+t*D,n,o,w,sc);break;
         case 4: k::fast296::image(q,x+t*D,tmp);k::fast296::project<KS,1>(q,tmp,n,o,w,sc);break;
         default:throw std::runtime_error("variant");
        }
      }
      g.end_recording();return g.finalize();
    };
    using E=decltype(make(0));std::vector<E> gs;
    std::vector<float> a(count),z(count);
    bool ok[5]{};
    for(int i=0;i<5;i++){
      gs.emplace_back(make(i));
      size_t bad=0,nf=0;float err=0;
      for(int rep=0;rep<3;rep++){
        q.fill(y,NAN,count);q.ext_oneapi_graph(gs[i]);q.memcpy(z.data(),y,count*4).wait_and_throw();
        if(i==0&&rep==0)a=z;
        for(size_t j=0;j<count;j++){
          bad+=std::memcmp(&a[j],&z[j],4)!=0;
          nf+=(!std::isfinite(a[j])||!std::isfinite(z[j]));
          err=std::max(err,std::abs(a[j]-z[j]));
        }
      }
      ok[i]=!bad&&!nf;
      printf("n=%d ks=%d v=%d words=%zu bad=%zu nf=%zu max=%.8g\n",n,KS,i,count*3,bad,nf,err);fflush(stdout);
      if(!ok[i])failed|=1<<i;
      if(!ok[0]||nf)throw std::runtime_error("bad baseline or non-finite");
    }
    std::vector<double> t[5];
    for(int j=0;j<18;j++)for(int z=0;z<5;z++){
      int i=(j&1?4-z:z);
      if(!ok[i])continue;
      auto t0=steady_clock::now();q.ext_oneapi_graph(gs[i]).wait_and_throw();
      if(j>=2)t[i].push_back(duration<double,std::micro>(steady_clock::now()-t0).count()/T);
    }
    printf("P296 n=%d ks=%d",n,KS);
    for(int i=0;i<5;i++)if(ok[i]){auto&ls=t[i];std::sort(ls.begin(),ls.end());printf(" v%d=%.3f",i,(ls[7]+ls[8])/2);}
    puts("");fflush(stdout);
  };
  test.operator()<2>(6144);test.operator()<2>(4608);test.operator()<4>(2048);
  for(auto p:all)sycl::free(p,q);
  printf("REVIEW296 reject_mask=%u\n",failed);
  return 0;
}catch(std::exception&e){fprintf(stderr,"ex: %s\n",e.what());return 1;}
