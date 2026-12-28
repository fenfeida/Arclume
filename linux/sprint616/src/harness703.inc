// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <cmath>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <limits>
#include <array>
#include <random>
#include <memory>
using bf=sycl::ext::oneapi::bfloat16;
namespace k=xenithium::kernels;
namespace sx=sycl::ext::oneapi::experimental;
using namespace std::chrono;
int main(){
 sycl::queue q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order(),sycl::ext::intel::property::queue::no_immediate_command_list()});
 std::vector<void*> alloc;
 auto dev=[&]<typename T>(size_t n){auto*p=sycl::malloc_device<T>(n,q);if(!p)throw std::bad_alloc();alloc.push_back(p);return p;};
 static constexpr int T=30,M=8,K=2048,D=K*M,P=K*K,modes=MODES703;
 auto x=dev.template operator()<bf>(D*T);auto prep=dev.template operator()<bf>(D*T);
 auto y=dev.template operator()<float>(D*T);auto sc=dev.template operator()<float>(K);
 auto weights=dev.template operator()<int8_t>(P*T);
 std::mt19937 gen(703);
 std::vector<int8_t> w(P);std::vector<float>s(K),ref(D*T),check(D*T);
 std::vector<bf>a(D*T),b(D*T);
 for(auto&v:s)v=1.f/(100+gen()%351);
 q.memcpy(sc,s.data(),K*4);
 for(int t=0;t<T;t++){
   for(auto&v:w)v=int(gen()%256)-128;
   q.memcpy(weights+t*P,w.data(),P).wait_and_throw();
   for(int r=0;r<8;r++)for(int i=0;i<K;i++){
     auto u=bf(std::ldexp(float(int(gen()%4097)-2048),int(gen()%24)-20));
     a[t*D+r*K+i]=u;b[t*D+(i/16)*128+r*16+i%16]=u;
   }
 }
 q.memcpy(x,a.data(),D*T*2);q.memcpy(prep,b.data(),D*T*2).wait_and_throw();
 auto graph=[&](int mode){
   sx::command_graph g(q.get_context(),q.get_device());g.begin_recording(q);
   for(int t=0;t<T;t++){
     auto *wt=weights+t*P;auto *dst=y+t*D;
     k::DenseWeights d{wt,sc,k::DenseKind::i8,K,K};
     switch(mode){
      case 0:k::b176::down<2048,16,1,0,8>(q,x+t*D,d,dst,wt);break;
// OPTIONS703
      default:throw std::invalid_argument("unknown candidate");
     }
   }
   g.end_recording();
   return g.finalize();
 };
 auto base=graph(0);
 q.fill(y,NAN,D*T);q.ext_oneapi_graph(base);q.memcpy(ref.data(),y,4*D*T).wait_and_throw();
 for(auto v:ref)if(!std::isfinite(v))throw std::runtime_error("invalid reference");
 for(int i=1;i<=modes;i++){
   auto cand=graph(i);
   int diff=0,nonfinite=0;
   for(int j=0;j<4;j++){
     q.fill(y,NAN,D*T);q.ext_oneapi_graph(j<3?cand:base);q.memcpy(check.data(),y,4*D*T).wait_and_throw();
     for(size_t p=0;p<check.size();p++){
       diff+=std::memcmp(&check[p],&ref[p],4)!=0;nonfinite+=!std::isfinite(check[p]);
     }
   }
   printf("CHECK mode=%d samples=%d diff=%d nonfinite=%d\n",i,D*T*4,diff,nonfinite);fflush(stdout);
   if(nonfinite)return 5;
   if(diff)continue;
   std::vector<double> times[2];
   for(int rep=0;rep<19;rep++)for(int j:{0,1,1,0}){
     int z=(rep&1)^j;
     auto t=steady_clock::now();
     q.ext_oneapi_graph(z?cand:base).wait_and_throw();
     if(rep>=3)times[z].push_back(duration<double,std::micro>(steady_clock::now()-t).count()/T);
   }
   for(auto&v:times)std::sort(v.begin(),v.end());
   double f=times[0][16],g=times[1][16];
   printf("TIMING mode=%d base=%.3f trial=%.3f change=%+.2f%%\n",i,f,g,100*(g/f-1));fflush(stdout);
 }
 q.wait_and_throw();
 for(auto p:alloc)sycl::free(p,q);
 puts("DONE703");
}
