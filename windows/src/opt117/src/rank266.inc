// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

#include <memory>
#include <mutex>
#include <stdexcept>
#include <cstring>
namespace rk266 {
using namespace xenithium::kernels;
struct Cached {
 sycl::queue aux;
 const void*key{};
 const float*s{};
 void* base=nullptr;
 Work p{};Aux a{};
 Cached(sycl::queue&q,const DenseWeights&w):aux(q.get_context(),q.get_device(),sycl::property::queue::in_order{}),key(w.w),s(w.scale) {
  constexpr size_t bytes=size_t(V)*W/2+V*G*4+W*8+G*8*4+8*128*4+512+512;
  std::vector<int8_t> raw(V*W);std::vector<float>sc(V);
  aux.memcpy(raw.data(),w.w,raw.size());aux.memcpy(sc.data(),s,sc.size()*4).wait_and_throw();
  for(float v:sc)if(!std::isfinite(v)||v<0.f||v>1024.f){std::fprintf(stderr,"Q4_RK266 rejected scale\n");return;}
  std::vector<u8>low(V*W/2);std::vector<float>alpha(V*G);
  pack(raw.data(),sc.data(),low.data(),alpha.data());
  for(float v:alpha)if(!std::isfinite(v))return;
  auto* b=static_cast<u8*>(sycl::aligned_alloc_device(4096,bytes,aux));
  if(!b){std::fprintf(stderr,"Q4_RK266 no space, keep original\n");return;}
  base=p.w=b;b+=low.size();
  p.ws=reinterpret_cast<float*>(b);b+=V*G*4;
  p.a=b;b+=W*8;
  p.as=reinterpret_cast<float*>(b);b+=G*8*4;
  a.max=reinterpret_cast<float*>(b);b+=8*128*4;
  a.cut=p.cut=reinterpret_cast<float*>(b);b+=512;
  a.unsafe=p.unsafe=reinterpret_cast<uint32_t*>(b);b+=512;
  if(b-p.w!=bytes)throw std::logic_error("bad quant buffer size");
  try{aux.memcpy(p.w,low.data(),low.size());aux.memcpy(p.ws,alpha.data(),alpha.size()*4).wait_and_throw();}
  catch(...){aux.wait();sycl::free(base,aux);base=nullptr;throw;}
  std::fprintf(stderr,"Q4_RK266 active draft only, scratch=%zu\n",bytes);
 }
 ~Cached(){if(base)try{aux.wait_and_throw();sycl::free(base,aux);}catch(...){}}
};
static auto& cache(){static auto*c=new std::vector<std::unique_ptr<Cached>>;return *c;}
static Cached* get(sycl::queue&q,const DenseWeights&w) {
 static std::mutex lock;
 std::lock_guard<std::mutex> guard(lock);
 auto &z=cache();
 for(auto&c:z)if(c->key==w.w&&c->s==w.scale&&c->aux.get_device()==q.get_device()&&c->aux.get_context()==q.get_context())return c.get();
 if(z.size()>=2)return nullptr;
 try{z.emplace_back(new Cached(q,w));return z.back().get();}
 catch(std::bad_alloc&){std::fprintf(stderr,"Q4_RK266 host allocation failed\n");return nullptr;}
}
}
namespace xenithium::kernels::dg2pf {
void reset(){
 static auto orig=reinterpret_cast<decltype(&reset)>(dlsym(RTLD_NEXT,"_ZN9xenithium7kernels5dg2pf5resetEv"));
 if(!orig)throw std::runtime_error("reset missing");
 rk266::cache().clear();orig();
}
bool native8_run(sycl::queue &q,int rows,const bf16*x,const DenseWeights&w,float*y,int ks,sycl::event&ev){
 static auto orig=reinterpret_cast<decltype(&native8_run)>(dlsym(RTLD_NEXT,"_ZN9xenithium7kernels5dg2pf11native8_runERN4sycl3_V15queueEiPKNS3_3ext6oneapi8bfloat16ERKNS0_12DenseWeightsEPfiRNS3_5eventE"));
 static const int goal=[](){auto*s=std::getenv("Q4_DRAFT266");return s?std::atoi(s):0;}();
 if(!orig)throw std::runtime_error("native8_run missing");
 if(goal>=32&&goal<=112&&w.n==rk266::V&&w.k==2048&&rows==8&&w.kind==DenseKind::i8&&w.valid()&&w.scale&&q.is_in_order()&&model_active()&&(ks<=0||ks==1)){
   auto c=rk266::get(q,w);
   if(c&&c->base){
     rk266::act(q,x,c->p);
     rk266::coarse<0>(q,c->p,y);
     rk266::threshold(q,y,c->a,goal);
     ev=rk266::rerank<8>(q,x,w,y,c->a);
     return true;
   }
 }
 return orig(q,rows,x,w,y,ks,ev);
}
}
