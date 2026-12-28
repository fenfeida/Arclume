// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
extern "C" void *s842_next_release();
extern "C" void *s842_next_native8_run();
// A770 TP2. Immutable W8 layout for 8-row verification, based on dg2_decode.cpp.
// Keep a single fixed-size native8 arena per rank. Neither source weights nor
// the cache of another service are modified. The wide KS2 and GDN KS4 groups opt in.
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace xenithium::kernels {
using bf16=sycl::ext::oneapi::bfloat16;
#include "panel307.inc"
#include "panel363.inc"
#include "gdn_pair.inc"
namespace layout322 {
namespace e=sycl::ext::intel::esimd;
template<int B,int J,int KS> class Format;
static bool enabled(const char *name) {
  const char *v=std::getenv(name); return v && !std::strcmp(v,"1");
}
static const bool audit=enabled("Q4_AUDIT322");
using Key=std::tuple<const void*,int,int,int,int,int>;

// Independent inverse of the panel order. Decode a destination index to the
// original 16-column matrix byte offset and compare every 16-byte sub-block.
template<int B,int J,int KS>
static void verify(sycl::queue &q,const int8_t *src,const int8_t *dst,int n,int k){
  const size_t bytes=size_t(n)*k;
  std::vector<int8_t> a(bytes),b(bytes);
  q.memcpy(a.data(),src,bytes);
  q.memcpy(b.data(),dst,bytes).wait_and_throw();
  for(size_t d=0;d<bytes;d+=16){
    const size_t panel=d/(B*8*k), pi=d%(B*8*k)/J;
    const int tile=int(panel)*B+int(pi/KS)%B;
    const int ki=(pi%KS)*(8*k/KS)+int(pi/(B*KS))*J+d%J;
    const int r=(ki%128)/16, g=ki/1024, j=(ki%1024)/128;
    const size_t old=size_t(((g*(n/16)+tile/2)*8+j)*256+r*32+(tile%2)*16);
    if(old+16>bytes || std::memcmp(a.data()+old,b.data()+d,16))
      throw std::runtime_error("S322 packed weight verification failed");
  }
}

struct Arena {
  static constexpr size_t cap=size_t(960)<<20;
  sycl::queue q;
  int8_t *base;
  size_t used=0,wide=0,checked=0,gdn=0;
  std::map<Key,int8_t*> matrices;
  explicit Arena(const sycl::queue &model):q(model.get_context(),model.get_device(),
             sycl::property::queue::in_order{}) {
    base=static_cast<int8_t*>(sycl::aligned_alloc_device(4096,cap,q));
    if(!base)throw std::bad_alloc();
  }
  ~Arena(){
    std::fprintf(stderr,"Q4_PANEL325 B32 J128 KS4 N6144 matrices=%zu\n",gdn);
    std::fprintf(stderr,"Q4_PANEL322 matrices=%zu wide=%zu bytes=%zu checked=%zu\n",
                 matrices.size(),wide,used,checked);
    try {q.wait();sycl::free(base,q);} catch(...){std::fprintf(stderr,"Q4_PANEL322 release error\n");}
  }
  template<int B,int J,int KS> int8_t *get(const DenseWeights &w){
    static_assert(J>=128 && (512%J)==0);
    const int n=w.n,k=w.k;
    if(n<=0||k<=0||n%16||n%(8*B)||k%(128*KS)||!w.w)return nullptr;
    const Key key{w.w,n,k,B,J,KS};
    auto pos=matrices.find(key);
    if(pos!=matrices.end())return pos->second;
    const size_t bytes=(size_t(n)*k+4095)&~size_t(4095);
    if(bytes>cap-used)return nullptr;
    auto *dst=base+used;
    const auto *src=static_cast<const int8_t*>(w.w);
    q.parallel_for<Format<B,J,KS>>(sycl::range<1>(size_t(n)*k/256),
      [=](sycl::id<1> ix) SYCL_ESIMD_KERNEL {
        int v=int(ix[0]),j=v&7,t=(v>>3)%(n/16),g=(v>>3)/(n/16);
        auto raw=e::block_load<int8_t,256>(src+size_t(v)*256);
#pragma unroll
        for(int h=0;h<2;h++){
          e::simd<int8_t,128> b8;
#pragma unroll
          for(int r=0;r<8;r++)b8.select<16,1>(r*16)=raw.select<16,1>(r*32+h*16);
          const int tile=t*2+h, x=g*1024+j*128;
          int out=tile*(k*8)+x;
          if constexpr(B>1){
            const int part=x/(k*8/KS), local=x%(k*8/KS);
            out=(tile/B)*(B*8*k)+((local/J)*B*KS+(tile%B)*KS+part)*J+local%J;
          }
          e::block_store<int8_t,128>(dst+out,b8);
        }
      }).wait_and_throw();
    if(audit){
      verify<B,J,KS>(q,src,dst,n,k);
      checked+=size_t(n)*k;
    }
    if(audit)std::fprintf(stderr,"Q4_PACK325 n=%d k=%d b=%d j=%d ks=%d\n",n,k,B,J,KS);
    used+=bytes; wide+=(B>1); gdn+=(B==32&&J==128&&KS==4);
    matrices.emplace(key,dst);
    return dst;
  }
};
static std::mutex mu;
static auto &ranks(){
  static auto *all=new std::vector<std::unique_ptr<Arena>>();
  return *all;
}
template<int B=1,int J=128,int KS=1>
static int8_t *get(sycl::queue &q,const DenseWeights &w){
  std::lock_guard<std::mutex> lock(mu);
  for(auto &r:ranks())if(r->q.get_context()==q.get_context()&&r->q.get_device()==q.get_device())
    return r->get<B,J,KS>(w);
  ranks().emplace_back(new Arena(q));
  return ranks().back()->get<B,J,KS>(w);
}
}
namespace native_pack {
int8_t *get_hc367(sycl::queue&q,const DenseWeights&w){
  if(w.k!=8192||w.n!=272||w.kind!=DenseKind::i8||!w.valid())throw std::runtime_error("HC367 shape");
  return layout322::get<2,256,16>(q,w);
}
int8_t *get(sycl::queue&q,const DenseWeights&w){
  // The original generic kernel can decline the shape. It must never see
  // these layouts, nor create a second resident copy of the same tensor.
  if((w.k==8192 && w.n==272) || ((w.k==3072||w.k==5120)&&w.n==2048))return nullptr;
  return layout322::get<>(q,w);
}
void release(){
  {
    std::lock_guard<std::mutex> lock(layout322::mu);
    layout322::ranks().clear();
  }
  static const auto next=reinterpret_cast<decltype(&release)>(
    s842_next_release());
  if(next)next();
}
}
namespace dg2pf {
bool winpanel_native8_run(sycl::queue &q,int rows,const bf16*x,const DenseWeights&w,float*y,int ks,sycl::event&ev){
  static const auto orig=reinterpret_cast<decltype(&winpanel_native8_run)>(s842_next_native8_run());
  if(!orig)throw std::runtime_error("S322 original dispatch missing");
  static const bool on=layout322::enabled("XEN_DG2_NATIVE8");
  if(on&&rows==8&&w.k==2048&&(w.n==4608||w.n==6144)&&w.kind==DenseKind::i8&&
      w.valid()&&w.scale&&q.is_in_order()&&model_active()&&
      (ks>0?ks:dense_auto_ksplit(w.n,w.k))==2){
    if(auto *p=layout322::get<16,256,2>(q,w)){
      static bool logged=[](){std::fprintf(stderr,"Q4_PANEL322 B16 J256 KS2\n");return true;}();
      ev=w.n==4608 ? sw363::down<2048,2,1,0,4,16,256>(q,x,w,y,p)
                   : sw363::down<2048,2,4,2,4,16,256>(q,x,w,y,p);
      return true;
    }
  }
  if(on&&rows==8&&w.k==2048&&w.n==6144&&w.kind==DenseKind::i8&&
      w.valid()&&w.scale&&q.is_in_order()&&model_active()&&
      (ks>0?ks:dense_auto_ksplit(w.n,w.k))==4){
    if(auto *p=layout322::get<32,128,4>(q,w)){

      static const int select842=[](){
      const char* p=std::getenv("S842_QKV_PANEL");
      if(!p)return 0;
      char* end=nullptr;
      const long x=std::strtol(p,&end,10);
      if(!end || p==end || *end || x<0 || x>64)throw std::invalid_argument("S842_QKV_PANEL");
      std::fprintf(stderr,"S842_QKV_PANEL active=%ld\n",x);
      return int(x);
    }();
    switch(select842){
      case 0: ev=sw363::down<2048,4,2,1,8,32,128>(q,x,w,y,p); break;
      case 23: ev=gp842::input<2,2,2,3,1,0>(q,x,w,y,p); break;
      default:throw std::invalid_argument("Unavailable S842_QKV_PANEL variant");
    }
      return true;
    }
  }
  if(on&&rows==8&&w.kind==DenseKind::i8&&w.valid()&&w.scale&&q.is_in_order()&&model_active()){
    if(w.k==8192 && w.n==272 && (ks>0?ks:dense_auto_ksplit(w.n,w.k))==16){
      if(auto *p=native_pack::get_hc367(q,w)){
        ev=sw307::down<8192,16,1,0,4,2,256>(q,x,w,y,p);
        return true;
      }
    }
    if(w.n==2048 && (w.k==3072||w.k==5120) && (ks>0?ks:dense_auto_ksplit(w.n,w.k))==4){
      if(auto *p=layout322::get<64,256,4>(q,w)){
        static const bool once=[](){std::fprintf(stderr,"Q4_DRAFT367 B64 active\n");return true;}();
        (void)once;
        if(w.k==3072)ev=sw307::down<3072,4,2,0,4,64,256>(q,x,w,y,p);
        else ev=sw307::down<5120,4,2,0,4,64,256>(q,x,w,y,p);
        return true;
      }
    }
  }
  return orig(q,rows,x,w,y,ks,ev);
}
}
}

namespace xenithium::kernels {
extern "C" const int8_t *q4_panel847(sycl::queue *q,const DenseWeights*m){
 if(!m||(m->n!=2048))return nullptr;
 if(m->k==1024)return native_pack::get(*q,*m);
 if(m->k==3072||m->k==5120)return layout322::get<64,256,4>(*q,*m);
 return nullptr;
}
}

extern "C" void *s842_next_panel367(){return reinterpret_cast<void*>(&xenithium::kernels::dg2pf::winpanel_native8_run);}
