// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// DG2 / A770. Retile immutable W8 projections for native SIMD8 verification.
// Model lifetime is explicitly bounded. No entries are made for general tensors.
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <map>
#include <tuple>
#include <mutex>
#include <memory>
#include <vector>
namespace xenithium::kernels {
using bf16=sycl::ext::oneapi::bfloat16;
namespace native_pack {
namespace e=sycl::ext::intel::esimd;
class Reformat8;
struct Data {
 sycl::queue aux;
 int8_t *p;
 std::map<std::tuple<const void*,int,int>,int8_t*> matrices;
 size_t used=0;
 static constexpr size_t cap=960ull<<20;
 Data(const sycl::queue&q):aux(q.get_context(),q.get_device(),sycl::property::queue::in_order{}){
   p=static_cast<int8_t*>(sycl::aligned_alloc_device(4096,cap,aux));
   if (!p)throw std::bad_alloc();
 }
 ~Data(){
   std::fprintf(stderr,"DG2 XMX native8: %zu matrices, %zu MiB\n",matrices.size(),used>>20);
   try{aux.wait();sycl::free(p,aux);}catch(...){}
 }
 int8_t* get(const DenseWeights&w){
   int n=w.n,k=w.k;
   auto key=std::make_tuple(w.w,n,k);
   auto found=matrices.find(key);if(found!=matrices.end())return found->second;
   size_t bytes=(size_t(n)*k+4095)&~size_t(4095);
   if(used+bytes>cap)return nullptr;
   int8_t *dst=p+used;used+=bytes;
   const auto *src=static_cast<const int8_t*>(w.w);
   // Logical order [8 cols][K/16][8 adjacent k pairs][8 cols][2].
   // Each XMX thread takes consecutive 128-byte B tiles.
   aux.parallel_for<Reformat8>(sycl::range<1>(size_t(n)*k/256),[=](sycl::id<1> ix) SYCL_ESIMD_KERNEL{
     int v=int(ix[0]),j=v&7,t=(v>>3)%(n/16),g=(v>>3)/(n/16);
     e::simd<int8_t,256> raw=e::block_load<int8_t,256>(src+size_t(v)*256);
#pragma unroll
     for(int h=0;h<2;h++){
       e::simd<int8_t,128> b8;
#pragma unroll
       for(int r=0;r<8;r++)b8.select<16,1>(r*16)=raw.select<16,1>(r*32+h*16);
       e::block_store<int8_t,128>(dst+size_t(t*2+h)*(k*8)+g*1024+j*128,b8);
     }
   }).wait_and_throw();
   matrices.emplace(key,dst);
   return dst;
 }
};
static std::mutex mu;
static auto &ranks(){
  static auto* v=new std::vector<std::unique_ptr<Data>>();
  return *v;
}
int8_t* winbase_get(sycl::queue&q,const DenseWeights&w){
  std::lock_guard<std::mutex> lk(mu);
  for (auto &d:ranks())if(d->aux.get_device()==q.get_device()&&d->aux.get_context()==q.get_context())return d->get(w);
  ranks().push_back(std::make_unique<Data>(q));
  return ranks().back()->get(w);
}
void winbase_release(){std::lock_guard<std::mutex> lk(mu);ranks().clear();}
}
namespace native_pack { int8_t* get(sycl::queue&,const DenseWeights&); void release(); }
namespace native8 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
template<int K,int KS> class Wide;
template<int K,int KS>
sycl::event wide(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<Wide<K,KS>>(sycl::nd_range<1>(size_t(N/8),8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    static_assert(KS==1);
    const int tile=it.get_global_id(0); constexpr int part=0;
    e::simd<float,64> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      auto *wb=b+size_t(tile)*(8*K)+g*512;
      auto raw=e::block_load<int8_t,512>(wb);
      e::simd<bf16,512> a;
#pragma unroll
      for(int r=0;r<8;r++) a.select<64,1>(r*64)=e::block_load<bf16,64>(x+r*K+g*64);
      if(g+1<(part+1)*(2*P)){
#pragma unroll
        for(int t=0;t<2;t++)e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(wb+512+256*t),e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
      }
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
        e::simd<bf16,128> av;
#pragma unroll
        for(int r=0;r<8;r++){
          av.select<16,1>(r*16)=a.select<16,1>(r*64+j*16);
        }
        // All int8 codes are representable as BF16, no rounding needed.
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        // Break the repeated 8x8 src/dst read-suppression pattern at
        // entry to the dot group. The two 4x8 ops preserve the FMA order.
        if (j==0) {
          e::simd<float,32> lo=acc.select<32,1>(0), hi=acc.select<32,1>(32);
          e::simd<bf16,64> al=av.select<64,1>(0), ah=av.select<64,1>(64);
          acc.select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
          acc.select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
        } else {
          acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }
      }
    }

    const auto s=e::block_load<float,8>(sc+tile*8);
#pragma unroll
    for(int rr=0;rr<8;rr++) {
      const e::simd<float,8> v=acc.select<8,1>(rr*8);
      e::block_store<float,8>(out+rr*N+tile*8,e::simd<float,8>(v*s));
    }
  });
}
template<int K,int KS> class SafeDown;
template<int K,int KS>
sycl::event down(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<SafeDown<K,KS>>(sycl::nd_range<1>(size_t(N/8)*KS,KS),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*256>();
    const int tile=it.get_group(0),part=it.get_local_id(0);
    e::simd<float,64> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      auto *wb=b+size_t(tile)*(8*K)+g*512;
      auto raw=e::block_load<int8_t,512>(wb);
      e::simd<bf16,512> a;
#pragma unroll
      for(int r=0;r<8;r++) a.select<64,1>(r*64)=e::block_load<bf16,64>(x+r*K+g*64);
      if(g+1<(part+1)*(2*P)){
#pragma unroll
        for(int t=0;t<2;t++)e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(wb+512+256*t),e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
      }
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
        e::simd<bf16,128> av;
#pragma unroll
        for(int r=0;r<8;r++){
          av.select<16,1>(r*16)=a.select<16,1>(r*64+j*16);
        }
        // All int8 codes are representable as BF16, no rounding needed.
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        // Break the repeated 8x8 src/dst read-suppression pattern at
        // entry to the dot group. The two 4x8 ops preserve the FMA order.
        if (j==0) {
          e::simd<float,32> lo=acc.select<32,1>(0), hi=acc.select<32,1>(32);
          e::simd<bf16,64> al=av.select<64,1>(0), ah=av.select<64,1>(64);
          acc.select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
          acc.select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
        } else {
          acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }
      }
    }
    e::slm_block_store<float,64>(part*256u,acc);
    e::barrier();
    for(int rr=part;rr<8;rr+=KS){
      e::simd<float,8> sum(0.f);
#pragma unroll
      for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(p*256u+rr*32u);
      sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+rr*N+tile*8,sum);
    }
  });
}
}

namespace native8 { template<int K,int KS> sycl::event w181_down(sycl::queue&,const bf16*,const DenseWeights&,float*,const int8_t*); }
namespace dg2pf {
void winbase_release_native() { native_pack::release(); }
bool winbase_native8_run(sycl::queue &q,int rows,const bf16*x,const DenseWeights&w,float*y,int ks,sycl::event &ev) {
  static bool enabled=[](){const char* e=std::getenv("XEN_DG2_NATIVE8");return e&&*e=='1';}();
  if(!enabled||rows!=8||w.kind!=DenseKind::i8||!w.valid()||!w.scale||w.n<=0||w.n%16!=0||!model_active())return false;
  bool proj=w.k==2048&&w.n<=12288;
  bool hc=w.k==8192&&(w.n==272||w.n==256)&&(ks==0||ks==16);
  if(!proj&&!hc)return false;
  int step=ks>0?ks:dense_auto_ksplit(w.n,w.k);
  const bool wide=w.n==10240&&w.k==2048&&step==1;
  if(!wide&&step!=16 && step!=8 && step!=4 && step!=2)return false;
  const int8_t *b=native_pack::get(q,w);
  if(!b)return false;
  if(wide) {
    static bool once=[](){std::fprintf(stderr,"DG2-84 PLE 8 columns, split entry, no partial reductions.\n");return true;}();
    ev=native8::wide<2048,1>(q,x,w,y,b);
  } else if(hc)ev=native8::down<8192,16>(q,x,w,y,b);
  else if(step==16)ev=native8::w181_down<2048,16>(q,x,w,y,b);
  else if(step==8)ev=native8::down<2048,8>(q,x,w,y,b);
  else if(step==4)ev=native8::w181_down<2048,4>(q,x,w,y,b);
  else ev=native8::w181_down<2048,2>(q,x,w,y,b);
  return true;
}
}
}

extern "C" void *s842_next_release(){return reinterpret_cast<void*>(&xenithium::kernels::native_pack::winbase_release);}
extern "C" void *s842_next_release_native(){return reinterpret_cast<void*>(&xenithium::kernels::dg2pf::winbase_release_native);}
extern "C" void *s842_next_native8_run(){return reinterpret_cast<void*>(&xenithium::kernels::dg2pf::winbase_native8_run);}
extern "C" void *s842_next_down(){return reinterpret_cast<void*>(&xenithium::kernels::native8::down<2048,2>);}
