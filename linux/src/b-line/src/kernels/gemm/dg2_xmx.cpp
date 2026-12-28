// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Qwen4 / A770. Cache an immutable transposed view of W8 dense weights,
// reuse the exact row quantizer, multiply s8 x s8 -> s32 on XMX, then
// apply scales in the reference order. Only in-order, single-stream queues.
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <tuple>
#include <map>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <cstdio>
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include <vector>
#include <string>

namespace xenithium::kernels::dg2pf {
using bf16=sycl::ext::oneapi::bfloat16;
namespace es=sycl::ext::intel::esimd;
using dt=dnnl::memory::data_type;
using Tag=dnnl::memory::format_tag;
using Md=dnnl::memory::desc;
using MatKey=std::tuple<int,int,int>;
using WKey=std::tuple<const void*,int,int>;
struct Primitive {
  Md src,wei,dst;
  dnnl::matmul mm;
  Primitive(const dnnl::engine &e,int m,int n,int k):
    src({m,k},dt::s8,Tag::ab),wei({k,n},dt::s8,Tag::ba),dst({m,n},dt::s32,Tag::ab),
    mm([&](){dnnl::primitive_attr attr; attr.set_deterministic(true); return dnnl::matmul::primitive_desc(e,src,wei,dst,attr);}()) {}
};
// Transposed immutable weights are keyed by device pointer. Never let
// arbitrary tensor calls with short-lived buffers populate this cache.
static std::atomic<bool> active_model{false};
static int arena_mib(){
  if (!active_model.load(std::memory_order_relaxed)) return 0;
  static int mib=[](){const char *s=std::getenv("XEN_DG2_XMX_MIB");return s?std::clamp(atoi(s),0,2400):0;}();
  return mib;
}

using BKey=std::tuple<int,int,int,int,int,int>;
struct BPrimitive{
  Md src,wei,dst;
  dnnl::matmul mm;
  BPrimitive(const dnnl::engine &e,int m,int n,int k,int lda,int ld,int ks){
    using dims=dnnl::memory::dims;
    if(ks==1){
      src=Md({m,k},dt::bf16,dims{lda,1});wei=Md({k,n},dt::bf16,Tag::ba);
      dst=Md({m,n},dt::f32,dims{ld,1});
    }else{
      const int kp=k/ks;
      src=Md({ks,m,kp},dt::bf16,dims{kp,lda,1});wei=Md({ks,kp,n},dt::bf16,dims{kp,1,k});
      dst=Md({ks,m,n},dt::f32,dims{int64_t(m)*ld,ld,1});
    }
    dnnl::primitive_attr attr;attr.set_deterministic(true);
    auto pd=dnnl::matmul::primitive_desc(e,src,wei,dst,attr);
    if(std::string(pd.impl_info_str()).find("ref")!=std::string::npos)throw std::runtime_error("DG2 BF16 matrix did not select optimized primitive");
    mm=dnnl::matmul(pd);
  }
};

struct Dev {
  std::map<BKey,BPrimitive> bp;
  std::map<WKey,bf16*> wide;
  size_t bcalls=0;
  sycl::queue q;
  dnnl::engine e;
  dnnl::stream st;
  std::map<MatKey,Primitive> primitives;
  std::map<WKey,int8_t*> cached;
  int8_t *mem=nullptr;
  size_t cap=0,used=0,calls=0,miss=0;
  static constexpr size_t scratch=128ull<<20;
  Dev(sycl::queue &queue):q(queue),e(dnnl::sycl_interop::make_engine(q.get_device(),q.get_context())),
   st(dnnl::sycl_interop::make_stream(e,q)){
    cap=static_cast<size_t>(arena_mib())<<20;
    mem=static_cast<int8_t*>(sycl::aligned_alloc_device(4096,cap,q));
    if(!mem)throw std::runtime_error("DG2 XMX scratch allocation failed");
    used=scratch;
  }
  ~Dev(){
    std::fprintf(stderr,"DG2 BF16: %zu calls, %zu shapes, %zu expanded matrices\n",bcalls,bp.size(),wide.size());
    std::fprintf(stderr,"DG2 XMX: %zu calls, %zu shapes, %zu matrices, %zu MiB including scratch, fallback %zu\n",
      calls,primitives.size(),cached.size(),used>>20,miss);
    try{q.wait();sycl::free(mem,q);}catch(...){}
  }
  int8_t *repack(const DenseWeights &w);
};
static std::mutex lock;
static std::vector<std::unique_ptr<Dev>> &devices(){
  static std::vector<std::unique_ptr<Dev>> v;
  return v;
}
bool model_active(){return active_model.load(std::memory_order_relaxed);}
void begin_model(){
  if (active_model.exchange(true)) throw std::runtime_error("only one active DG2 weight cache is supported");
}
void reset(){
  active_model.store(false);
  release_native();
  std::lock_guard<std::mutex> l(lock);
  const bool held = !devices().empty();
  devices().clear();
  // Release SYCL contexts before Level Zero unload, including on W8A8-only runs.
  if (held) {
    int before=0;
    if (dnnl_get_primitive_cache_capacity(&before)==dnnl_success && before>0) {
      if(dnnl_set_primitive_cache_capacity(0)!=dnnl_success)
        std::fprintf(stderr,"DG2: unable to clear oneDNN LRU\n");
      else {
        dnnl_set_primitive_cache_capacity(before);
        std::fprintf(stderr,"DG2: oneDNN LRU released\n");
      }
    }
  }
}
static Dev &device(sycl::queue &q){
  for(auto &d:devices()) if(d->q==q)return *d;
  devices().push_back(std::make_unique<Dev>(q));
  return *devices().back();
}
class ReorderW;
int8_t *Dev::repack(const DenseWeights &w){
  const int n=w.n,k=w.k;
  WKey key{w.w,n,k};
  auto f=cached.find(key);if(f!=cached.end())return f->second;
  size_t bytes=(size_t(n)*k+4095)&~size_t(4095);
  if(used+bytes>cap){miss++;return nullptr;}
  int8_t *dst=mem+used;used+=bytes;
  const auto *src=static_cast<const int8_t*>(w.w);
  int tiles=n/16;
  // Packed VNNI-2: [K/128][N/16][8][8][16][2].
  q.parallel_for<ReorderW>(sycl::range<1>(size_t(n)*k/16),[=](sycl::id<1> ix){
    int v=int(ix[0]);
    int i=v&15, t=(v>>4)%tiles, j=(v>>4)/tiles;
    size_t off=(size_t(j/8)*tiles+t)*2048+(j&7)*256+i*2;
    sycl::vec<int8_t,16> vec;
#pragma unroll
    for(int r=0;r<8;r++){vec[2*r]=src[off+r*32];vec[2*r+1]=src[off+r*32+1];}
    reinterpret_cast<sycl::vec<int8_t,16>*>(dst)[size_t(16*t+i)*(k/16)+j]=vec;
  });
  cached.emplace(key,dst);
  return dst;
}
template<bool B16> class Unscale;
template<bool B16>
static sycl::event unscale(sycl::queue &q,int m,int n,const int32_t *z,const float *row,const float*col,const PfOut &o) {
  float *f=o.f32;bf16 *b=o.b16;
  const int ld=o.ld?o.ld:n;
  return q.parallel_for<Unscale<B16>>(sycl::range<1>(size_t(m)*n/32),[=](sycl::id<1> ii) SYCL_ESIMD_KERNEL{
    int v=int(ii[0])*32;int r=v/n,c=v%n;
    es::simd<int32_t,32> acc=es::block_load<int32_t,32>(z+v);
    // Current DG2 AOT baseline combines the two scales first. Keep this
    // translation unit under precise FP to pin the multiplication order.
    const es::simd<float,32> scale=es::block_load<float,32>(col+c)*row[r];
    es::simd<float,32> val=es::simd<float,32>(acc)*scale;
    if constexpr(B16) es::block_store<bf16,32>(b+size_t(r)*ld+c,es::simd<bf16,32>(val));
    else es::block_store<float,32>(f+size_t(r)*ld+c,val);
  });
}

class UnpackB16;
static bf16 *plain_bf(Dev &d,const DenseWeights &w){
  int n=w.n,k=w.k;
  WKey key{w.w,n,k};
  auto f=d.wide.find(key);if(f!=d.wide.end())return f->second;
  const int padded=n==272?1280:n;
  size_t bytes=(size_t(padded)*k*2+4095)&~size_t(4095);
  if(d.used+bytes>d.cap){d.miss++;return nullptr;}
  bf16 *dst=reinterpret_cast<bf16*>(d.mem+d.used);d.used+=bytes;
  if(padded>n)d.q.memset(dst+size_t(n)*k,0,size_t(padded-n)*k*2);
  auto *src=static_cast<const bf16*>(w.w);
  int tiles=n/16;
  d.q.parallel_for<UnpackB16>(sycl::range<1>(size_t(n)*k/16),[=](sycl::id<1> ix){
    int v=int(ix[0]);int i=v&15,t=(v>>4)%tiles,j=(v>>4)/tiles;
    size_t off=(size_t(j/8)*tiles+t)*2048+(j&7)*256+i*2;
    const size_t row=size_t(16*t+i)*k+j*16;
#pragma unroll
    for(int r=0;r<8;r++){
      dst[row+r*2]=src[off+r*32];dst[row+r*2+1]=src[off+r*32+1];
    }
  });
  d.wide.emplace(key,dst);return dst;
}
class ExpandW;
static bf16 *wide(Dev &d,const DenseWeights &w){
  const int n=w.n,k=w.k;
  WKey key{w.w,n,k};
  auto f=d.wide.find(key);if(f!=d.wide.end())return f->second;
  size_t bytes=(size_t(n)*k*2+4095)&~size_t(4095);
  if(d.used+bytes>d.cap){d.miss++;return nullptr;}
  bf16 *dst=reinterpret_cast<bf16*>(d.mem+d.used);d.used+=bytes;
  const auto *src=static_cast<const int8_t*>(w.w);
  int tiles=n/16;
  d.q.parallel_for<ExpandW>(sycl::range<1>(size_t(n)*k/16),[=](sycl::id<1> ix){
    int v=int(ix[0]);int i=v&15,t=(v>>4)%tiles,j=(v>>4)/tiles;
    size_t off=(size_t(j/8)*tiles+t)*2048+(j&7)*256+i*2;
    const size_t row=size_t(16*t+i)*k+j*16;
#pragma unroll
    for(int r=0;r<8;r++){
      dst[row+r*2]=bf16(float(src[off+r*32]));dst[row+r*2+1]=bf16(float(src[off+r*32+1]));
    }
  });
  d.wide.emplace(key,dst);
  return dst;
}
class CopyRouter;
static sycl::event trim_router(sycl::queue &q,int m,int ld,float *dst,const float *src){
 return q.parallel_for<CopyRouter>(sycl::range<1>(size_t(m)*17),[=](sycl::id<1> ii) SYCL_ESIMD_KERNEL{
    const int row=ii[0]/17,col=(ii[0]%17)*16;
    es::block_store<float,16>(dst+size_t(row)*ld+col,es::block_load<float,16>(src+size_t(row)*1280+col));
 });
}
template<bool B16> class ScaleBs;
template<bool B16>
static sycl::event scale_b(sycl::queue &q,int m,int n,const float *z,const float*col,const PfOut &o) {
  float *f=o.f32;bf16 *b=o.b16;const int ld=o.ld?o.ld:n;
  return q.parallel_for<ScaleBs<B16>>(sycl::range<1>(size_t(m)*n/16),[=](sycl::id<1> ii) SYCL_ESIMD_KERNEL{
    const int v=int(ii[0])*16,r=v/n,c=v%n;
    es::simd<float,16> val=es::block_load<float,16>(z+v)*es::block_load<float,16>(col+c);
    if constexpr(B16) es::block_store<bf16,16>(b+size_t(r)*ld+c,es::simd<bf16,16>(val));
    else es::block_store<float,16>(f+size_t(r)*ld+c,val);
  });
}
bool up_dot(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, float *partial){
  // One BF16 dot, one per-column scale, then the gate's mandatory BF16
  // rounding and four-stream sigmoid mix, without a separate gate tensor.
  if (arena_mib()<=128 || m<64 || !w.valid() || w.kind!=DenseKind::i8 || w.k!=256 ||
      w.n!=8192 || !q.is_in_order() ||
      q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)return false;
  std::lock_guard<std::mutex> l(lock);
  auto &d=device(q);
  auto *weight=wide(d,w); if(!weight)return false;
  constexpr int n=8192,k=256,h=2048;
  BKey key{m,n,k,k,n,1};
  auto &p=d.bp.try_emplace(key,d.e,m,n,k,k,n,1).first->second;
  auto mk=[&](const Md &md,const void *data){
    return dnnl::sycl_interop::make_memory(md,d.e,dnnl::sycl_interop::memory_kind::usm,const_cast<void*>(data));
  };
  std::unordered_map<int,dnnl::memory> args{
    {DNNL_ARG_SRC,mk(p.src,a)},{DNNL_ARG_WEIGHTS,mk(p.wei,weight)},{DNNL_ARG_DST,mk(p.dst,partial)}};
  dnnl::sycl_interop::execute(p.mm,d.st,args);
  ++d.bcalls;
  return true;
}


bool brun(sycl::queue &q,int m,const DenseWeights &w,const bf16 *a,int lda,const PfOut &o,
          int ks,const PfA8 *a8,sycl::event &ev){
  static bool enable=[](){const char *s=std::getenv("XEN_DG2_HC");return s&&s[0]=='1';}();
  static bool upgrade=[](){const char *s=std::getenv("XEN_DG2_BPROJ");return s&&s[0]=='1';}();
  bool raw=upgrade && w.kind==DenseKind::bf16 && ks==1 && w.k==2048 && (w.n==640 || w.n==272) && o.f32;
  if(!enable || arena_mib()<=128 || (a8 && a8->q) || m<64 || !w.valid() || !a || (!raw && w.kind!=DenseKind::i8) ||
     !q.is_in_order() || q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)return false;
  int n=w.n,k=w.k,ld=o.ld?o.ld:n;
  bool up=k==256&&n==8192&&ks==1,down=k==8192&&(n==272||n==256)&&ks==4;
  bool router=k==2048&&(n==256||n==272)&&ks==1;
  bool draft=upgrade && k==5120 && n==2048 && ks==1;
  if(!(up||down||router||raw||draft)||lda<k||ld<n||ld%16 || (ks>1&&!o.f32) || (o.f32!=nullptr)==(o.b16!=nullptr) ||
     (ks==1 && size_t(m)*n*4>Dev::scratch))return false;
  std::lock_guard<std::mutex> l(lock);
  auto &d=device(q);
  auto *weight=raw?plain_bf(d,w):wide(d,w);if(!weight)return false;
  // N=272 usually selects a split-K kernel, changing router scores near a tie.
  const bool pad=raw && n==272;
  const int nn=pad?1280:n;
  int ldc=pad?1280:(ks==1&&!raw?n:ld);
  BKey key{m,nn,k,lda,ldc,ks};
  auto it=d.bp.try_emplace(key,d.e,m,nn,k,lda,ldc,ks).first;
  auto &p=it->second;
  auto mk=[&](const Md &md,const void *data){
    return dnnl::sycl_interop::make_memory(md,d.e,dnnl::sycl_interop::memory_kind::usm,const_cast<void*>(data));
  };
  float *z=(ks==1&&!raw)||pad?reinterpret_cast<float*>(d.mem):o.f32;
  std::unordered_map<int,dnnl::memory> args{
    {DNNL_ARG_SRC,mk(p.src,a)},{DNNL_ARG_WEIGHTS,mk(p.wei,weight)},{DNNL_ARG_DST,mk(p.dst,z)}};
  ev=dnnl::sycl_interop::execute(p.mm,d.st,args);
  if(pad)ev=trim_router(q,m,ld,o.f32,z);
  if(ks==1&&!raw) ev=o.f32?scale_b<false>(q,m,n,z,w.scale,o):scale_b<true>(q,m,n,z,w.scale,o);
  ++d.bcalls;
  return true;
}

bool candidate(sycl::queue &q,int m,const DenseWeights &w,const PfA8 *a8) {
  return arena_mib()>128 && m>=64 && w.kind==DenseKind::i8 && w.valid() && w.n%32==0 && w.k%128==0 &&
    a8 && a8->q && a8->s && a8->row && size_t(m)*w.n*4<=Dev::scratch && q.is_in_order() &&
    q.ext_oneapi_get_state()==sycl::ext::oneapi::experimental::queue_state::executing;
}
bool run(sycl::queue &q,int m,const DenseWeights &w,const bf16 *a,int lda,const PfOut &o,
         const PfA8 *a8,sycl::event &ev) {
  if(!candidate(q,m,w,a8))return false;
  if(!a || lda<w.k || (o.ld && (o.ld<w.n||o.ld%16)) || (o.f32!=nullptr)==(o.b16!=nullptr))return false;
  std::lock_guard<std::mutex> l(lock);
  auto &d=device(q);
  const int n=w.n,k=w.k;
  auto *weight=d.repack(w);if(!weight)return false;
  if(!a8->ready)pf_a8_quantize(q,m,a,lda,k,*a8);
  auto key=MatKey{m,n,k};
  auto it=d.primitives.try_emplace(key,d.e,m,n,k).first;
  auto &p=it->second;
  auto mk=[&](const Md &md,void *data){
    return dnnl::sycl_interop::make_memory(md,d.e,dnnl::sycl_interop::memory_kind::usm,data);
  };
  std::unordered_map<int,dnnl::memory> args{
    {DNNL_ARG_SRC,mk(p.src,a8->q)},
    {DNNL_ARG_WEIGHTS,mk(p.wei,weight)},
    {DNNL_ARG_DST,mk(p.dst,d.mem)}};
  dnnl::sycl_interop::execute(p.mm,d.st,args);
  auto *z=reinterpret_cast<const int32_t*>(d.mem);
  ev=o.f32?unscale<false>(q,m,n,z,a8->s,w.scale,o):unscale<true>(q,m,n,z,a8->s,w.scale,o);
  ++d.calls;
  return true;
}
} // namespace xenithium::kernels::dg2pf

