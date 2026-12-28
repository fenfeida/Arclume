// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "pf_restore.hpp"
extern "C" void *s842_next_pf_dense_pairable();
#include <dlfcn.h>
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

#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
namespace xenithium::kernels::dg2pf { namespace es=sycl::ext::intel::esimd; }
#include "dense714.inc"
#include "quant717.inc"
namespace xenithium::kernels::dg2pf {
// An S714 work-item consumes two 8-column by 32-byte panels. In VNNI2,
// two consecutive 16-K tiles occupy exactly one 512-byte region. The
// low and high halves of each DPAS word come from the same column.
template<int Format>
inline void pf_bytes842(const int8_t* p, es::simd<int8_t,256>& left,
                        es::simd<int8_t,256>& right) SYCL_ESIMD_FUNCTION {
  static_assert(1<=Format && Format<=3);
  auto raw842=es::block_load<int8_t,512>(p);
  es::simd<uint16_t,256> v=raw842.template bit_cast_view<uint16_t>();
  if constexpr(Format==1) {
    es::simd<uint16_t,128> x,y;
#pragma unroll
    for(int i=0;i<8;++i) {
#pragma unroll
      for(int h=0;h<2;++h) {
        x.select<8,2>(i*16+h)=v.select<8,1>(i*32+h*16);
        y.select<8,2>(i*16+h)=v.select<8,1>(i*32+h*16+8);
      }
    }
    left=x.bit_cast_view<int8_t>();
    right=y.bit_cast_view<int8_t>();
  } else if constexpr(Format==2) {
    es::simd<uint16_t,128> x,y;
#pragma unroll
    for(int h=0;h<2;++h) {
      auto vv=v.bit_cast_view<uint16_t,16,16>();
      es::simd<uint16_t,64> lo=vv.template select<8,2,8,1>(h,0).read();
      es::simd<uint16_t,64> hi=vv.template select<8,2,8,1>(h,8).read();
      x.select<64,2>(h)=lo;
      y.select<64,2>(h)=hi;
    }
    left=x.bit_cast_view<int8_t>();
    right=y.bit_cast_view<int8_t>();
  } else {
    es::simd<uint32_t,64> x,y;
#pragma unroll
    for(int i=0;i<8;++i) {
      es::simd<uint32_t,16> lo=v.select<16,1>(i*32);
      es::simd<uint32_t,16> hi=v.select<16,1>(i*32+16);
      es::simd<uint32_t,16> w=lo|(hi<<16);
      x.select<8,1>(i*8)=w.select<8,1>(0);
      y.select<8,1>(i*8)=w.select<8,1>(8);
    }
    left=x.bit_cast_view<int8_t>();
    right=y.bit_cast_view<int8_t>();
  }
}

template<int Format842,int K,int M,int N,bool Pair,int U,bool Strip,bool Tail> class vnniS8Group714;
template<int Format842,int K,int M,int N,bool Pair,int U,bool Strip,bool Tail>
static sycl::event vnnidense714(sycl::queue&q,int rows,int m,int n,int k,const int8_t*a,const int8_t*b,const float *rs,const float *cs,float *dst){
 static_assert((M==16||M==32)&&(N==16||N==32)&&M*N<=512);
 if(rows<=0||m<rows||m-rows>=4*M||(!Tail&&m!=rows)||m%(4*M)||n%(4*N*8)||k!=K)throw std::invalid_argument("S714 shape");
 // Within each work-group adjacent items are a fused pair with different columns.
 constexpr int RN=N/8,RM=M/8,L=4,W=4,GR=M*L,GC=N*W,WG=L*W,AK=Pair?128:256;
 const int groups=(m/GR)*(n/GC);
 return q.parallel_for<vnniS8Group714<Format842,K,M,N,Pair,U,Strip,Tail>>(sycl::nd_range<1>(size_t(groups*WG),WG),
  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
   const int g=int(it.get_group(0)),lid=int(it.get_local_id(0));
   const int gm=Strip?(g/8)%(m/GR):g/(n/GC);
   const int gn=Strip?(g/8/(m/GR))*8+g%8:g%(n/GC);
   const int r=gm*GR+(lid/W)*M,c=gn*GC+(lid%W)*N;
   const int8_t *ap=a+(r/64)*(64*K)+(r%64)*32+(Pair?(lid&1)*128:0);
   static_assert(N==16 && RN==2 && K%128==0);
   const int8_t *bp=b+size_t(c)*128;
   es::simd<int32_t,64> sum[RM*RN];
#pragma unroll
   for(int i=0;i<RM*RN;i++)sum[i]=0;
#pragma unroll U
   for(int p=0;p<K/32;p++){
      es::simd<int8_t,AK> aa[RM];
      es::simd<int8_t,256> bb[RN];
#pragma unroll
      for(int rr=0;rr<RM;rr++)aa[rr]=es::block_load<int8_t,AK>(ap+p*2048+rr*256);
      const int8_t *src=bp+size_t(p/4)*(n*128)+(p%4)*512;
      pf_bytes842<Format842>(src,bb[0],bb[1]);
#pragma unroll
      for(int cc=0;cc<RN;cc++){
#pragma unroll
       for(int rr=0;rr<RM;rr++){
        if constexpr(Pair)sum[cc*RM+rr]=x714::dpasw<8,8,int32_t,int8_t,int8_t>(sum[cc*RM+rr],bb[cc],aa[rr]);
        else sum[cc*RM+rr]=x714::dpas<8,8,int32_t,int32_t,int8_t,int8_t>(sum[cc*RM+rr],bb[cc],aa[rr]);
       }
      }
   }
   const auto row=es::block_load<float,M>(rs+r);
   const auto col=es::block_load<float,N>(cs+c);
#pragma unroll
   for(int rr=0;rr<M;rr++){
     es::simd<int32_t,N> ints;
#pragma unroll
     for(int cc=0;cc<RN;cc++)ints.template select<8,1>(cc*8)=sum[cc*RM+rr/8].template select<8,1>((rr%8)*8);
     const es::simd<float,N> scale=col*row[rr];
     es::simd<float,N> val=es::simd<float,N>(ints)*scale;
     if constexpr(Tail)if(r+rr>=rows)continue;
     es::block_store<float,N>(dst+(r+rr)*n+c,val);
   }
 });
}

template<int Format842,int K,int M,int N,bool Strip,bool Tail>
static sycl::event vnnirun714(sycl::queue &q,int m,int n,const int8_t *a,const int8_t*b,const float*rs,const float*cs,int8_t*scratch,float*dst){
 constexpr int L=M*4;
 const int padded=((m+L-1)/L)*L;
 if(m<1||m>2560||n>10240||(!Tail&&m!=padded))throw std::invalid_argument("vnnirun714 dimensions");
 float *tmp=reinterpret_cast<float*>(scratch+size_t(padded)*K);
 apack714<K,Tail>(q,m,padded,a,rs,scratch,tmp);
 return vnnidense714<Format842,K,M,N,true,1,Strip,Tail>(q,m,padded,n,K,scratch,b,Tail?tmp:rs,cs,dst);
}
template<int Format842,int K,int M,int N,bool Strip>
static sycl::event vnniauto714(sycl::queue &q,int m,int n,const int8_t *a,const int8_t*b,const float*rs,const float*cs,int8_t*scratch,float*dst){
 if(m%(M*4))return vnnirun714<Format842,K,M,N,Strip,true>(q,m,n,a,b,rs,cs,scratch,dst);
 return vnnirun714<Format842,K,M,N,Strip,false>(q,m,n,a,b,rs,cs,scratch,dst);
}
template<int Format842,int K,int M,int N,bool Strip,bool Tail>
static sycl::event vnnirun717(sycl::queue &q,int m,int n,const bf16 *a,int lda,int8_t *ai,float *sc,const int8_t*b,const float*cs,int8_t*scratch,float*dst){
 constexpr int L=M*4;
 const int padded=((m+L-1)/L)*L;
 if(m<1||m>2560||n>10240||(!Tail&&m!=padded)||lda<K)throw std::invalid_argument("vnnirun717 shape");
 float *tmp=reinterpret_cast<float*>(scratch+size_t(padded)*K);
 quant717<K,true>(q,m,padded,a,lda,ai,sc,scratch,tmp);
 return vnnidense714<Format842,K,M,N,true,1,Strip,Tail>(q,m,padded,n,K,scratch,b,Tail?tmp:sc,cs,dst);
}
template<int Format842,int K,int M,int N,bool Strip>
static sycl::event vnniauto717(sycl::queue &q,int m,int n,const bf16 *a,int lda,bool ready,int8_t *ai,float*sc,const int8_t*b,const float*cs,int8_t*scratch,float*dst){
 if(ready)return vnniauto714<Format842,K,M,N,Strip>(q,m,n,ai,b,sc,cs,scratch,dst);
 if(m%(M*4))return vnnirun717<Format842,K,M,N,Strip,true>(q,m,n,a,lda,ai,sc,b,cs,scratch,dst);
 return vnnirun717<Format842,K,M,N,Strip,false>(q,m,n,a,lda,ai,sc,b,cs,scratch,dst);
}

}

namespace xenithium::kernels {
#include "short384.inc"
#include "narrow387.inc"
namespace native_pack {int8_t *get_hc367(sycl::queue &,const DenseWeights &);}
namespace pack96 {int8_t *get(sycl::queue &,const DenseWeights &,sycl::ext::oneapi::bfloat16*&);}
}
namespace xenithium::kernels::dg2pf {
using bf16=sycl::ext::oneapi::bfloat16;

using dt=dnnl::memory::data_type;
using Tag=dnnl::memory::format_tag;
using Md=dnnl::memory::desc;
using MatKey=std::tuple<int,int,int>;
using WKey=std::tuple<const void*,int,int>;
constexpr size_t kWork631=32u<<20;
// Select the same deterministic primitive. Very large workspaces remain library-managed.
static dnnl::matmul::primitive_desc select631(const dnnl::engine &e,const Md &src,const Md &wei,const Md &dst,Md &temporary,size_t &bytes){
 dnnl::primitive_attr attr;attr.set_deterministic(true);
 attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
 auto pd=dnnl::matmul::primitive_desc(e,src,wei,dst,attr);
 temporary=pd.scratchpad_desc();
 bytes=temporary.get_size();
 if(bytes<=kWork631)return pd;
 attr.set_scratchpad_mode(dnnl::scratchpad_mode::library);
 return dnnl::matmul::primitive_desc(e,src,wei,dst,attr);
}
struct Primitive {
  Md src,wei,dst,temporary631; size_t bytes631=0;
  dnnl::matmul mm;
  Primitive(const dnnl::engine &e,int m,int n,int k):
    src({m,k},dt::s8,Tag::ab),wei({k,n},dt::s8,Tag::ba),dst({m,n},dt::s32,Tag::ab),
    mm(select631(e,src,wei,dst,temporary631,bytes631)) {}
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
  Md src,wei,dst,temporary631; size_t bytes631=0;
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
    auto pd=select631(e,src,wei,dst,temporary631,bytes631);
    if(std::string(pd.impl_info_str()).find("ref")!=std::string::npos)throw std::runtime_error("DG2 BF16 matrix did not select optimized primitive");
    mm=dnnl::matmul(pd);
  }
};

// S699: weighted BF16 gate output directly from oneDNN, in the existing gate buffer.
// Unavailable or slow reference primitives fall back to S411.
struct Gate699{
  Md src,wei,out,col,temporary631; size_t bytes631=0;
  dnnl::matmul mm;
  bool ready=false;
  Gate699(const dnnl::engine &e,int m){
    constexpr int k=256,n=8192;
    using dims=dnnl::memory::dims;
    src=Md({m,k},dt::bf16,dims{k,1});wei=Md({k,n},dt::bf16,Tag::ba);
    out=Md({m,n},dt::bf16,dims{n,1});col=Md({n},dt::f32,Tag::a);
    dnnl::primitive_attr attr;attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    attr.set_deterministic(true);attr.set_scales_mask(DNNL_ARG_WEIGHTS,2);
    try{
      auto pd=dnnl::matmul::primitive_desc(e,src,wei,out,attr,true);
      if(!pd||std::string(pd.impl_info_str()).find("ref")!=std::string::npos)return;
      temporary631=pd.scratchpad_desc();
      bytes631=temporary631.get_size();
      if(bytes631>kWork631)return;
      mm=dnnl::matmul(pd);ready=true;
    }catch(const dnnl::error&ex){if(ex.status!=dnnl_unimplemented)throw;}
  }
};

struct Dev {
  struct Local842 {
    sycl::queue owner;
    int family, n, k;
    bf16 *slot;
    size_t size;
    unsigned *error=nullptr;
    uint64_t count=0, checked=0;
  };
  std::vector<Local842> slots842;

    size_t direct_calls842[6]={};
  std::map<int,Gate699> g699;
  unsigned *bad699=nullptr;
  uint64_t calls699=0,values699=0;
  void *pool631[2]={};
  size_t used631=0;
  std::map<BKey,BPrimitive> bp;
  std::map<WKey,bf16*> wide;
  size_t bcalls=0;
  unsigned *bad698=nullptr;
  uint64_t inv698[6]={},rows698[6]={},values698=0;
  unsigned *bad436=nullptr;
  uint64_t values436=0,calls436=0;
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
    for(auto& item:slots842){
      unsigned bad=0;
      try{
        if(item.error){
          item.owner.memcpy(&bad,item.error,sizeof(bad)).wait_and_throw();
          sycl::free(item.error,item.owner);
        }else item.owner.wait_and_throw();
      }catch(...){
        bad=0xffffffffu;
      }
      std::fprintf(stderr,"S842_PF_RESTORE f=%d n=%d k=%d bytes=%zu count=%llu checked=%llu bad=%u\n",
        item.family,item.n,item.k,item.size,
        (unsigned long long)item.count,(unsigned long long)item.checked,bad);
    }

    if(direct_calls842[0]||direct_calls842[1]||direct_calls842[2]||
       direct_calls842[3]||direct_calls842[4]||direct_calls842[5])
      std::fprintf(stderr,"S842_PF_VNNI format=%d cap=%zu used=%zu calls=%zu,%zu,%zu,%zu,%zu,%zu\n",
        2,cap,used,direct_calls842[0],direct_calls842[1],direct_calls842[2],
        direct_calls842[3],direct_calls842[4],direct_calls842[5]);
    size_t total=0,over=0,max_size=0,nonzero=0;
    auto count=[&](const auto &store){
      for(const auto &entry:store) {
        size_t n=entry.second.bytes631;
        if(n){++nonzero;if(n>kWork631)++over;else total+=n;max_size=std::max(n,max_size);}
      }
    };
    count(bp);count(primitives);
    if(std::getenv("Q4_SUM207")){
      size_t n=0;
      auto show=[&](const auto &store,const char *name){
       for(const auto &[key,val]:store)if(val.bytes631 && n++<64)
          std::fprintf(stderr,"Q4_SIZES632 %s m=%d n=%d k=%d bytes=%zu\n",
            name,std::get<0>(key),std::get<1>(key),std::get<2>(key),val.bytes631);
      };
      show(bp,"bf16");show(primitives,"s8");
    }
    std::fprintf(stderr,"Q4_WORK632 raw=%zu max=%zu nonzero=%zu library=%zu reserved=%zu uses=%zu\n",
      total,max_size,nonzero,over,(size_t(!!pool631[0])+size_t(!!pool631[1]))*kWork631,used631);
    std::fprintf(stderr,"DG2 BF16: %zu calls, %zu shapes, %zu expanded matrices\n",bcalls,bp.size(),wide.size());
    std::fprintf(stderr,"DG2 XMX: %zu calls, %zu shapes, %zu matrices, %zu MiB including scratch, fallback %zu\n",
      calls,primitives.size(),cached.size(),used>>20,miss);
    if(inv698[3]+inv698[4]+inv698[5])std::fprintf(stderr,
       "Q4_MAT716 n1024=%llu/%llu n4608=%llu/%llu k512=%llu/%llu\n",
       inv698[3],rows698[3],inv698[4],rows698[4],inv698[5],rows698[5]);
    if(inv698[0]+inv698[1]+inv698[2])std::fprintf(stderr,
       "Q4_MAT698 n2048=%llu/%llu n6144=%llu/%llu n10240=%llu/%llu\n",
       inv698[0],rows698[0],inv698[1],rows698[1],inv698[2],rows698[2]);
    if(bad698)try{
       unsigned bad=~0u;
       q.memcpy(&bad,bad698,sizeof(bad)).wait_and_throw();
       std::fprintf(stderr,"Q4_PROOF698 values=%llu bad=%u\n",values698,bad);
       sycl::free(bad698,q);
    }catch(...){std::fputs("Q4_PROOF698 error\n",stderr);}
    if(calls699)std::fprintf(stderr,"Q4_GATE699 calls=%llu values=%llu shapes=%zu\n",calls699,values699,g699.size());
    if(bad699)try{
       unsigned bad=~0u;
       q.memcpy(&bad,bad699,sizeof(bad)).wait_and_throw();
       std::fprintf(stderr,"Q4_PROOF699 values=%llu bad=%u\n",values699,bad);
       sycl::free(bad699,q);
    }catch(...){std::fputs("Q4_PROOF699 error\n",stderr);}
    if(bad436) try{
        unsigned bad=~0u;
        q.memcpy(&bad,bad436,sizeof(bad)).wait_and_throw();
        std::fprintf(stderr,"Q4_PROOF436 calls=%llu values=%llu bad=%u\n",
            (unsigned long long)calls436,(unsigned long long)values436,bad);
        sycl::free(bad436,q);
    }catch(...){std::fputs("Q4_PROOF436 error\n",stderr);}
    try{q.wait();for(auto p:pool631)if(p)sycl::free(p,q);sycl::free(mem,q);}catch(...){}
  }
  int8_t *repack(const DenseWeights &w,bool panel698);
};
static std::mutex lock;
static std::vector<std::unique_ptr<Dev>> &devices(){
  static std::vector<std::unique_ptr<Dev>> v;
  return v;
}
struct BatchPair236 {
  std::unique_ptr<sycl::queue> alternate[2];
  bool active=false;
};
static BatchPair236 &queues236(){static BatchPair236 z;return z;}
// All calls hold the model's existing lock. No cross-stream reuse, and no release before the final queue wait.
template<typename P>
static void attach631(Dev &d,const P &p,std::unordered_map<int,dnnl::memory> &args){
 const size_t n=p.bytes631;
 if(!n || n>kWork631)return;
 if(!d.q.is_in_order() || d.q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)
   throw std::logic_error("S631 requires the original ordered prefill stream");
 auto &buf=d.pool631[queues236().active?1:0];
 if(!buf)buf=sycl::aligned_alloc_device(4096,kWork631,d.q);
 if(!buf)throw std::runtime_error("S631 scratch allocation failed");
 auto block=dnnl::sycl_interop::make_memory(p.temporary631,d.e,dnnl::sycl_interop::memory_kind::usm,buf);
 if(!args.emplace(DNNL_ARG_SCRATCHPAD,std::move(block)).second)throw std::logic_error("S631 duplicate scratchpad");
 ++d.used631;
}
extern "C" void q4_switch236(sycl::queue *a,sycl::queue *b,bool enter){
  std::lock_guard<std::mutex> l(lock);
  auto &z=queues236();
  if(z.active==enter)throw std::logic_error("236 unpaired queue transition");
  sycl::queue* qs[2]={a,b};
  std::unique_ptr<dnnl::stream> st[2];
  Dev *pd[2]={};
  for(int c=0;c<2;c++){
    auto &q=*qs[c];
    auto &alt=z.alternate[c];
    if(!alt){
      alt=std::make_unique<sycl::queue>(q.get_context(),q.get_device(),sycl::property_list{
        sycl::property::queue::in_order(),sycl::ext::intel::property::queue::no_immediate_command_list()});
      std::fprintf(stderr,"Q4_BATCH236 new rank=%d\n",c);
    }
    if(!q.is_in_order() || !alt->is_in_order() || q.get_device()!=alt->get_device() || q.get_context()!=alt->get_context())
      throw std::logic_error("236 queue mismatch");
    for(auto &dev:devices())if(dev->q==q){
       pd[c]=dev.get();st[c]=std::make_unique<dnnl::stream>(dnnl::sycl_interop::make_stream(dev->e,*alt));break;
    }
  }
  for(int c=0;c<2;c++){
    auto &q=*qs[c];std::swap(q,*z.alternate[c]);
    if(pd[c]){pd[c]->st=std::move(*st[c]);pd[c]->q=q;}
  }
  z.active=enter;
}
bool model_active(){return active_model.load(std::memory_order_relaxed);}
void begin_model(){
  std::fprintf(stderr,"DG2-240 only S8 row path at 16, BF16 threshold unchanged\n");
  if (active_model.exchange(true)) throw std::runtime_error("only one active DG2 weight cache is supported");
}
void reset(){
  active_model.store(false);
  release_native();
  std::lock_guard<std::mutex> l(lock);
  const bool held = !devices().empty();
  devices().clear();
  queues236()=BatchPair236{};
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
static void original698(sycl::queue&q,const DenseWeights&w,int8_t *dst){
  const int n=w.n,k=w.k;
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
}
int8_t *Dev::repack(const DenseWeights &w,bool panel698){
  const int n=w.n,k=w.k;
  WKey key{w.w,panel698?-n:n,k};
  auto f=cached.find(key);if(f!=cached.end())return f->second;
  size_t bytes=(size_t(n)*k+4095)&~size_t(4095);
  if(used+bytes>cap){miss++;return nullptr;}
  int8_t *dst=mem+used;used+=bytes;
  if(panel698 && k==512)wpack714<512>(q,n,static_cast<const int8_t*>(w.w),dst);
  else if(panel698)wpack714<2048>(q,n,static_cast<const int8_t*>(w.w),dst);
  else original698(q,w,dst);
  cached.emplace(key,dst);
  return dst;
}
#include "us342.inc"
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


static unsigned restoreMask842(){
  static const unsigned mask=[](){
    const char* env=std::getenv("S842_PF_RESTORE");
    if(!env)return 0u;
    char* end=nullptr;
    long v=std::strtol(env,&end,10);
    if(end==env || *end || v<0 || v>63)throw std::invalid_argument("S842_PF_RESTORE");
    return static_cast<unsigned>(v);
  }();
  return mask;
}
template<bool Raw>class RestoreVerify842;
template<bool Raw>
static bf16 *uncached842(Dev& d,const DenseWeights &w,int family){
  if(family<0 || family>=6 || d.used<Dev::scratch || d.used>d.cap ||
     !d.q.is_in_order() || d.q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)
    throw std::logic_error("invalid ordered queue or arena for temporary BF16 expansion");
  const int n=w.n,k=w.k,padded=Raw&&n==272?1280:n;
  const size_t size=(size_t(padded)*k*2+4095)&~size_t(4095);
  Dev::Local842* item=nullptr;
  for(auto &view:d.slots842)if(view.family==family && view.n==n && view.k==k && view.owner==d.q){
    item=&view;break;
  }
  if(!item){
    if(size>d.cap-d.used)throw std::runtime_error("W8 expansion arena is too small");
    bf16* ptr=reinterpret_cast<bf16*>(d.mem+d.used);
    d.slots842.push_back({d.q,family,n,k,ptr,size});
    item=&d.slots842.back();
    d.used+=size;
    if(padded>n)d.q.memset(ptr+size_t(n)*k,0,size_t(padded-n)*k*2);
  }
  auto* dst=item->slot;
  if(item->size!=size || reinterpret_cast<const int8_t*>(dst)<d.mem+Dev::scratch ||
     reinterpret_cast<const int8_t*>(dst)+size>d.mem+d.used)
    throw std::logic_error("invalid weight buffer range");
  if constexpr(Raw)s842restore::unpack<true,2,0>(d.q,n,k,w.w,dst);
  else s842restore::unpack<false,1,0>(d.q,n,k,w.w,dst);
  ++item->count;
  static bool verify=[](){const char *s=std::getenv("S842_RESTORE_CHECK");return s&&s[0]=='1';}();
  if(verify){
    if(!item->error){
      item->error=sycl::malloc_device<unsigned>(1,d.q);
      if(!item->error)throw std::bad_alloc();
      d.q.memset(item->error,0,sizeof(unsigned));
    }
    auto *error=item->error;
    auto *src16=static_cast<const uint16_t*>(w.w);
    auto *src8=static_cast<const int8_t*>(w.w);
    item->checked+=size_t(padded)*k;
    d.q.parallel_for<RestoreVerify842<Raw>>(sycl::range<1>(size_t(padded)*k),[=](sycl::id<1> tid){
      const int row=int(tid[0])/k,col=int(tid[0])%k;
      uint16_t expected=0;
      if(row<n){
        const auto addr=((col/128)*(n/16)+row/16)*2048+(col/16%8)*256+(col/2%8)*32+(row%16)*2+col%2;
        if constexpr(Raw)expected=src16[addr];
        else expected=sycl::bit_cast<uint16_t>(bf16(float(src8[addr])));
      }
      if(expected!=sycl::bit_cast<uint16_t>(dst[tid[0]])){
        sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
             sycl::access::address_space::global_space>(*error).fetch_or(1u);
      }
    });
  }
  return dst;
}
class UnpackB16;
static bf16 *plain_bf(Dev &d,const DenseWeights &w){
  int n=w.n,k=w.k;
    if(restoreMask842()){
    const int group842=k==2048?(n==272?0:n==640?1:-1):-1;
    if(group842>=0 && ((1u<<group842)&restoreMask842()))return uncached842<true>(d,w,group842);
  }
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
    if(restoreMask842()){
    const int group842=k==256&&n==8192?2:k==8192&&(n==272||n==256)?3:
      k==2048&&(n==272||n==256)?4:k==5120&&n==2048?5:-1;
    if(group842>=0 && ((1u<<group842)&restoreMask842()))return uncached842<false>(d,w,group842);
  }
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
class Proof436;
template<int STRIDE>class Trim436;
template<int STRIDE>
static sycl::event trim436(sycl::queue &q,int m,int ld,float *dst,const float *src){
 return q.parallel_for<Trim436<STRIDE>>(sycl::range<1>(size_t(m)*17),[=](sycl::id<1> ii) SYCL_ESIMD_KERNEL{
    const int row=ii[0]/17,col=(ii[0]%17)*16;
    es::block_store<float,16>(dst+size_t(row)*ld+col,es::block_load<float,16>(src+size_t(row)*STRIDE+col));
 });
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
class GateProof699;
bool gate699(sycl::queue &q,int m,const DenseWeights &w,const bf16 *a,bf16 *gates){
  if(arena_mib()<=128 || m<64 || m>2560 || !w.valid() || w.kind!=DenseKind::i8 ||
      w.k!=256 || w.n!=8192 || !w.scale || !a || !gates || !q.is_in_order() ||
      q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)return false;
  std::lock_guard<std::mutex> l(lock);
  auto &d=device(q);
  auto &p=d.g699.try_emplace(m,d.e,m).first->second;
  if(!p.ready)return false;
  auto *weight=wide(d,w);if(!weight)return false;
  auto mk=[&](const Md &md,const void *data){
    return dnnl::sycl_interop::make_memory(md,d.e,dnnl::sycl_interop::memory_kind::usm,const_cast<void*>(data));
  };
  std::unordered_map<int,dnnl::memory> args{
    {DNNL_ARG_SRC,mk(p.src,a)},{DNNL_ARG_WEIGHTS,mk(p.wei,weight)},
    {DNNL_ARG_ATTR_SCALES|DNNL_ARG_WEIGHTS,mk(p.col,w.scale)},{DNNL_ARG_DST,mk(p.out,gates)}};
  attach631(d,p,args);
  dnnl::sycl_interop::execute(p.mm,d.st,args);
  ++d.bcalls;++d.calls699;d.values699+=size_t(m)*8192;
  static bool proof=std::getenv("Q4_SUM207")!=nullptr;
  if(proof){
    constexpr int k=256,n=8192;
    static_assert(size_t(2560)*8192*4<=Dev::scratch);
    if(!d.bad699){
      d.bad699=sycl::malloc_device<unsigned>(1,q);
      if(!d.bad699)throw std::runtime_error("S699 proof allocation");
      q.memset(d.bad699,0,sizeof(unsigned));
    }
    auto *ref=reinterpret_cast<float*>(d.mem);
    BKey key{m,n,k,k,n,1};
    auto &old=d.bp.try_emplace(key,d.e,m,n,k,k,n,1).first->second;
    std::unordered_map<int,dnnl::memory> prev{
      {DNNL_ARG_SRC,mk(old.src,a)},{DNNL_ARG_WEIGHTS,mk(old.wei,weight)},{DNNL_ARG_DST,mk(old.dst,ref)}};
    attach631(d,old,prev);dnnl::sycl_interop::execute(old.mm,d.st,prev);
    auto *bad=d.bad699;auto *scale=w.scale;
    q.parallel_for<GateProof699>(sycl::range<1>(size_t(m)*n),[=](sycl::id<1> j){
      int i=j[0];
      bf16 gold=bf16(ref[i]*scale[i%n]);
      if(!sycl::isfinite(float(gates[i]))||sycl::bit_cast<uint16_t>(gates[i])!=sycl::bit_cast<uint16_t>(gold)){
        sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
          sycl::access::address_space::global_space> a(*bad);
        a.fetch_or(1u);
      }
    });
  }
  return true;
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
  attach631(d,p,args);
  dnnl::sycl_interop::execute(p.mm,d.st,args);
  ++d.bcalls;
  return true;
}


namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
template<int K,int KS> class ShortHC130;
template<int K,int KS>
sycl::event hc130(sycl::queue &q,const bf16 *x,const DenseWeights&w,const PfOut&o,const int8_t *b,int m,int lda){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;float *out=o.f32;bf16*dst=o.b16;
  const int ld=o.ld?o.ld:N;
  const int tiles=N/8, blocks=(m+7)/8;
  return q.parallel_for<ShortHC130<K,KS>>(sycl::nd_range<1>(size_t(tiles)*KS*blocks,KS),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    const int gid=it.get_group(0);
    const int tile=gid/blocks,part=it.get_local_id(0),r0=(gid%blocks)*8;
    e::simd<float,64> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      // The reduction uses four partials. The physical layout uses
      // sixteen. Map each 64-element K step independently to its address.
      const int off=tile/2*2*(K*8)+((tile%2)*16+g/8)*256+(g%8)*512*32;
      e::simd<int8_t,512> raw;
      raw.select<256,1>(0)=e::block_load<int8_t,256>(b+off);
      raw.select<256,1>(256)=e::block_load<int8_t,256>(b+off+256*32);
      e::simd<bf16,512> a;
#pragma unroll
      for(int r=0;r<8;r++) a.select<64,1>(r*64)=e::block_load<bf16,64>(x+((r0+r<m)?r0+r:r0)*lda+g*64);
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
    // Preserve each of the four original K=2048 chains; the caller does the sum.
#pragma unroll
    for(int r=0;r<8;r++)if(r0+r<m){
      e::simd<float,8> v=acc.select<8,1>(r*8);
      if constexpr(KS>1){
        e::block_store<float,8>(out+(part*m+r0+r)*ld+tile*8,v);
      }else{
        v*=e::block_load<float,8>(sc+tile*8);
        e::block_store<bf16,8>(dst+(r0+r)*ld+tile*8,e::simd<bf16,8>(v));
      }
    }
  });
}

bool brun(sycl::queue &q,int m,const DenseWeights &w,const bf16 *a,int lda,const PfOut &o,
          int ks,const PfA8 *a8,sycl::event &ev){
  static bool enable=[](){const char *s=std::getenv("XEN_DG2_HC");return s&&s[0]=='1';}();
  static bool upgrade=[](){const char *s=std::getenv("XEN_DG2_BPROJ");return s&&s[0]=='1';}();
  if(enable && m>=1 && m<128 && arena_mib()>128 && ks==1 &&
     w.k==2048 && (w.n==272 || (w.n==640 && m<64)) && w.kind==DenseKind::bf16 &&
     w.valid() && a && (!a8||!a8->q) && lda==2048 && (!o.ld||o.ld==w.n) &&
     o.f32 && !o.b16 && q.is_in_order() &&
     q.ext_oneapi_get_state()==sycl::ext::oneapi::experimental::queue_state::executing){
    static const bool msg388=std::fputs("Q4_BF388 direct small BF16\n",stderr)>=0;(void)msg388;
    ev=narrow387::run<4,16,4,false>(q,m,w.n,a,lda,static_cast<const bf16*>(w.w),o.f32,w.n);
    return true;
  }
  if(enable && m>=1 && m<64 && arena_mib()>128 && ks==1 &&
     w.k==256 && w.n==8192 && w.kind==DenseKind::i8 && w.valid() &&
     w.scale && a && (!a8||!a8->q) && lda==256 && (!o.ld||o.ld==8192) &&
     o.b16 && !o.f32 && q.is_in_order() &&
     q.ext_oneapi_get_state()==sycl::ext::oneapi::experimental::queue_state::executing){
    bf16 *unused=nullptr;
    if(auto b=pack96::get(q,w,unused)){
      static const bool msg385=std::fputs("Q4_HC385 short up packed 4x8\n",stderr)>=0;(void)msg385;
      ev=short384::run<4,0,8,false>(q,m,a,b,w.scale,o.b16);
      return true;
    }
  }
  if(enable && m>=1 && m<64 && arena_mib()>128 && w.kind==DenseKind::i8 && w.valid() && w.scale && a &&
     (!a8||!a8->q) && lda>=w.k && (!o.ld||(o.ld>=w.n && o.ld%8==0)) &&
     q.is_in_order() && q.ext_oneapi_get_state()==sycl::ext::oneapi::experimental::queue_state::executing){
    if(ks==4 && w.k==8192 && w.n==272 && o.f32 && !o.b16){
      if(auto b=native_pack::get_hc367(q,w)){
        static bool once=[](){std::fprintf(stderr,"DG2-367 short HC DOWN, original four partials\n");return true;}();
        if(m<16){
           static const bool used389=std::fputs("Q4_HCD389 four partials m<16\n",stderr)>=0;(void)used389;
         }
         ev=hc130<8192,4>(q,a,w,o,b,m,lda);return true;
      }
    }
  }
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
  // Only the two verified row counts on the original 2048-stride source.
  // The repacked weight keeps the 1280-column bound for every fallback.
  const int nn=pad?(lda==2048 && m==1280?704:lda==2048 && m==1024?832:1280):n;
  const bool thin436=pad && nn!=1280;
  if(thin436){
    static const bool msg=std::fputs("Q4_PF436 router narrow pad\n",stderr)>=0;(void)msg;
  }
  int ldc=pad?nn:(ks==1&&!raw?n:ld);
  BKey key{m,nn,k,lda,ldc,ks};
  auto it=d.bp.try_emplace(key,d.e,m,nn,k,lda,ldc,ks).first;
  auto &p=it->second;
  auto mk=[&](const Md &md,const void *data){
    return dnnl::sycl_interop::make_memory(md,d.e,dnnl::sycl_interop::memory_kind::usm,const_cast<void*>(data));
  };
  float *z=(ks==1&&!raw)||pad?reinterpret_cast<float*>(d.mem):o.f32;
  std::unordered_map<int,dnnl::memory> args{
    {DNNL_ARG_SRC,mk(p.src,a)},{DNNL_ARG_WEIGHTS,mk(p.wei,weight)},{DNNL_ARG_DST,mk(p.dst,z)}};
  attach631(d,p,args);
  ev=dnnl::sycl_interop::execute(p.mm,d.st,args);
  if(thin436){
    if(std::getenv("Q4_SUM207")){
      // The execution stream and q are the same in-order queue. Do not wait
      // inside a layer or borrow other layers' scratch beyond this call.
      static_assert(Dev::scratch>=2*64u*1024*1024 && 1280*1280*sizeof(float)<64u*1024*1024);
      auto *ref=reinterpret_cast<float*>(d.mem+(64u<<20));
      auto &p0=d.bp.try_emplace(BKey{m,1280,k,lda,1280,ks},d.e,m,1280,k,lda,1280,ks).first->second;
      if(!d.bad436){
        d.bad436=sycl::malloc_device<unsigned>(1,q);
        if(!d.bad436)throw std::bad_alloc();
        q.memset(d.bad436,0,sizeof(unsigned));
      }
      std::unordered_map<int,dnnl::memory> args0{
        {DNNL_ARG_SRC,mk(p0.src,a)},{DNNL_ARG_WEIGHTS,mk(p0.wei,weight)},{DNNL_ARG_DST,mk(p0.dst,ref)}};
      attach631(d,p0,args0);
      dnnl::sycl_interop::execute(p0.mm,d.st,args0);
      auto bad=d.bad436;
      q.parallel_for<Proof436>(sycl::range<1>(size_t(m)*272),[=](sycl::id<1> ii){
        auto r=ii[0]/272,c=ii[0]%272;
        auto x=sycl::bit_cast<unsigned>(z[r*nn+c]),y=sycl::bit_cast<unsigned>(ref[r*1280+c]);
        if(x!=y || (x&0x7f800000u)==0x7f800000u)
          sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
              sycl::access::address_space::global_space>(*bad).fetch_or(1u);
      });
      d.calls436++;d.values436+=uint64_t(m)*272;
    }
    ev=nn==704?trim436<704>(q,m,ld,o.f32,z):trim436<832>(q,m,ld,o.f32,z);
  }else if(pad)ev=trim_router(q,m,ld,o.f32,z);
  if(ks==1&&!raw) ev=o.f32?scale_b<false>(q,m,n,z,w.scale,o):scale_b<true>(q,m,n,z,w.scale,o);
  ++d.bcalls;
  return true;
}

class Proof698;
class ZeroPad410;
bool candidate(sycl::queue &q,int m,const DenseWeights &w,const PfA8 *a8) {
  return arena_mib()>128 && m>=1 && w.kind==DenseKind::i8 && w.valid() && w.n%32==0 && w.k%128==0 &&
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
  const bool panel698=m<=2560&&((k==2048&&(n==2048||n==6144||n==10240||n==4608||n==1024))
    ||(k==512&&n==2048))
    &&o.f32&&(!o.ld||o.ld==n)&&(reinterpret_cast<uintptr_t>(o.f32)%4==0);
  static const unsigned direct_mask842=[](){
   const char *p=std::getenv("S842_PF_SOURCE");
   if(!p||!*p)return 0u;
   char *end=nullptr;
   unsigned long v=std::strtoul(p,&end,10);
   if(*end||v>63)throw std::invalid_argument("S842_PF_SOURCE expects 0..63");
   return unsigned(v);
 }();
 const int shape842=k==512?5:n==4608?4:n==1024?3:n==2048?0:n==6144?1:2;
 const bool direct842=panel698 && (direct_mask842&(1u<<shape842));
 int8_t *weight=direct842 ? nullptr:d.repack(w,panel698);
 const int8_t *panel842=direct842?static_cast<const int8_t*>(w.w):weight;
 if(!panel842)return false;
 if(direct842) {
    if((uintptr_t(panel842)&15u) || n%512 || n>10240 || !q.is_in_order())
        throw std::logic_error("S842 direct prefill layout");
    ++d.direct_calls842[shape842];
 }
 if(panel698){
    const int i=shape842;
    ++d.inv698[i];d.rows698[i]+=m;
    if(k==512){
      if(m>=512)ev=direct842?vnniauto717<2,512,32,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32):auto717<512,32,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32);
      else ev=direct842?vnniauto717<2,512,16,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32):auto717<512,16,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32);
    }else if((n==4608&&m>64)||(n==1024&&m>=768))
      ev=direct842?vnniauto717<2,2048,32,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32):auto717<2048,32,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32);
    else if(n>=2048&&m>=1024&&(n!=2048||m>=2048))
      ev=direct842?vnniauto717<2,2048,32,16,true>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32):auto717<2048,32,16,true>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32);
    else ev=direct842?vnniauto717<2,2048,16,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32):auto717<2048,16,16,false>(q,m,n,a,lda,a8->ready,a8->q,a8->s,panel842,w.scale,d.mem,o.f32);
    static bool proof=std::getenv("Q4_SUM207")!=nullptr || (std::getenv("S842_PF_CHECK") && std::string(std::getenv("S842_PF_CHECK"))=="1");
    if(!proof){++d.calls;return true;}
    // Recreate clean row-major quantization for an independent reference.
    if(!a8->ready)pf_a8_quantize(q,m,a,lda,k,*a8);
    if(!d.bad698){
      d.bad698=sycl::malloc_device<unsigned>(1,q);
      if(!d.bad698)throw std::runtime_error("S698 proof allocation");
      q.memset(d.bad698,0,sizeof(unsigned));
    }
    // In-order after dense697. 100 MiB of S32 + at most 20 MiB of
    // reordered reference weights + at most 32 KiB of short input padding.
    constexpr size_t work=100ull<<20;
    if(size_t(m<16?16:m)*n*4>work||work+size_t(k)*n+size_t(k)*16>Dev::scratch)
      throw std::logic_error("S698 comparison bounds");
    weight=d.mem+work;
    original698(q,w,weight);
  }
  if(m<16){
    static const bool used390=std::fputs("Q4_TQ390 exact scaled s32 m<16\n",stderr)>=0;(void)used390;
  }
  if(!panel698&&!a8->ready)pf_a8_quantize(q,m,a,lda,k,*a8);
  int mm=m;
  void *input=a8->q;
  // The last bytes are free until the next operation in this same in-order queue.
  // No user or model row outside [0,m) is accessed. Only the s32 dot is padded.
  constexpr int rows410=16;
  if(m<rows410 && k<=8192 && k%128==0 && n<=65536 && size_t(rows410)*(size_t(n)*4+k)<=Dev::scratch){
    const auto *src=reinterpret_cast<const int8_t*>(a8->q);
    auto *tmp=d.mem+Dev::scratch-size_t(rows410)*k;
    mm=rows410;
    input=tmp;
    q.parallel_for<ZeroPad410>(sycl::range<1>(size_t(mm)*k/128),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL{
      const int at=int(it[0])*128;
      es::simd<int8_t,128> x(0);
      if(at<m*k)x=es::block_load<int8_t,128>(src+at);
      es::block_store<int8_t,128>(tmp+at,x);
    });
    if(m<16){
      static const bool used410=std::fputs("Q4_PAD410 to 16 exact live rows\n",stderr)>=0;
      (void)used410;
    }
  }
  auto key=MatKey{mm,n,k};
  auto it=d.primitives.try_emplace(key,d.e,mm,n,k).first;
  auto &p=it->second;
  auto mk=[&](const Md &md,void *data){
    return dnnl::sycl_interop::make_memory(md,d.e,dnnl::sycl_interop::memory_kind::usm,data);
  };
  std::unordered_map<int,dnnl::memory> args{
    {DNNL_ARG_SRC,mk(p.src,input)},
    {DNNL_ARG_WEIGHTS,mk(p.wei,weight)},
    {DNNL_ARG_DST,mk(p.dst,d.mem)}};
  attach631(d,p,args);
  dnnl::sycl_interop::execute(p.mm,d.st,args);
  auto *z=reinterpret_cast<const int32_t*>(d.mem);
  if(panel698){
    auto *bad=d.bad698;auto *out=o.f32;
    auto *col=w.scale;auto *row=a8->s;
    d.values698+=size_t(m)*n;
    ev=q.parallel_for<Proof698>(sycl::range<1>(size_t(m)*n),[=](sycl::id<1> j){
      int i=j[0];
      float gold=float(z[i])*(col[i%n]*row[i/n]);
      if(!sycl::isfinite(out[i])||sycl::bit_cast<uint32_t>(out[i])!=sycl::bit_cast<uint32_t>(gold)){
        sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
             sycl::access::address_space::global_space> a(*bad);
        a.fetch_or(1u);
      }
    });
    ++d.calls;
    return true;
  }
  if(n%64==0&&n<=65536&&m<=2560&&size_t(o.ld?o.ld:n)*m<=0x7fffffff&&
     (reinterpret_cast<uintptr_t>(o.b16)%4)==0){
    static const bool first=[](){std::fprintf(stderr,"Q4_US345 row major exact scale 64\n");return true;}();
    (void)first;
    ev=o.f32?us342<false,64,1,3>(q,m,n,z,a8->s,w.scale,o):us342<true,64,1,3>(q,m,n,z,a8->s,w.scale,o);
  }else{
    ev=o.f32?unscale<false>(q,m,n,z,a8->s,w.scale,o):unscale<true>(q,m,n,z,a8->s,w.scale,o);
  }
  ++d.calls;
  return true;
}
} // namespace xenithium::kernels::dg2pf

namespace xenithium::kernels {
bool pf_dense_pairable(int m,const DenseWeights &w0,const DenseWeights &w1,bool a8_0,bool a8_1){
  // For small unpartitioned rows, separating the two projections allows
  // the same quantizer and int32 dot backend as the larger shared experts.
  if(m>0 && m<128 && !a8_0 && a8_1 && w0.kind==DenseKind::bf16 && w0.n==272 &&
     w0.k==2048 && w1.kind==DenseKind::i8 && w1.n==1024 && w1.k==2048 &&
     w0.valid() && w1.valid()){
    static const bool msg=std::fputs("Q4_SHARED388 independent dense\n",stderr)>=0;(void)msg;
    return false;
  }
  static const auto orig=reinterpret_cast<decltype(&pf_dense_pairable)>(s842_next_pf_dense_pairable());
  if(!orig)throw std::runtime_error("missing pf_dense_pairable");
  return orig(m,w0,w1,a8_0,a8_1);
}
}
