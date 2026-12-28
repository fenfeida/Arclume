// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "norm651.inc"
#include "xenithium/kernels/residual/hc.hpp"
#include <dlfcn.h>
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
namespace pack96 {
namespace e=sycl::ext::intel::esimd;
class Reformat8;
struct Data {
 sycl::queue aux;
 int8_t *p;
 std::map<std::tuple<const void*,int,int>,int8_t*> matrices;
 size_t used=0;
 static constexpr size_t cap=168ull<<20;
 Data(const sycl::queue&q):aux(q.get_context(),q.get_device(),sycl::property::queue::in_order{}){
   p=static_cast<int8_t*>(sycl::aligned_alloc_device(4096,cap+4096,aux));
   if (!p)throw std::bad_alloc();
 }
 ~Data(){
   std::fprintf(stderr,"DG2 XMX hc-up94: %zu matrices, %zu MiB\n",matrices.size(),used>>20);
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
int8_t* get(sycl::queue&q,const DenseWeights&w,bf16 *&a){
  std::lock_guard<std::mutex> lk(mu);
  for (auto &d:ranks())if(d->aux.get_device()==q.get_device()&&d->aux.get_context()==q.get_context()){a=reinterpret_cast<bf16*>(d->p+Data::cap);return d->get(w);}
  ranks().push_back(std::make_unique<Data>(q));
  a=reinterpret_cast<bf16*>(ranks().back()->p+Data::cap);return ranks().back()->get(w);
}
void release(){std::lock_guard<std::mutex> lk(mu);ranks().clear();}
}
template <int N>
static inline sycl::ext::intel::esimd::simd<float,N> sigmoid_v(sycl::ext::intel::esimd::simd<float,N> x) SYCL_ESIMD_FUNCTION {
 namespace e=sycl::ext::intel::esimd;
 return e::inv(e::simd<float,N>(1.f)+e::exp(-x));
}
namespace dg2pf {
void release_native() {
  static auto orig=reinterpret_cast<void(*)()>(dlsym(RTLD_NEXT,"_ZN9xenithium7kernels5dg2pf14release_nativeEv"));
  pack96::release();
  if(orig)orig();
}
}
namespace h96 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
template<int K,int KS,int M,bool PF> class Mul177;
template<int K,int KS,int M,bool PF>
sycl::event down(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,bf16 *a96){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<Mul177<K,KS,M,PF>>(sycl::nd_range<1>(size_t(N/M)*KS,KS),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*M*32>();
    const int tile=it.get_group(0)/(8/M),rb=(it.get_group(0)%(8/M))*M,part=it.get_local_id(0);
    e::simd<float,M*8> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      auto *wb=b+size_t(tile)*(8*K)+g*512;
      auto raw=e::block_load<int8_t,512>(wb);
      e::simd<bf16,M*64> a;
#pragma unroll
      for(int r=0;r<M;r++) a.template select<64,1>(r*64)=e::block_load<bf16,64>(x+(r+rb)*K+g*64);
      if(PF&&g+1<(part+1)*(2*P)){
#pragma unroll
        for(int t=0;t<2;t++)e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(wb+512+256*t),e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
      }
#pragma unroll
      for(int j=0;j<4;j++){
        e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
        e::simd<bf16,M*16> av;
#pragma unroll
        for(int r=0;r<M;r++){
          av.template select<16,1>(r*16)=a.template select<16,1>(r*64+j*16);
        }
        // All int8 codes are representable as BF16, no rounding needed.
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        if constexpr(M==8) {
          if(j==0){
            const e::simd<float,32> lo=acc.template select<32,1>(0), hi=acc.template select<32,1>(32);
            const e::simd<bf16,64> al=av.template select<64,1>(0), ah=av.template select<64,1>(64);
            acc.template select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
            acc.template select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
          }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        } else {
          acc=mx::dpas<8,M,float,float,bf16,bf16>(acc,bv,av);
        }
      }
    }
    e::slm_block_store<float,M*8>(part*(32u*M),acc);
    e::barrier();
    for(int rr=part;rr<M;rr+=KS){
      e::simd<float,8> sum(0.f);
#pragma unroll
      for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(p*(32u*M)+rr*32u);
      sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
      if(tile<32){
        const e::simd<float,8> x0=e::simd<float,8>(e::simd<bf16,8>(sum))*0.25f;
        e::block_store<bf16,8>(a96+(tile>>1)*128+(rb+rr)*16+(tile&1)*8,e::simd<bf16,8>(x0*sigmoid_v<8>(x0)));
      }
    }
  });
}

#include "hc365.inc"
#include "hc683.inc"
class UpDg96;
sycl::event run(sycl::queue &q,const float *l,int ld,const DenseWeights &up,const bf16*xn,bf16*out,
                const int8_t *weights,bf16 *a){
   auto *sc=up.scale;
   return q.parallel_for<UpDg96>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
     e::slm_init<1024>();
     const int col=it.get_group(0),lid=it.get_local_id(0),stream=lid>>1,part=lid&1;
     const int t=stream*256+col;
     auto *b=weights+t*2048+part*1024;
     auto *aa=a+part*1024;
     e::simd<float,64> acc(0.f);
#pragma unroll 2
     for(int g=0;g<2;g++){
        auto raw=e::block_load<int8_t,512>(b+512*g);
#pragma unroll
        for(int j=0;j<4;j++){
          const auto i=g*4+j;
          auto av=e::block_load<bf16,128>(aa+i*128);
          e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
          e::simd<float,128> fv=bi;
          e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
          e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
          if(j==0){
            e::simd<float,32> lo=acc.select<32,1>(0), hi=acc.select<32,1>(32);
            e::simd<bf16,64> al=av.select<64,1>(0),ah=av.select<64,1>(64);
            acc.select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
            acc.select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
          }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }
     }
     if(part)e::slm_block_store<float,64>(stream*256u,acc);
     e::barrier();
     if(!part){
       acc+=e::slm_block_load<float,64>(stream*256u);
       const auto scale=e::block_load<float,8>(sc+t*8);
#pragma unroll
       for(int r=0;r<8;r++)acc.select<8,1>(r*8)=acc.select<8,1>(r*8)*scale;
       const e::simd<float,64> gate=e::simd<bf16,64>(acc);
       e::slm_block_store<float,64>(stream*256u,sigmoid_v<64>(gate));
     }
     e::barrier();
     e::simd<float,8> mix(0.f);
#pragma unroll
     for(int s=0;s<4;s++){
        const auto sg=e::slm_block_load<float,8>(s*256u+lid*32u);
        e::simd<float,8> v=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
        mix=sg*v+mix;
     }
     e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
   });
}
}


namespace native_pack {int8_t *get_hc367(sycl::queue &,const DenseWeights &);}
HcEvents hc_mixer_at(sycl::queue &q, const HcShape &s, RowRange own, HcState &st, const hc_bf16 *block, const HcWeights &w, const HcScratch &sc,
                     hc_bf16 *out, HcPath path, int down_ksplit, int up_ksplit, const HcPairSum *pair){
  static auto orig=reinterpret_cast<decltype(&hc_mixer_at)>(dlsym(RTLD_NEXT,"_ZN9xenithium7kernels11hc_mixer_atERN4sycl3_V15queueERKNS0_7HcShapeENS0_8RowRangeERNS0_7HcStateEPKNS2_3ext6oneapi8bfloat16ERKNS0_9HcWeightsERKNS0_9HcScratchEPSD_NS0_6HcPathEiiPKNS0_9HcPairSumE"));
  if(!orig)throw std::runtime_error("cannot find hc_mixer_at");
  if(own.lo==0 && own.rows()==8 && !pair && path==HcPath::three && s.hidden==2048 && s.streams==4 && s.lowrank==256 &&
     w.down.n==272 && w.down.k==8192 && w.down.kind==DenseKind::i8 && w.down.valid() && w.up.valid() && (!block || st.lora_ld>=260) &&
     w.up.n==8192 && w.up.k==256 && w.up.kind==DenseKind::i8 && dg2pf::model_active() &&
     (up_ksplit<=0 || up_ksplit==2) && (down_ksplit<=0 || down_ksplit==16)){
    bf16 *a=nullptr;
    const auto *b=pack96::get(q,w.up,a);
    const auto *bd=native_pack::get_hc367(q,w.down);
    if(b && bd){
      static bool once=[](){std::fprintf(stderr,"Q4_RT683 HC down B2 J256 1x8 SLM, early scale + packed activation, up 8x8\n");return true;}();
      HcEvents e;
      if(block && st.lora[st.lcur] && w.norm && st.lora_ld==272) {
          static bool log=[](){std::fprintf(stderr,"Q4_RT652 exact HC norm active\n");return true;}();
          e.norm=arc651::joined<64,false>(q,s,st.res[st.cur],block,st.lora[st.lcur],st.lora_ld,w.norm,sc.xn);
        } else e.norm=hc_combine_norm_fast(q,s,8,st.res[st.cur],block,block?st.lora[st.lcur]:nullptr,st.lora_ld,s.lowrank,w.norm,sc.xn);
      auto *lora=st.lora[st.lcur^1];
      e.down=h96::pack683<1,false,true>(q,sc.xn,w.down,lora,bd,a);
      st.lcur^=1;st.lora_ld=w.down.n;
      e.up=h96::run(q,lora,st.lora_ld,w.up,sc.xn,out,b,a);
      return e;
    }
  }
  return orig(q,s,own,st,block,w,sc,out,path,down_ksplit,up_ksplit,pair);
}
}
