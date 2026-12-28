// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

// A host-side descriptor lasts only for one call to submit_step. The device
// kernels capture explicit pointers into the same model-owned allocations
// as before. An accepted receipt is consumed exactly once, by the very next
// mixer of this card. There is no map shared across graphs, queues or models.
#include <optional>
#include <stdexcept>
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/moe/moe.hpp"
namespace xenithium::kernels {
struct MoENorm842 {
    int mode=0, next=-1, count=0;
    sycl::queue* queue=nullptr;
    const HcShape* shape=nullptr;
    hc_bf16 *res=nullptr, *block=nullptr, *xn=nullptr;
    const hc_bf16 *weight=nullptr;
    const float* inj=nullptr;
    int ld=0;
    std::optional<sycl::event> ready;
    void bind(int m,int layer,sycl::queue& q,const HcShape& s,const HcState& st,
              const HcWeights& w,const HcScratch& sc,hc_bf16* out){
        if(ready || !out || st.lora_ld!=272 || !st.residual() || !st.down_out() ||
           !w.norm || !sc.xn || !q.is_in_order() || (m!=2 && m!=5) || layer<1)
            throw std::logic_error("S842 joined MoE descriptor");
        mode=m;next=layer;queue=&q;shape=&s;res=st.residual();block=out;xn=sc.xn;
        weight=w.norm;inj=st.down_out();ld=st.lora_ld;
    }
    void check(int layer,sycl::queue& q,const HcShape& s,const HcState& st,
               const HcWeights& w,const HcScratch& sc,const hc_bf16* result)const{
        if(!ready || layer!=next || &q!=queue || &s!=shape || st.residual()!=res ||
           st.down_out()!=inj || w.norm!=weight || sc.xn!=xn || result!=block ||
           st.lora_ld!=ld || !q.is_in_order() || (mode!=2 && mode!=5))
            throw std::logic_error("S842 joined MoE receipt identity mismatch");
    }
};
MoeEvents moe_then_norm842(sycl::queue&,const MoeShape&,int,const moe_bf16*,const MoeWeights&,
                           const MoeScratch&,const MoeWire*,int,moe_bf16*,int,int,const MoeCpuLink*,MoENorm842*,const int32_t*);
HcEvents hc_after_norm842(sycl::queue&,const HcShape&,RowRange,HcState&,const hc_bf16*,const HcWeights&,
                          const HcScratch&,hc_bf16*,HcPath,int,int,const HcPairSum*,MoENorm842*,int);
}
extern "C" void *s842_next_release_native();
extern "C" void *s842_next_hc_mixer_at();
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
  static auto orig=reinterpret_cast<void(*)()>(s842_next_release_native());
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
template<int T> class UpWin842;
template<int T>
sycl::event up842(sycl::queue &q,const float *l,int ld,const DenseWeights &up,const bf16*xn,bf16*out,
                const int8_t *weights,bf16 *a){
   auto *sc=up.scale;
   return q.parallel_for<UpWin842<T>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
     e::slm_init<2048>();
     const int col=it.get_group(0),lid=it.get_local_id(0),stream=lid>>1,part=lid&1;
     const int t=stream*256+col;
     auto *b=weights+t*2048+part*1024;
     auto *aa=a+part*1024;
     e::simd<float,32> weights842;
     e::simd<bf16,32> input842;
     if constexpr (T>2) {
#pragma unroll
     for(int h842=0;h842<4;++h842) {
       weights842.template select<8,1>(8*h842)=e::block_load<float,8>(sc+2048*h842+8*col);
       input842.template select<8,1>(8*h842)=e::block_load<bf16,8>(xn+(4*lid+h842)*2048+8*col);
     }
     }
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
     if constexpr (T<=2) {
#pragma unroll
     for(int h842=0;h842<4;++h842) {
       weights842.template select<8,1>(8*h842)=e::block_load<float,8>(sc+2048*h842+8*col);
       input842.template select<8,1>(8*h842)=e::block_load<bf16,8>(xn+(4*lid+h842)*2048+8*col);
     }
     }
     if constexpr ((T&1)!=0) {
       e::slm_block_store<float,64>(256u*lid,acc);
     } else {
#pragma unroll
       for(int row=0;row<8;++row)
         e::slm_block_store<float,8>(256u*row+128u*part+32u*stream,acc.template select<8,1>(8*row));
     }
     e::barrier();
     e::simd<float,32> low842,high842;
     if constexpr ((T&1)!=0) {
#pragma unroll
       for(int h842=0;h842<4;++h842) {
         low842.template select<8,1>(8*h842)=e::slm_block_load<float,8>(512u*h842+32u*lid);
         high842.template select<8,1>(8*h842)=e::slm_block_load<float,8>(512u*h842+32u*lid+256u);
       }
     } else {
       low842=e::slm_block_load<float,32>(256u*lid);
       high842=e::slm_block_load<float,32>(256u*lid+128u);
     }
     const e::simd<float,32> gate842=e::simd<bf16,32>((low842+high842)*weights842);
     auto values842=sigmoid_v<32>(gate842);
     e::simd<float,8> mix(0.f);
#pragma unroll
     for(int h842=0;h842<4;++h842) {
       const e::simd<float,8> factor=values842.template select<8,1>(8*h842);
       const e::simd<float,8> v=input842.template select<8,1>(8*h842);
       mix=factor*v+mix;
     }
     e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
   });
}
template<int M,int G,int U,int D,int Order,int Paired,int Mix> class Paired842;
template<int M,int G,int U,int D,int Order,int Paired,int Mix>
sycl::event paired842(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,bf16 *a96){
  constexpr int K=8192, KS=16, B=2, J=256, N=272;
  constexpr bool Early=true;
  static_assert(M==8 || M==4 || M==2);
  static_assert(!Mix || M==8);
  static_assert(!D || D<=M);
  constexpr int P=K/128/KS, Pair=Paired?2:1, R=M/Pair;
  static_assert(D==0 || D==1 || D==2 || D==4);
  const float *sc=w.scale;
  return q.parallel_for<Paired842<M,G,U,D,Order,Paired,Mix>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*Pair),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*M*32*Pair>();
    const int side=it.get_local_id(0)%Pair, part=it.get_local_id(0)/Pair;
    const int linear=it.get_group(0)*Pair+side;
    static_assert(Paired && (M==4 || M==8));
    const int tile=Order?linear%(N/8):it.get_group(0)/(8/M)*2+side;
    const int rb=(Order?linear/(N/8):it.get_group(0)%(8/M))*M;
    const unsigned area=side*KS*M*32u;
    e::simd<float,8> scale;
    if constexpr(Early) scale=e::block_load<float,8>(sc+tile*8);
    e::simd<float,M*8> acc(0.f);
    constexpr int L=G*16;
    static_assert(G==2||G==4);
    const int offset=tile/B*B*(8*K)+(tile%B*KS+part)*J;
#pragma unroll U
    for(int chunk=0;chunk<512/L;chunk++){
      e::simd<int8_t,128*G> raw;
#pragma unroll
      for(int i=0;i<G/2;i++)
        raw.template select<256,1>(i*256)=e::block_load<int8_t,256>(b+offset+(chunk*G/2+i)*256*B*KS);
      e::simd<bf16,R*L> a;
#pragma unroll
      for(int r=0;r<R;r++) {
        const int row=Mix==1?(r/2*4+side*2+r%2):r+side*R;
        a.template select<L,1>(r*L)=e::block_load<bf16,L>(x+(rb+row)*K+part*512+chunk*L);
      }
#pragma unroll
      for(int j=0;j<G;j++){
        const e::simd<int8_t,128> bi=raw.template select<128,1>(j*128);
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        const e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        e::simd<bf16,R*16> av;
#pragma unroll
        for(int r=0;r<R;r++)av.template select<16,1>(r*16)=a.template select<16,1>(r*L+j*16);
        if constexpr(Mix==0){
          acc=mx::dpasw<8,M,float,bf16,bf16>(acc,bv,av);
        }else if(Mix==1 || j==0) {
#pragma unroll
          for(int v=0;v<2;v++){
            const e::simd<float,32> prev=acc.template select<32,1>(32*v);
            e::simd<bf16,32> h;
            if constexpr(Mix==1)h=av.template select<32,1>(32*v);
            else {
#pragma unroll
              for(int r=0;r<2;r++)
                h.template select<16,1>(16*r)=e::block_load<bf16,16>(x+(rb+v*4+2*side+r)*K+part*512+chunk*L+j*16);
            }
            acc.template select<32,1>(32*v)=mx::dpasw<8,4,float,bf16,bf16>(prev,bv,h);
          }
        }else acc=mx::dpasw<8,8,float,bf16,bf16>(acc,bv,av);
      }
    }
    if constexpr(D==0) {
      e::slm_block_store<float,M*8>(area+part*(32u*M),acc);
    } else {
#pragma unroll
      for(int row=0;row<M;row+=D){
        const e::simd<float,D*8> tmp=acc.template select<D*8,1>(row*8);
        e::slm_block_store<float,D*8>(area+(row*KS+part*D)*32u,tmp);
      }
    }
    e::barrier();
    if(part<M) {
      const int rr=part;
      e::simd<float,8> sum(0.f);
      if constexpr(D==0) {
#pragma unroll
        for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(area+p*(32u*M)+rr*32u);
      } else {
        constexpr int A=8/D;
        const unsigned offset=area+(rr/D*D*KS)*32u;
#pragma unroll
        for(int p=0;p<KS;p+=A){
          auto vals=e::slm_block_load<float,64>(offset+p*D*32u);
#pragma unroll
          for(int j=0;j<A;j++)sum+=vals.template select<8,1>((j*D+rr%D)*8);
        }
      }
      if constexpr(Early) sum*=scale;
      else sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
      if(tile<32){
        const e::simd<float,8> x0=e::simd<float,8>(e::simd<bf16,8>(sum))*0.25f;
        e::block_store<bf16,8>(a96+(tile>>1)*128+(rb+rr)*16+(tile&1)*8,e::simd<bf16,8>(x0*sigmoid_v<8>(x0)));
      }
    }
  });
}


template<int G,int U,bool Mix> class Mul831;
template<int G,int U,bool Mix>
sycl::event pack831(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b,bf16 *a96){
  constexpr int K=8192, KS=16, M=8, B=2, J=256, N=272, D=1;
  constexpr bool Paired=false, Early=true;
  constexpr int P=K/128/KS, Pair=Paired?2:1, R=M/Pair;
  static_assert(D==0 || D==1 || D==2 || D==4);
  const float *sc=w.scale;
  return q.parallel_for<Mul831<G,U,Mix>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*Pair),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*M*32*Pair>();
    const int side=it.get_local_id(0)%Pair, part=it.get_local_id(0)/Pair;
    const int tile=it.get_group(0)/(8/M)*Pair+side, rb=it.get_group(0)%(8/M)*M;
    const unsigned area=side*KS*M*32u;
    e::simd<float,8> scale;
    if constexpr(Early) scale=e::block_load<float,8>(sc+tile*8);
    e::simd<float,M*8> acc(0.f);
    constexpr int L=G*16;
    static_assert(G==2||G==4);
    const int offset=tile/B*B*(8*K)+(tile%B*KS+part)*J;
#pragma unroll U
    for(int chunk=0;chunk<512/L;chunk++){
      e::simd<int8_t,128*G> raw;
#pragma unroll
      for(int i=0;i<G/2;i++)
        raw.template select<256,1>(i*256)=e::block_load<int8_t,256>(b+offset+(chunk*G/2+i)*256*B*KS);
      e::simd<bf16,M*L> a;
#pragma unroll
      for(int r=0;r<M;r++)a.template select<L,1>(r*L)=e::block_load<bf16,L>(x+r*K+part*512+chunk*L);
#pragma unroll
      for(int j=0;j<G;j++){
        const e::simd<int8_t,128> bi=raw.template select<128,1>(j*128);
        e::simd<float,128> fv=bi;
        e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
        const e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
        e::simd<bf16,128> av;
#pragma unroll
        for(int r=0;r<M;r++)av.select<16,1>(r*16)=a.template select<16,1>(r*L+j*16);
        if(!Mix||j==0){
#pragma unroll
          for(int d=0;d<2;d++){
            const e::simd<float,32> v=acc.select<32,1>(32*d);
            const e::simd<bf16,64> ab=av.select<64,1>(64*d);
            acc.select<32,1>(32*d)=mx::dpas<8,4,float,float,bf16,bf16>(v,bv,ab);
          }
        }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
      }
    }
    if constexpr(D==0) {
      e::slm_block_store<float,M*8>(area+part*(32u*M),acc);
    } else {
#pragma unroll
      for(int row=0;row<M;row+=D){
        const e::simd<float,D*8> tmp=acc.template select<D*8,1>(row*8);
        e::slm_block_store<float,D*8>(area+(row*KS+part*D)*32u,tmp);
      }
    }
    e::barrier();
    if(part<M) {
      const int rr=part;
      e::simd<float,8> sum(0.f);
      if constexpr(D==0) {
#pragma unroll
        for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(area+p*(32u*M)+rr*32u);
      } else {
        constexpr int A=8/D;
        const unsigned offset=area+(rr/D*D*KS)*32u;
#pragma unroll
        for(int p=0;p<KS;p+=A){
          auto vals=e::slm_block_load<float,64>(offset+p*D*32u);
#pragma unroll
          for(int j=0;j<A;j++)sum+=vals.template select<8,1>((j*D+rr%D)*8);
        }
      }
      if constexpr(Early) sum*=scale;
      else sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
      if(tile<32){
        const e::simd<float,8> x0=e::simd<float,8>(e::simd<bf16,8>(sum))*0.25f;
        e::block_store<bf16,8>(a96+(tile>>1)*128+(rb+rr)*16+(tile&1)*8,e::simd<bf16,8>(x0*sigmoid_v<8>(x0)));
      }
    }
  });
}


template<bool Balance,int Stage,bool Early>class Up810;
template<bool Balance,int Stage,bool Early>
sycl::event up810(sycl::queue &q,const float *l,int ld,const DenseWeights &up,const bf16*xn,bf16*out,
                const int8_t *weights,bf16 *a){
   auto *sc=up.scale;
   return q.parallel_for<Up810<Balance,Stage,Early>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
     e::slm_init<1024>();
     const int col=it.get_group(0),lid=it.get_local_id(0),stream=lid>>1,part=lid&1;
     const int t=stream*256+col;
     auto *b=weights+t*2048+part*1024;
     auto *aa=a+part*1024;
     e::simd<float,8> scv;
     if constexpr(Early)scv=e::block_load<float,8>(sc+t*8);
     e::simd<bf16,32> xv;
     auto grab = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
       for(int s=0;s<4;s++)xv.template select<8,1>(s*8)=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
     };
     if constexpr(Stage==1)grab();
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
     if constexpr(Stage==2)grab();
     if constexpr(!Early)scv=e::block_load<float,8>(sc+t*8);
     if constexpr(Balance){
       // Each of the two lane groups publishes its other 4 rows, reads the peer's
       // four rows, then overwrites only the slot it has just read.
       const unsigned my=stream*256u+part*128u,other=stream*256u+(part^1)*128u;
       const e::simd<float,32> first=acc.select<32,1>(0),last=acc.select<32,1>(32);
       e::slm_block_store<float,32>(other,part?first:last);
       e::barrier();
       const auto peer=e::slm_block_load<float,32>(my);
       e::simd<float,32> sums=part?(peer+last):(first+peer);
#pragma unroll
       for(int r=0;r<4;r++)sums.select<8,1>(r*8)=sums.select<8,1>(r*8)*scv;
       const e::simd<float,32> gate=e::simd<bf16,32>(sums);
       e::slm_block_store<float,32>(my,sigmoid_v<32>(gate));
     }else{
       if(part)e::slm_block_store<float,64>(stream*256u,acc);
       e::barrier();
       if(!part){
         acc+=e::slm_block_load<float,64>(stream*256u);
#pragma unroll
         for(int r=0;r<8;r++)acc.select<8,1>(r*8)=acc.select<8,1>(r*8)*scv;
         const e::simd<float,64> gate=e::simd<bf16,64>(acc);
         e::slm_block_store<float,64>(stream*256u,sigmoid_v<64>(gate));
       }
     }
     if constexpr(Stage==3)grab();
     e::barrier();
     if constexpr(Stage==0)grab();
     e::simd<float,8> mix(0.f);
#pragma unroll
     for(int s=0;s<4;s++){
        const auto sg=e::slm_block_load<float,8>(s*256u+lid*32u);
        const e::simd<bf16,8> vb=xv.template select<8,1>(s*8);
        const e::simd<float,8> v=vb;
        mix=sg*v+mix;
     }
     e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
   });
}
// Two neighboring streams share an A tile. The eight-lane subgroup keeps
// its original output tile. Each half-K still reduces in the same order.
template<int Path,bool Even,bool Pre> class WinHcWide;
template<int Path,bool Even,bool Pre>
sycl::event wide(sycl::queue& q,const float*,int,const DenseWeights& up,const bf16* xn,bf16* out,
                 const int8_t* weights,bf16* a) {
    const float* sc=up.scale;
    return q.parallel_for<WinHcWide<Path,Even,Pre>>(sycl::nd_range<1>(2048,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
        e::slm_init<1024>();
        const int col=it.get_group(0), lid=it.get_local_id(0), stream=lid&3, part=lid>>2;
        const int t=stream*256+col, side=lid&1;
        auto* b=weights+t*2048+part*1024;
        auto* aa=a+part*1024;
        e::simd<float,8> scv;
        e::simd<bf16,32> xv;
        if constexpr(Pre) {
            scv=e::block_load<float,8>(sc+t*8);
#pragma unroll
            for(int s=0;s<4;s++)xv.template select<8,1>(s*8)=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
        }
        e::simd<float,64> acc(0.f);
#pragma unroll 2
        for(int g=0;g<2;g++){
            auto raw=e::block_load<int8_t,512>(b+512*g);
#pragma unroll
            for(int j=0;j<4;j++){
                auto* x=aa+(4*g+j)*128;
                const e::simd<int8_t,128> bi=raw.select<128,1>(j*128);
                e::simd<float,128> fv=bi;
                e::simd<uint16_t,128> words=fv.bit_cast_view<uint16_t>().select<128,2>(1);
                const e::simd<bf16,128> bv=words.bit_cast_view<bf16>();
                if constexpr(Path==0) {
                    auto av=e::block_load<bf16,128>(x);
                    if(j==0){
#pragma unroll
                        for(int k=0;k<2;++k){
                            const e::simd<float,32> slice=acc.select<32,1>(32*k);
                            const e::simd<bf16,64> vals=av.select<64,1>(64*k);
                            acc.select<32,1>(32*k)=mx::dpas<8,4,float,float,bf16,bf16>(slice,bv,vals);
                        }
                    }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
                }else if(Path==2 || (Path==1 && j==0)){
#pragma unroll
                    for(int k=0;k<2;++k){
                        const e::simd<float,32> slice=acc.select<32,1>(32*k);
                        const auto vals=e::block_load<bf16,32>(x+64*k+side*32);
                        acc.select<32,1>(32*k)=mx::dpasw<8,4,float,bf16,bf16>(slice,bv,vals);
                    }
                }else {
                    const auto av=e::block_load<bf16,64>(x+side*64);
                    acc=mx::dpasw<8,8,float,bf16,bf16>(acc,bv,av);
                }
            }
        }
        if constexpr(!Pre)scv=e::block_load<float,8>(sc+t*8);
        if constexpr(Even){
            const unsigned me=stream*256u+part*128u,other=stream*256u+(part^1)*128u;
            const e::simd<float,32> lo=acc.select<32,1>(0),hi=acc.select<32,1>(32);
            e::slm_block_store<float,32>(other,part?lo:hi);
            e::barrier();
            const auto peer=e::slm_block_load<float,32>(me);
            e::simd<float,32> sums=part?(peer+hi):(lo+peer);
#pragma unroll
            for(int r=0;r<4;r++)sums.select<8,1>(r*8)=sums.select<8,1>(r*8)*scv;
            const e::simd<float,32> gate=e::simd<bf16,32>(sums);
            e::slm_block_store<float,32>(me,sigmoid_v<32>(gate));
        }else{
            if(part)e::slm_block_store<float,64>(stream*256u,acc);
            e::barrier();
            if(!part) {
                acc+=e::slm_block_load<float,64>(stream*256u);
#pragma unroll
                for(int r=0;r<8;r++)acc.select<8,1>(r*8)=acc.select<8,1>(r*8)*scv;
                const e::simd<float,64> gate=e::simd<bf16,64>(acc);
                e::slm_block_store<float,64>(stream*256u,sigmoid_v<64>(gate));
            }
        }
        if constexpr(!Pre){
#pragma unroll
            for(int s=0;s<4;s++)xv.template select<8,1>(s*8)=e::block_load<bf16,8>(xn+(lid*4+s)*2048+col*8);
        }
        e::barrier();
        e::simd<float,8> mix(0.f);
#pragma unroll
        for(int s=0;s<4;s++){
            const auto sg=e::slm_block_load<float,8>(s*256u+lid*32u);
            const e::simd<float,8> v=xv.template select<8,1>(s*8);
            mix=sg*v+mix;
        }
        e::block_store<bf16,8>(out+lid*2048+col*8,e::simd<bf16,8>(mix*0.25f));
    });
}
static int win842(const char* name,int maxval){
  auto* val=std::getenv(name);
  if(!val||!*val)return 0;
  if(*val<'0'||*val>'0'+maxval||val[1])throw std::invalid_argument(name);
  std::fprintf(stderr,"%s=%c\n",name,*val);
  return *val-'0';
}

}


namespace native_pack {int8_t *get_hc367(sycl::queue &,const DenseWeights &);}
HcEvents hc_mixer_at(sycl::queue &q, const HcShape &s, RowRange own, HcState &st, const hc_bf16 *block, const HcWeights &w, const HcScratch &sc,
                     hc_bf16 *out, HcPath path, int down_ksplit, int up_ksplit, const HcPairSum *pair){
  return hc_after_norm842(q,s,own,st,block,w,sc,out,path,down_ksplit,up_ksplit,pair,nullptr,-1);
}
HcEvents hc_after_norm842(sycl::queue &q, const HcShape &s, RowRange own, HcState &st, const hc_bf16 *block, const HcWeights &w, const HcScratch &sc,
                     hc_bf16 *out, HcPath path, int down_ksplit, int up_ksplit, const HcPairSum *pair,MoENorm842* prev842,int layer842){
  static auto orig=reinterpret_cast<decltype(&hc_mixer_at)>(s842_next_hc_mixer_at());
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
      if(prev842) {
          prev842->check(layer842,q,s,st,w,sc,block);
          e.norm=*prev842->ready;
          prev842->ready.reset(); ++prev842->count;
      }else if(block && st.lora[st.lcur] && w.norm && st.lora_ld==272) {
          static bool log=[](){std::fprintf(stderr,"Q4_RT652 exact HC norm active\n");return true;}();
          e.norm=arc651::joined<64,false>(q,s,st.res[st.cur],block,st.lora[st.lcur],st.lora_ld,w.norm,sc.xn);
        } else e.norm=hc_combine_norm_fast(q,s,8,st.res[st.cur],block,block?st.lora[st.lcur]:nullptr,st.lora_ld,s.lowrank,w.norm,sc.xn);
      auto *lora=st.lora[st.lcur^1];
      static const int down842=h96::win842("S842_HC_DOWN",9);
      switch(down842) {
        case 6: {static const int select842=[](){
      const char* p=std::getenv("S842_HC_PAIR");
      if(!p)return 0;
      char* end=nullptr;
      const long x=std::strtol(p,&end,10);
      if(!end || p==end || *end || x<0 || x>64)throw std::invalid_argument("S842_HC_PAIR");
      std::fprintf(stderr,"S842_HC_PAIR active=%ld\n",x);
      return int(x);
    }();
    switch(select842){
      case 0: e.down=h96::pack831<4,1,true>(q,sc.xn,w.down,lora,bd,a); break;
      case 1: e.down=h96::paired842<8,4,1,1,0,1,0>(q,sc.xn,w.down,lora,bd,a); break;
      case 11: e.down=h96::paired842<8,4,2,1,0,1,1>(q,sc.xn,w.down,lora,bd,a); break;
      default:throw std::invalid_argument("Unavailable S842_HC_PAIR variant");
    }} break;
        case 7: e.down=h96::pack831<4,2,true>(q,sc.xn,w.down,lora,bd,a); break;
        case 8: e.down=h96::pack831<4,4,true>(q,sc.xn,w.down,lora,bd,a); break;
        case 9: e.down=h96::pack831<4,2,false>(q,sc.xn,w.down,lora,bd,a); break;
        case 1: e.down=h96::pack683<2,false,true>(q,sc.xn,w.down,lora,bd,a); break;
        case 2: e.down=h96::pack683<4,false,true>(q,sc.xn,w.down,lora,bd,a); break;
        case 3: e.down=h96::pack683<0,false,true>(q,sc.xn,w.down,lora,bd,a); break;
        case 4: e.down=h96::pack683<1,true,true>(q,sc.xn,w.down,lora,bd,a); break;
        case 5: e.down=h96::pack683<1,false,false>(q,sc.xn,w.down,lora,bd,a); break;
        default: e.down=h96::pack683<1,false,true>(q,sc.xn,w.down,lora,bd,a); break;
      }
      st.lcur^=1;st.lora_ld=w.down.n;
      static const int up842=h96::win842("S842_HC_UP",9);
      if(up842>=1&&up842<=4)throw std::invalid_argument("Retired HC up 1..4 (precision)"); 
      switch(up842) {
        case 5: e.up=h96::up810<true,2,false>(q,lora,st.lora_ld,w.up,sc.xn,out,b,a); break;
        case 6: e.up=h96::up810<true,1,true>(q,lora,st.lora_ld,w.up,sc.xn,out,b,a); break;
        case 7: e.up=h96::up810<false,1,true>(q,lora,st.lora_ld,w.up,sc.xn,out,b,a); break;
        case 8: e.up=h96::wide<1,true,true>(q,lora,st.lora_ld,w.up,sc.xn,out,b,a); break;
        case 9: e.up=h96::wide<3,false,false>(q,lora,st.lora_ld,w.up,sc.xn,out,b,a); break;
        default: e.up=h96::run(q,lora,st.lora_ld,w.up,sc.xn,out,b,a); break;
      }
      return e;
    }
  }
  if(prev842)throw std::logic_error("S842 fast HC path missing after joined MoE");
  return orig(q,s,own,st,block,w,sc,out,path,down_ksplit,up_ksplit,pair);
}
}
