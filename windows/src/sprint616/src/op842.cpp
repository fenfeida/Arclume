// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "arc_sqrt.hpp"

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
#include "xenithium/kernels/moe/moe.hpp"
extern "C" void *s842_next_pair_reduce();
extern "C" void *s842_next_moe_decode();
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include "xenithium/kernels/comm/wire.hpp"
namespace xenithium::kernels {
using T842=sycl::ext::oneapi::bfloat16;
extern "C" bool q4_send842(sycl::queue *q,int rows,const T842 *x,const DenseWeights *m,float *tmp,int want,const PairWire *w,T842 *out,sycl::event *write,sycl::event *read,int source);
}
#include "router654.inc"
#include <map>
#include <array>
#include <mutex>
#include <cstdio>
#include <dlfcn.h>
// Paired host transport for a single 8x2048 verify group. Each tile uses 
// an independent private double buffer, separate from fallback wire slots.
#include "xenithium/kernels/comm/wire.hpp"
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include "comm/mailbox_esimd.hpp"
namespace xenithium::kernels {
namespace v179 {
namespace e=sycl::ext::intel::esimd;
using bf16=sycl::ext::oneapi::bfloat16;
using U=uint32_t;
template<int D>
inline void put(U* p,e::simd<U,D> w,U tag) SYCL_ESIMD_FUNCTION {
 // Slot = up to 64 BF16 pairs + the same space reserved for exceptions.
 // A common high BF16 is zero or has exponent in [65,190]. Fold only
 // that exponent. Preserve sign, mantissa and all bits of the low BF16.
 const e::simd<U,D> a=w&0x7fff0000u;
 e::simd<U,D> code=a-0x20000000u;
 code.merge(0u,a==0u);
 const auto esc=((a!=0u)&((a<0x20800000u)|(a>=0x5f800000u)));
 code.merge(0x3fff0000u,esc);
 if(esc.any()) {
  // Each raw upper half is zero-extended, so it cannot be EMPTY.
  // The rare block has its own per-word handshake, order independent of p.
  e::block_store<U,D>(p+D,e::simd<U,D>(w>>16),mail::kDg2Post);
 }
 const e::simd<U,D> val=code|(w&0xffffu)|((w>>1)&0x40000000u)|tag;
 e::block_store<U,D>(p,val,mail::kDg2Post);
}
template<int D,bool EXT>
inline e::simd<U,D> poll(U* p,U tag,U* error,uint64_t limit) SYCL_ESIMD_FUNCTION {
 auto pending=[&](e::simd<U,D> w) SYCL_ESIMD_FUNCTION {
  if constexpr(EXT)return (w==kPairMailEmpty).any();
  else return ((w&0x80000000u)!=tag).any();
 };
 auto got=e::block_load<U,D>(p,mail::kUc);
 if(pending(got)){
  const uint64_t begin=e::rdtsc();
  for(unsigned i=0;i<16384;++i){
    e::fence<e::memory_kind::global,e::fence_flush_op::none,e::fence_scope::tile>();
    got=e::block_load<U,D>(p,mail::kUc);
    if(!pending(got)||e::rdtsc()-begin>limit)break;
  }
  if(pending(got)) {
   error[0]=1u;
   got=EXT?0x7fc0u:0x7fc0u;
  }
 }
 return got;
}
template<int D>
inline e::simd<U,D> take(U* p,U tag,U* error,uint64_t limit) SYCL_ESIMD_FUNCTION {
 auto h=poll<D,false>(p,tag,error,limit);
 e::simd<U,D> a=h&0x3fff0000u;
 const auto esc=a==0x3fff0000u;
 e::simd<U,D> wide=a+0x20000000u;
 wide.merge(0u,a==0u);
 wide|=(h&0x40000000u)<<1;
 if(esc.any()){
    auto z=poll<D,true>(p+D,tag,error,limit);
    e::block_store<U,D>(p+D,e::simd<U,D>(kPairMailEmpty),mail::kDg2Post);
    wide.merge(z<<16,esc);
 }
 return e::simd<U,D>(wide|(h&0xffffu));
}
constexpr int H=2048,R=8,S=R*H;
template<int K> class Send;

template<int L,bool STORE_EARLY,bool FETCH,bool COL,bool SHADOW>class PairNorm842;
template<int L,bool STORE_EARLY,bool FETCH=false,bool COL=false,bool SHADOW=true>
sycl::event receive_norm842(sycl::queue &q,const HcShape &s,bf16 *res,const bf16 *local,
    U *rx,U *epochs,U *error,uint64_t limit,bf16 *block,
    const float *inj,int ld,const bf16 *w,bf16 *xn) {
 using bf=bf16;
 constexpr int V=64/L,M=8*V;
 static_assert(L==64 || L==32 || L==16);
 const float eps=s.eps;
 if(!res||!local||!rx||!epochs||!error||!limit||!block||!inj||ld!=272||!w||!xn||
    s.hidden!=2048||s.streams!=4||s.lowrank!=256||!q.is_in_order())
    throw std::runtime_error("S842 fused receive shape");
 return q.parallel_for<PairNorm842<L,STORE_EARLY,FETCH,COL,SHADOW>>(sycl::nd_range<1>(8*4*M,4*M),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    constexpr int Region=V==1?32:2080;
    e::slm_init<4096+4*Region>();
    const int r=it.get_group(0), j842=it.get_local_id(0);
    const int c=COL?j842%4:j842/M,id=COL?j842/4:j842%M,g=r*4+c,p=id/V,z=id%V;
    const int within=p*256+z*L;
    const unsigned base=4096u+Region*c;
    auto *a=res+g*2048+within;
    const auto *ww=w+c*2048+within;
    e::simd<float,4*L> resident,bv,weight;
    if constexpr(FETCH){
#pragma unroll
       for(int j=0;j<4;j++){
          resident.template select<L,1>(j*L)=e::block_load<bf,L>(a+j*64);
          weight.template select<L,1>(j*L)=e::block_load<bf,L>(ww+j*64);
       }
    }
    // Exactly one consumer per 64-element payload, including extension words.
    if(j842<32) {
       const U i=r*32+j842,pos=i*64;
       const auto mine=e::block_load<bf,64>(local+pos);
       const U t=epochs[i];
       auto got=take<32>(rx+(t&1u)*S+pos,(t&2u)<<30,error,limit);
       epochs[i]=t+1;
       const auto theirs=mail::unpack_bf16<64>(got);
       const e::simd<bf,64> combined=e::simd<float,64>(mine)+theirs;
       e::slm_block_store<bf,64>(j842*128u,combined);
       if constexpr(SHADOW)e::block_store<bf,64>(block+pos,combined);
    }
    e::barrier();
#pragma unroll
    for(int j=0;j<4;j++){
       if constexpr(!FETCH) {
          resident.template select<L,1>(j*L)=e::block_load<bf,L>(a+j*64);
          weight.template select<L,1>(j*L)=e::block_load<bf,L>(ww+j*64);
       }
       bv.template select<L,1>(j*L)=e::slm_block_load<bf,L>(2u*(within+j*64));
    }
    const float l=static_cast<float>(bf(inj[r*ld+256+c]));
    const e::simd<float,1> lv(l/4.f);
    const float m=2.f*static_cast<float>(e::inv(e::simd<float,1>(1.f)+e::exp(-lv))[0]);
    e::simd<float,L> acc(0.f);
    #pragma unroll
    for(int j=0;j<4;j++){
       e::simd<float,L> v=resident.template select<L,1>(j*L);
       const e::simd<float,L> block_values=bv.template select<L,1>(j*L);
       const e::simd<bf,L> combined=block_values*m+v;
       v=combined;
       if constexpr(STORE_EARLY)e::block_store<bf,L>(a+j*64,combined);
       resident.template select<L,1>(j*L)=v;
       acc+=v*v;
    }
    if constexpr(V==1){
       e::slm_block_store<float,1>(base+p*4u,e::simd<float,1>(e::reduce<float>(acc,std::plus<>())));
    }else{
       e::slm_block_store<float,L>(base+32u+id*(4u*L),acc);
       e::barrier();
       if(id<8) {
          auto full=e::slm_block_load<float,64>(base+32u+id*256u);
          e::slm_block_store<float,1>(base+id*4u,e::simd<float,1>(e::reduce<float>(full,std::plus<>())));
       }
    }
    e::barrier();
    auto parts=e::slm_block_load<float,8>(base);
    float ss=0.f;
    #pragma unroll
    for(int j=0;j<8;j++)ss+=parts[j];
    const e::simd<float,1> mean(ss/2048.f+eps);
    const float rr=e::div_ieee(e::simd<float,1>(1.f),::arc_dg2::sqrt_norm(mean))[0];
    #pragma unroll
    for(int j=0;j<4;j++){
       const e::simd<float,L> v=resident.template select<L,1>(j*L);
       if constexpr(!STORE_EARLY)e::block_store<bf,L>(a+j*64,e::simd<bf,L>(v));
       const e::simd<float,L> y=v*rr;
       const e::simd<float,L> wf=weight.template select<L,1>(j*L);
       e::block_store<bf,L>(xn+g*2048+within+j*64,e::simd<bf,L>(y*wf+y));
    }
 });
}

template<int K> class Receive;
template<int K>
sycl::event pair(sycl::queue&q,const float* x,bf16*o,U*tx,U*rx,U*epochs,U*error,uint64_t limit){
 constexpr int D=K/2,T=S/K;
 // Every word carries its generation. Slots are used in order A0, B0, A1, B1.
 // Before sending A1 the peer must have already sent B0, after its A0 receive.
 q.parallel_for<Send<K>>(sycl::range<1>(T),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL{
    const U i=U(id[0]),t=epochs[i],pos=i*K;
    const auto value=e::block_load<float,K>(x+pos);
    auto words=mail::pack_bf16<K>(e::simd<bf16,K>(value));
    words.merge(e::simd<U,D>(mail::kNanPairWord),words==kPairMailEmpty);
    put<D>(tx+(t&1u)*S+pos,words,(t&2u)<<30);
 });
 return q.parallel_for<Receive<K>>(sycl::range<1>(T),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL{
    const U i=U(id[0]),t=epochs[i],pos=i*K;
    const auto other=take<D>(rx+(t&1u)*S+pos,(t&2u)<<30,error,limit);
    const e::simd<float,K> mine=e::simd<bf16,K>(e::block_load<float,K>(x+pos));
    const e::simd<float,K> theirs=mail::unpack_bf16<K>(other);
    e::block_store<bf16,K>(o+pos,e::simd<bf16,K>(mine+theirs));
    epochs[i]=t+1;
 });
}
namespace mx=e::xmx;
#include "post841.inc"
// DG2, M=8 verification only. Both members of a pair operate on the
// same exact K partition and *different* aligned 8-column weight tiles.
// Keep the FP32 output, 32-word paired mailbox, exception area and epoch
// layout of emit839<2048,KS,2> so rx839<2> remains the only consumer.
template<int KS,int C,int W,int Strip,int Rows,int Policy>class ProjectPair842;
template<int KS,int C,int W,int Strip,int Rows,int Policy>
sycl::event pair_out842(sycl::queue& q,const bf16* x,const DenseWeights& w,float* out,
                         const int8_t* b,U* tx,const U* epoch){
    constexpr int K=2048,N=2048,Step=128*Strip,F=K/(16*Strip*KS);
    static_assert(KS==16||KS==4);
    static_assert(C==2||C==4||C==8);
    static_assert(Strip==2||Strip==4);
    static_assert(Rows==0||Rows==1||Rows==4||Rows==8);
    static_assert(W>=0&&W<=3&&Policy>=0&&Policy<8);
    static_assert(F*Strip*KS*16==K);
    const auto* scales=w.scale;
    if(!q.is_in_order()||!out||!b||!x||!tx||!epoch||!scales||w.n!=N||w.k!=K)
        throw std::invalid_argument("S842 paired projection input");
    return q.parallel_for<ProjectPair842<KS,C,W,Strip,Rows,Policy>>(
      sycl::nd_range<1>(size_t(N/8)*KS,KS*C),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr int One=256*KS+128;
        e::slm_init<One*C>();
        const int id=it.get_local_id(0),side=id&1;
        const int sub=(Policy&4)?id%C:((id/(2*KS))*2+side);
        const int part=(Policy&4)?id/C:(id/2)%KS;
        const int tile=it.get_group(0)*C+sub;
        const unsigned base=One*sub;
        const auto sc=e::block_load<float,8>(scales+tile*8);
        const U clock842=epoch[tile];
        e::simd<float,64> acc(0.f);
        constexpr int Uroll=(Policy&1)?1:2;
#pragma unroll Uroll
        for(int f=0;f<F;++f) {
            const int8_t* a0=b+tile*8*K+(part*F+f)*Step;
            auto codes=e::block_load<int8_t,Step>(a0);
            constexpr int M=W==0?8:4;
            e::simd<bf16,16*M*Strip> inputs;
#pragma unroll
            for(int j=0;j<M;j++){
                int y=W==0?j:W==2?(j/2*4+side*2+j%2):side*4+j;
                inputs.template select<Strip*16,1>(j*Strip*16)=e::block_load<bf16,Strip*16>(
                    x+y*K+(part*F+f)*16*Strip);
            }
            if(!(Policy&2)&&f+1<F){
#pragma unroll
                for(int m=0;m<Step/256;++m)
                    e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(a0+Step+256*m),
                        e::properties{e::cache_hint_L1<e::cache_hint::cached>,
                                      e::cache_hint_L2<e::cache_hint::cached>});
            }
#pragma unroll
            for(int j=0;j<Strip;++j){
                e::simd<int8_t,128> in=codes.template select<128,1>(128*j);
                e::simd<float,128> fval=in;
                e::simd<uint16_t,128> uval=fval.bit_cast_view<uint16_t>().select<128,2>(1);
                e::simd<bf16,128> wt=uval.bit_cast_view<bf16>();
                e::simd<bf16,16*M> act;
#pragma unroll
                for(int r=0;r<M;r++)act.template select<16,1>(16*r)=
                                      inputs.template select<16,1>((r*Strip+j)*16);
                if constexpr(W==2){
#pragma unroll
                    for(int s=0;s<2;s++){
                        e::simd<float,32> z=acc.select<32,1>(s*32);
                        e::simd<bf16,32> av=act.template select<32,1>(s*32);
                        acc.select<32,1>(s*32)=mx::dpasw<8,4,float,bf16,bf16>(z,wt,av);
                    }
                }else if constexpr(W==1){
                    acc=mx::dpasw<8,8,float,bf16,bf16>(acc,wt,act);
                }else{
                    if(j==0) {
#pragma unroll
                        for(int s=0;s<2;s++){
                            e::simd<float,32> z=acc.select<32,1>(s*32);
                            e::simd<bf16,64> av;
                            if constexpr(W==0)av=act.template select<64,1>(s*64);
                            else {
#pragma unroll
                                for(int r=0;r<4;r++)
                                   av.select<16,1>(r*16)=e::block_load<bf16,16>(
                                       x+(s*4+r)*K+(part*F+f)*16*Strip);
                            }
                            acc.select<32,1>(s*32)=mx::dpas<8,4,float,float,bf16,bf16>(z,wt,av);
                        }
                    }else if constexpr(W==0)acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,wt,act);
                    else acc=mx::dpasw<8,8,float,bf16,bf16>(acc,wt,act);
                }
            }
        }
        if constexpr(Rows==0)e::slm_block_store<float,64>(base+part*256u,acc);
        else {
#pragma unroll
            for(int r=0;r<8;r++){
                e::simd<float,8> row=acc.select<8,1>(r*8);
                e::slm_block_store<float,8>(base+(r*KS+part)*32u,row);
            }
        }
        e::barrier();
#pragma unroll
        for(int r=part;r<8;r+=KS){
            e::simd<float,8> sum(0.f);
            if constexpr(Rows==0){
#pragma unroll
                for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(base+p*256u+r*32u);
            }else{
                constexpr int D=Rows>KS?KS:Rows;
#pragma unroll
                for(int p=0;p<KS;p+=D){
                    auto partial=e::slm_block_load<float,8*D>(base+(r*KS+p)*32u);
#pragma unroll
                    for(int j=0;j<D;j++)sum+=partial.template select<8,1>(8*j);
                }
            }
            sum*=sc;
            e::block_store<float,8>(out+r*N+tile*8,sum);
            e::slm_block_store<bf16,8>(base+KS*256u+r*16u,e::simd<bf16,8>(sum));
        }
        e::barrier();
        if(part)return;
        auto packet=e::slm_block_load<bf16,64>(base+KS*256u);
        auto words=mail::pack_bf16<64>(packet);
        words.merge(e::simd<U,32>(mail::kNanPairWord),words==kPairMailEmpty);
        put<32>(tx+(clock842&1u)*S+tile*64,words,(clock842&2u)<<30);
      });
}

// Private registration is keyed on the *original* inbox identity.
// Fallback launches never touch the colored payload or its counters.
struct State{ U* ring; U* epoch; int rank,kind; };
struct View{ U* tx{};U* rx{};U* epoch{};int kind{};};
static std::mutex lk;
static std::map<U*,State> map;
extern "C" void q4_linkmap179(U*key,U*ring,U*epoch,int rank,int kind,sycl::queue* q){
 std::lock_guard<std::mutex> hold(lk);
 if(ring){
    if(!key||!epoch||rank<0||rank>1||kind<0||kind>=3||!map.emplace(key,State{ring,epoch,rank,kind}).second)
      throw std::runtime_error("Q4_LINK179 duplicate/null key");
    std::fprintf(stderr,"Q4_LINK179 rank=%d channel=%d separate ring\n",rank,kind);
 }else{
    auto i=map.find(key);if(i==map.end())return;
    if(std::getenv("Q4_LINK_CHECK"))try{
      const auto st=i->second;
      std::array<U,1024> step{},guard{};
      q->memcpy(step.data(),st.epoch,4096).wait_and_throw();
      q->memcpy(guard.data(),st.ring+2*S,4096).wait_and_throw();
      int bad=0;
      for(int j=0;j<1024;j++)bad+=step[j]!=(j<S/64?step[0]:0u)||guard[j]!=~0u;
      std::fprintf(stderr,"Q4_LINK_CHECK rank=%d channel=%d rounds=%u bad=%d\n",st.rank,st.kind,step[0],bad);
    }catch(...){std::fprintf(stderr,"Q4_LINK_CHECK failed readback\n");}
    map.erase(i);
 }
}
inline View lookup(U* rx,U*tx,int moe){
 std::lock_guard<std::mutex> hold(lk);
 if(map.empty())return {};
 auto i=map.find(rx),j=map.find(tx);
 if(i==map.end()&&j==map.end())return {};
 if(i==map.end()||j==map.end()||i->second.kind!=j->second.kind||i->second.rank==j->second.rank||(i->second.kind==1)!=bool(moe))
   throw std::runtime_error("Q4_LINK179 asymmetric channel");
 return {j->second.ring,i->second.ring,i->second.epoch,i->second.kind};
}
}
namespace {
thread_local const MoeWire* active_moe842=nullptr;
struct MoEScope842 {
  const MoeWire *old;
  explicit MoEScope842(const MoeWire *w):old(active_moe842){active_moe842=w;}
  ~MoEScope842(){active_moe842=old;}
};
}
sycl::event pair_reduce(sycl::queue &q,int rows,int n,const float*part,const PairWire*w,int parity,sycl::ext::oneapi::bfloat16*out){
 if(w&&w->bf16&&!w->i8&&!w->owner.on()&&!w->quad.on()&&w->inbox&&w->peer_inbox&&w->error&&rows==8&&n==2048){
   const bool generic_moe=active_moe842!=nullptr;
   if(generic_moe && (w->inbox!=active_moe842->inbox || w->peer_inbox!=active_moe842->peer_inbox ||
      w->error!=active_moe842->error || w->bf16!=active_moe842->bf16))
       throw std::runtime_error("S842 generic MoE inbox mismatch");
   const auto v=v179::lookup(w->inbox,w->peer_inbox,generic_moe?1:0);
   if(generic_moe){
      if(!v.rx || v.kind!=1)throw std::runtime_error("S842 missing registered MoE channel");
      static bool once842=[](){std::fprintf(stderr,"S842 verified generic MoE reduce on channel 1\n");return true;}();
      (void)once842;
   }
   if(v.rx)return v179::pair<64>(q,part,out,v.tx,v.rx,v.epoch,w->error,w->wait_cycles);
 }
 static auto orig=reinterpret_cast<decltype(&pair_reduce)>(s842_next_pair_reduce());
 if(!orig)throw std::runtime_error("missing base pair wire");
 return orig(q,rows,n,part,w,parity,out);
}
}

// Local DG2: tile fence on the single-tile GPU, uncached host mailboxes.
// Local DG2 port: bounded polling, including when device timestamps are paused.
// Modified locally in 2026 for Intel DG2: split DPAS and row-based loads.
#include "arc_dg2.hpp"
// Xenithium · MoE decode block.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/kernels/moe/moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/comm/wire.hpp"
#include "comm/mailbox_esimd.hpp"
#include "xenithium/kernels/moe/moe_wire_ref.hpp"  // the combine sum's host form (moe_ref)
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/w4_widen.hpp"
#include "xenithium/kernels/tile/w4a8_tile.hpp"
#include "xenithium/kernels/tile/rot_quant.hpp"
#include "moe/w8_swiglu.hpp"

// the host form of the bf16 combine wire (moe_wire_ref.hpp) names the device's words
static_assert(xenithium::kernels::kMoeWire16Empty == xenithium::kernels::kMoeMailEmpty, "moe_wire_ref.hpp: the empty word");
static_assert(xenithium::kernels::kMoeWire16NanWord == xenithium::kernels::mail::kNanPairWord, "moe_wire_ref.hpp: the bf16 pair NaN word");

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

// kM: the launch's row shape (rows.hpp: 4, 8 or 16), a template parameter of every row-dependent
// piece below. The 16-row shape's GEMM launches run two 8-row halves in each item (one load of each
// weight block, the 8-row body's DPAS chain per half: the same bits per row; two work-groups per tile read
// every tile twice) and the CPU path's fallback in two passes. Buffers inside one step (h, partial) are laid out by the
// shape; the routing record and the mailbox by the capacity kMoeRows, so steps of either shape can follow each other.
constexpr int kW = 16;  // columns per tile
constexpr int kKCall = 16;
constexpr int kGroup = 128;
constexpr int kCallElems = kDenseCallElems;  // 256
constexpr int kCombineCols = 64;  // columns per combine work-item
// The four-card owner combine's item moves 128 columns (its partial, the peers' mailbox words and the output row). Each
// column keeps its sum, so no bit moves.
constexpr int kOwnerCombineCols = 128;
constexpr int kRouteLanes = 16;
// Prefetching the next
constexpr int kGateUpKSplit = 8;
constexpr int kDownKSplit = 2;  // (TP4's quarters: 1, moe_decode)

template <int M, int PER, bool CPU, bool FULL>
class MoeRouteK;
template <int M, int KS, bool A8, int MC, bool OV, bool W8>
class MoeGateUpK;
template <int M, int KS, bool A8, bool FH, int MC, int PK, int TW, bool OV, bool W8>
class MoeDownK;
// How the combine's launch ends: the card's partial rounded (one card), the two-card exchange (fp32 / bf16), the
// four-card two-hop sum (fp32 / bf16), or the four-card owner sum (fp32 / bf16: comm/wire.hpp, rows by owner).
enum class CombineSum { local, pair, pair16, quad, quad16, owner, owner16, fp32, fp32_host, bf16_host };
template <int M, CombineSum SUM>
class MoeCombineK;
static_assert(kMoeMailEmpty == kMoeWire16Empty && mail::kNanPairWord == kMoeWire16NanWord, "moe_wire_ref matches device constants");

// Order-preserving 16-bit image of bf16 bits: -0 -> +0, NaN -> lowest.
inline uint32_t ordered16(uint32_t b) {  // Selects only (the early return cost the route ~0.9 us per launch)
  b = b == 0x8000u ? 0u : b;
  const uint32_t o = (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
  return (b & 0x7fffu) > 0x7f80u ? 0u : o;
}

// The route's selection key of expert e's logit: ordered16(bf16 bits) << 16 | (0xffff - e). Keys are unique, so one
// unsigned maximum is the larger bf16 value, then the lower expert id.
inline uint32_t route_key(float logit, int e) {
  return (ordered16(sycl::bit_cast<uint16_t>(bf16(logit))) << 16) | (0xffffu - static_cast<uint32_t>(e));
}
inline int route_key_expert(uint32_t key) { return static_cast<int>(0xffffu - (key & 0xffffu)); }
inline float route_key_value(uint32_t key) {  // the bf16 value back (ordered16's inverse on non-NaN values)
  const uint32_t o = key >> 16;
  const uint16_t vb = static_cast<uint16_t>((o & 0x8000u) ? (o ^ 0x8000u) : (~o & 0xffffu));
  return static_cast<float>(sycl::bit_cast<bf16>(vb));
}

// The largest of N keys as a tree (log2 N dependent steps; an in-order loop is N - 1). Exact in any order.
template <int N>
inline uint32_t tree_max(const uint32_t (&k)[N]) {
  static_assert((N & (N - 1)) == 0, "tree_max: a power of two");
  uint32_t t[N];
#pragma unroll
  for (int x = 0; x < N; ++x) t[x] = k[x];
#pragma unroll
  for (int w = N / 2; w >= 1; w /= 2)
#pragma unroll
    for (int x = 0; x < w; ++x) t[x] = t[x] > t[x + w] ? t[x] : t[x + w];
  return t[0];
}

// A bitmap's set bits below bit n (n < N x 32), and all of them.
template <int N>
inline int bits_below(const uint32_t (&w)[N], int n) {
  int c = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const uint32_t keep = k < (n >> 5) ? ~0u : k == (n >> 5) ? (1u << (n & 31)) - 1u : 0u;
    c += static_cast<int>(sycl::popcount(w[k] & keep));
  }
  return c;
}
template <int N>
inline int bits_total(const uint32_t (&w)[N]) {
  int c = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) c += static_cast<int>(sycl::popcount(w[k]));
  return c;
}

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// The rows a slot computes, packed into dense kR-row blocks. At 16-32 rows a routed expert gets
// 1.5-2.1 rows on average, which sit in different 8-row quarters of the step: computing every quarter that holds one
// re-read x (the A operand) per quarter and stored every computed row. Packed, a routed slot computes ceil(n / kR)
// blocks of its own rows (one block for n <= kR) and stores only those n rows; every buffer keeps its per-row layout
// (h [slot][row], the partial [slot][row]), so the combine, the CPU path and the tests read them as before. Pack entry i
// = the i-th row of the slot's mask in ascending order; the last block's tail repeats the last routed row (computed,
// never stored). A DPAS row's sums do not depend on the other rows of its call, so a row's bits are the same in any
// block position (test-moe: 17-32-row steps == each row alone). The shared slot packs every row in order.
template <int kN>
struct RowPack {
  esimd::simd<int32_t, kN> row;  // one vector, not kN scalars: 32 scalar entries spilled the 32-row kernels
  int n = 0;  // rows stored: entries [0, n) of row
};
template <int kN>
inline RowPack<kN> pack_rows(uint32_t mask) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const bool more = mask != 0u;
    last = more ? __builtin_ctz(mask) : last;
    p.row[i] = last;
    p.n += more ? 1 : 0;
    mask &= mask - 1u;  // 0 stays 0
  }
  return p;
}
// The 64-row shape's rows: lo = rows 0-31, hi = rows 32-63, in ascending row order as above. Two
// 32-bit words, not one 64-bit one: every item builds a pack, and 64-bit integer operations are emulated.
template <int kN>
inline RowPack<kN> pack_rows(uint32_t lo, uint32_t hi) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const bool in_lo = lo != 0u, more = in_lo || hi != 0u;
    const int at = in_lo ? __builtin_ctz(lo) : 32 + __builtin_ctz(hi | 0x80000000u);  // (the guard bit: hi may be 0 when !more)
    last = more ? at : last;
    p.row[i] = last;
    p.n += more ? 1 : 0;
    lo &= lo - 1u;  // 0 stays 0
    hi &= in_lo ? hi : hi - 1u;  // hi's turn only once lo is empty
  }
  return p;
}
// The 128-row shape's rows: four 32-bit mask words (rows 0-31, 32-63, 64-95, 96-127). Skips the first `skip` set bits
// via popcount + bit-clearing, then unpacks up to kN set bit indices in ascending order without materialising a 128-lane
// RowPack in registers.
template <int kN>
inline RowPack<kN> pack_rows4(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int skip = 0) SYCL_ESIMD_FUNCTION {
  auto skip_word = [](uint32_t &m, int &sk) SYCL_ESIMD_FUNCTION {
    const int c = __builtin_popcount(m);
    if (sk >= c) {
      sk -= c;
      m = 0u;
    } else {
      while (sk > 0) {
        m &= m - 1u;
        --sk;
      }
    }
  };
  if (skip > 0) {
    int sk = skip;
    skip_word(m0, sk);
    skip_word(m1, sk);
    skip_word(m2, sk);
    skip_word(m3, sk);
  }
  RowPack<kN> p;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const bool in0 = m0 != 0u;
    const bool in1 = !in0 && m1 != 0u;
    const bool in2 = !in0 && !in1 && m2 != 0u;
    const bool in3 = !in0 && !in1 && !in2 && m3 != 0u;
    const bool more = in0 || in1 || in2 || in3;
    const int at = in0 ? __builtin_ctz(m0)
                 : in1 ? 32 + __builtin_ctz(m1)
                 : in2 ? 64 + __builtin_ctz(m2)
                       : 96 + __builtin_ctz(m3 | 0x80000000u);
    last = more ? at : last;
    p.row[i] = last;
    p.n += more ? 1 : 0;
    if (in0) m0 &= m0 - 1u;
    else if (in1) m1 &= m1 - 1u;
    else if (in2) m2 &= m2 - 1u;
    else if (in3) m3 &= m3 - 1u;
  }
  return p;
}
// Pack entries [w kN, w kN + kN) of a wider pack: the w-th window of a slot's rows (64 rows = two 32-row windows).
template <int kN, int kAll>
inline RowPack<kN> pack_window(const RowPack<kAll> &all, int w) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  esimd::simd<int32_t, kAll> rows = all.row;  // (select needs a non-const vector)
  p.row = rows.template select<kN, 1>(w * kN);
  const int left = all.n - w * kN;
  p.n = left < 0 ? 0 : left > kN ? kN : left;
  return p;
}
// kN consecutive rows from `first` (the shared slot's rows of one window).
template <int kN>
inline RowPack<kN> row_run(int first) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  p.row = esimd::simd<int32_t, kN>(first, 1);
  p.n = kN;
  return p;
}
template <int kN>
inline RowPack<kN> all_rows() SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
#pragma unroll
  for (int i = 0; i < kN; ++i) p.row[i] = i;
  p.n = kN;
  return p;
}
// The blocks of kR packed rows that hold stored rows (bit b: pack entries [b kR, b kR + kR)).
template <int kR>
inline uint32_t pack_blocks(int n) SYCL_ESIMD_FUNCTION {
  return (1u << ((n + kR - 1) / kR)) - 1u;
}

// x rows (pack entries [at, at + kM)) -> the A operand of one 128-k group.
template <int kM, int kN>
inline esimd::simd<bf16, kM * kGroup> a_group(const bf16 *x, int ld, int k0, const RowPack<kN> &p, int at = 0) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * kGroup> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(p.row[at + r]) * ld + k0);
  return a;
}
// x rows [kM][k] -> the A operand of one 128-k group (rows in order: the CPU path's fallback).
template <int kM>
inline esimd::simd<bf16, kM * kGroup> a_group(const bf16 *x, int ld, int k0) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * kGroup> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(r) * ld + k0);
  return a;
}

// A k piece of a TP blob's down codes (moe_tp_layout): PK = 64, a half block (512 bytes = the first or second half of a
// 1024-byte block); PK = 32, a quarter block (256 bytes). Byte (kg/2)*16 +
// lane; PK / 16 bf16 DPAS calls give the piece's fp32 sum before its group's scale.
constexpr int kHalf = 64, kHalfBytes = kW4BlockBytes / 2, kQuarter = 32;
template <int PK>
inline constexpr int kPieceBytes = PK * kW4BlockBytes / kGroup;
template <int kM, int PK, int kN>
inline esimd::simd<bf16, kM * PK> a_piece(const bf16 *x, int ld, int k0, const RowPack<kN> &p) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * PK> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<PK, 1>(r * PK) = esimd::block_load<bf16, PK>(x + static_cast<size_t>(p.row[r]) * ld + k0);
  return a;
}
template <int kM, int PK = kHalf>
inline esimd::simd<float, kM * kW> piece_dot(esimd::simd<uint8_t, kPieceBytes<PK>> raw, esimd::simd<bf16, kM * PK> a) SYCL_ESIMD_FUNCTION {
  constexpr int kAcc = kM * kW;
  constexpr int kCB = w4::kCallBytes;  // 128
  esimd::simd<float, kAcc> gsum(0.f);
#pragma unroll
  for (int j = 0; j < PK / kKCall; ++j) {
    const esimd::simd<uint8_t, kCB> bytes = raw.template select<kCB, 1>(j * kCB);
    const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
    const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
    esimd::simd<bf16, 2 * kCB> b;
    b.template select<kCB, 2>(0) = esimd::simd<float, kCB>(lo);
    b.template select<kCB, 2>(1) = esimd::simd<float, kCB>(hi);
    esimd::simd<bf16, kM * kKCall> at;
#pragma unroll
    for (int r = 0; r < kM; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * PK + j * kKCall);
    gsum = ::arc_dg2::dpas<8, kM, float, float, bf16, bf16>(gsum, b, at);
  }
  return gsum;
}

// The 16-row shape's W4 x bf16 tiles. NC calls' B operands (q - 8 as bf16, VNNI: group_dot's /
// piece_dot's widening, call by call) from raw bytes, made once and shared by both 8-row halves; each half's DPAS chain
// then runs in group_dot's call order on its own sums: the same bits as the 8-row tile, one widening for 16 rows.
template <int NC, int NB>
inline esimd::simd<bf16, NC * 2 * w4::kCallBytes> b_calls(esimd::simd<uint8_t, NB> raw, int c0) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes;
  esimd::simd<bf16, NC * 2 * kCB> b;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const esimd::simd<uint8_t, kCB> bytes = raw.template select<kCB, 1>((c0 + c) * kCB);
    const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
    const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
    b.template select<kCB, 2>(c * 2 * kCB) = esimd::simd<float, kCB>(lo);
    b.template select<kCB, 2>(c * 2 * kCB + 1) = esimd::simd<float, kCB>(hi);
  }
  return b;
}
// b_calls on the gate|up codes, stored in the s4 order (tile/w4_widen.hpp): the same values per call.
template <int NC>
inline esimd::simd<bf16, NC * 2 * w4::kCallBytes> s4_calls(esimd::simd<uint8_t, kW4BlockBytes> raw, int c0) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes;
  esimd::simd<bf16, NC * 2 * kCB> b;
#pragma unroll
  for (int c = 0; c < NC; ++c) b.template select<2 * kCB, 1>(c * 2 * kCB) = w4::s4_call_codes(raw, c0 + c);
  return b;
}
// gsum [kHS][kR][16] += x rows (the pack's [kHS x kR] entries)[k0, k0 + NC x 16) * B, per block in call order (the
// blocks of hm only).
template <int kR, int kHS, int NC>
inline void dot_calls(esimd::simd<float, kHS * kR * kW> &gsum, esimd::simd<bf16, NC * 2 * w4::kCallBytes> b, const bf16 *x, int ld, int k0,
                      uint32_t hm, const RowPack<kHS * kR> &p) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes, kK = NC * kKCall;
#pragma unroll
  for (int hh = 0; hh < kHS; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::simd<bf16, kR * kK> a;
#pragma unroll
    for (int r = 0; r < kR; ++r) a.template select<kK, 1>(r * kK) = esimd::block_load<bf16, kK>(x + static_cast<size_t>(p.row[hh * kR + r]) * ld + k0);
    esimd::simd<float, kR * kW> gs = gsum.template select<kR * kW, 1>(hh * kR * kW);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      esimd::simd<bf16, kR * kKCall> at;
#pragma unroll
      for (int r = 0; r < kR; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * kK + c * kKCall);
      const esimd::simd<bf16, 2 * kCB> bc = b.template select<2 * kCB, 1>(c * 2 * kCB);
      gs = ::arc_dg2::dpas<8, kR, float, float, bf16, bf16>(gs, bc, at);
    }
    gsum.template select<kR * kW, 1>(hh * kR * kW) = gs;
  }
}

// the 16- / 32-row shapes: 8-row blocks per item.
// The 64-row shape: one body still computes at most four blocks (eight blocks of accumulators do not
// fit the registers), so a slot with more than 32 rows runs the four-block body once per 32-row window of its pack.
inline constexpr int kBodyBlocksMax = 4;
template <int MC>
inline constexpr int kBlockRows = MC > 8 ? 8 : MC;  // rows of one DPAS chain
template <int MC>
inline constexpr int kHalvesOf = MC > 8 ? std::min(MC / 8, kBodyBlocksMax) : 1;  // blocks one body computes
template <int MC>
inline constexpr int kWindowsOf = MC / (kHalvesOf<MC> * kBlockRows<MC>);  // packed-row windows of a slot (2 at 64 rows)
// On the 64-row shape a routed slot of 9-16 rows runs the two-block body (the 16-row shape's): with every multi-block
// slot in the window loop, gate_up + down cost more per layer than with this tier.
template <int MC>
inline constexpr bool kTwoBlockTier = kWindowsOf<MC> > 1;
// A routed slot's row count from its mask words (hi: rows 32-63; hi2/hi3: rows 64-127, 0 below their shapes).
inline int slot_row_count(uint32_t lo, uint32_t hi, uint32_t hi2 = 0u, uint32_t hi3 = 0u) {
  return __builtin_popcount(lo) + __builtin_popcount(hi) + __builtin_popcount(hi2) + __builtin_popcount(hi3);
}
// The first row of block hh of the shared slot's pack (its rows are consecutive): hh x 8 on the shapes of one window (a
// constant), the pack's entry on the 64-row shape, whose second window starts at row 32.
template <int MC, int kN>
inline int block_row0(const RowPack<kN> &pk, int hh) SYCL_ESIMD_FUNCTION {
  if constexpr (kWindowsOf<MC> > 1) return pk.row[hh * kBlockRows<MC>];
  else return hh * kBlockRows<MC>;
}

// The h and partial scratch hold one row (max(inter, shared_inter) bf16 / hidden fp32) per entry. Up to 32 rows the
// entry of (slot u, row r) is u x kM + r at the launch's shape kM: [slot][row] (the CPU path, rot_quant and the A8 h
// use it). The 64-row shape numbers them by (row, rank): entry r x (topk + 1) + j is row r's j-th listed slot (the
// route's row_slot, ascending), entry r x (topk + 1) + topk its shared slot. A [slot][row] 64-row scratch takes
// (64 topk + 1) x 64 entries, of which a step uses at most 64 (topk + 1); by rank the 64-row shape fits in the 32-row
// shape's entries (moe_scratch_entries), which gives the cards' VRAM back to the KV pool. Every reader loads the same
// row from its entry, so the sums keep their bits.
template <int kM>
inline constexpr bool kRankedScratch = kM > kStepRows32;
// Row r's ranked entry of its j-th listed slot (j = topk: the shared slot).
inline int ranked_entry(int r, int j, int topk) SYCL_ESIMD_FUNCTION { return r * (topk + 1) + j; }
// Slot u's place in row r's list (the route's row_slot: row_n ascending slot ids), with one load of the list.
inline int listed_rank(const MoeRoute *rt, int u, int r) SYCL_ESIMD_FUNCTION {
  static_assert(kMoeMaxTopk == 16, "a row's slot list is one 16-lane load");
  const esimd::simd<int16_t, kMoeMaxTopk> list = esimd::block_load<int16_t, kMoeMaxTopk>(&rt->row_slot[r][0], esimd::properties{esimd::alignment<4>});
  const esimd::simd<int16_t, kMoeMaxTopk> lane(0, 1);
  const esimd::simd_mask<kMoeMaxTopk> before = (list < static_cast<int16_t>(u)) & (lane < static_cast<int16_t>(rt->row_n[r]));
  return static_cast<int>(esimd::cbit(esimd::pack_mask(before)));
}
// The entry of (slot u, row r) at the launch's shape kM (u == slots: the shared slot).
template <int kM>
inline int scratch_entry(const MoeRoute *rt, int u, int r, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return ranked_entry(r, u == slots ? topk : listed_rank(rt, u, r), topk);
  else return u * kM + r;
}
// A slot's rows are addressed as entry_base(u) + row_entry(r): [slot][row] = the slot's block + the row, ranked = 0 + the
// row's entry. So the 1-32-row shapes keep their address arithmetic as it was.
template <int kM>
inline int entry_base(int u) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return 0;
  else return u * kM;
}
template <int kM>
inline int row_entry(const MoeRoute *rt, int u, int r, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return scratch_entry<kM>(rt, u, r, slots, topk);
  else return r;
}
// Entries from one row of the shared slot to the next (the shared slot holds every row, so its entries are evenly spaced).
template <int kM>
inline int shared_entry_pitch(int topk) {
  return kRankedScratch<kM> ? topk + 1 : 1;
}
// A pack's rows as row_entry values of slot u: the h / partial rows the pack names sit at (entry_base + entry) x width.
template <int kM, int kN>
inline RowPack<kN> entries_of(RowPack<kN> pk, const MoeRoute *rt, int u, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) {
#pragma unroll
    for (int i = 0; i < kN; ++i) pk.row[i] = scratch_entry<kM>(rt, u, pk.row[i], slots, topk);
  }
  return pk;
}

// int8 dense tile (layout of pack_dense_i8, full groups only), calls [c0, c1) of k:
// fp32 [kM][16] sum before the row scale.
// The calls' loads go out NP at a time before their DPAS. The shared
// expert's items walk 20 (gate_up, k split 8) / 10 (down, k split 2) calls, and as a load -> DPAS -> load chain
// that was the launch's critical path (the routed W4A8 items walk 2-3 blocks; a synthetic 55 x 64-item launch
// with a 3-deep chain already runs at the card's bandwidth. The DPAS order is
// unchanged: the same bits.
template <int kM, int NP = 2>
inline esimd::simd<float, kM * kW> i8_dot(const int8_t *w, int tiles, int t, const bf16 *x, int ld, int c0, int c1) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kM * kW> acc(0.f);
  for (int cb = c0; cb < c1; cb += NP) {
    const int n = c1 - cb < NP ? c1 - cb : NP;
    esimd::simd<int8_t, NP * kCallElems> wv;
    esimd::simd<bf16, NP * kM * kKCall> av;
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < n) {
        const int ci = cb + i, g = ci / kDenseCalls, j = ci % kDenseCalls;
        const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems) + static_cast<size_t>(j) * kCallElems;
        wv.template select<kCallElems, 1>(i * kCallElems) = esimd::block_load<int8_t, kCallElems>(w + base);
#pragma unroll
        for (int r = 0; r < kM; ++r)
          av.template select<kKCall, 1>((i * kM + r) * kKCall) = esimd::block_load<bf16, kKCall>(x + static_cast<size_t>(r) * ld + ci * kKCall);
      }
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < n) {
        const esimd::simd<int8_t, kCallElems> c = wv.template select<kCallElems, 1>(i * kCallElems);
        const esimd::simd<float, kCallElems> f = c;  // exact
        const esimd::simd<bf16, kCallElems> b(f);
        const esimd::simd<bf16, kM * kKCall> at = av.template select<kM * kKCall, 1>(i * kM * kKCall);
        acc = ::arc_dg2::dpas<8, kM, float, float, bf16, bf16>(acc, b, at);
      }
  }
  return acc;
}

// ---- launch 2: route ----------------------------------------------------------------------------
// One work-group, one 16-lane sub-group per row. The launch is one chain of latencies (an item per hardware thread, no
// work to spread), so each phase keeps its dependent chain short and nothing waits on a global round trip it could
// have issued earlier:
// - lane l holds experts l, l + 16, l + 32, ... as keys (route_key: order-preserving bf16 value << 16 | 0xffff - id):
//   one load message reads 16 adjacent logits. Keys are unique, so a maximum is the larger value, then the lower id;
// - K passes: the lane's tree maximum, the sub-group maximum, the winner cleared; lane j keeps pass j's key;
// - the softmax over lanes < K: one sub-group sum, the same lanes in the same order whatever the layout;
// - the list is ascending expert id over this card's list range. Lane j of row r ORs bit r into the expert's row mask
//   and the expert's bit into a presence bitmap (SLM); after one barrier an expert's slot is the count of present
//   experts below it (bits_below), so every lane knows its slot without a work-group scan. The expert's first row
//   writes its list entry (id, blob, row mask, hits, the zeros of the rows not routed to it), every lane its own
//   weight and its row slot (its expert's rank among the row's listed experts, from the sub-group's other lanes);
// - the lane's expert's blob pointer and hit counter are read right after the selection, so their round trip runs
//   under the barriers. Hits (optional, device [experts]) += 1 per expert of the list: the decode reads the server's
//   hot-expert ranking counts. Each expert has one writer (its first row), so a plain add is race-free.
// Per-row rule for the CPU path: a row hands the layer's pool experts it routes to (cold[] == 2) to the host pool when
// it routes to at least cpu.min_cold of them (a sub-group sum over its top-k lanes), so a (row, expert) pair's unit is
// a function of that row alone. Experts with pool rows (a second bitmap) go to cpu_slot / cpu_blob / cpu_mask (the
// pool's rows) and the mailbox in list order (index = pool experts below it); an expert whose every row is the pool's
// gets a null blob[] entry (gate_up / down skip it), one that other rows need stays on the card (the wait launch
// overwrites only the pool's rows of its partial). Then x's rows to cpu.x and the request number (a device counter:
// unique per graph replay) to the mailbox after a system-scope release fence. A per-row rule keeps a sequence's bits
// from depending on its batch-mates' routes.
template <int kM, int PER, bool kCpu, bool kFull>
sycl::event route(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                  uint32_t *hits = nullptr, const bf16 *xin = nullptr, const uint8_t *cold = nullptr, MoeCpuLink cpu = {},const int32_t *width270=nullptr) {
  static_assert(kM==8 && PER==16 && !kCpu && kFull);
  const int H=s.hidden;
  // The PER=16 instantiation exists only for full TP2 Qwen4 verify.
  constexpr bool dg2 = PER==16 && kFull && kM==8 && !kCpu;
  const int E=dg2?256:s.experts, K=dg2?8:s.topk, card=s.card, cards=dg2?2:s.cards, per_ep=E/cards;
  const int l0=(dg2||s.tp)?0:card*per_ep, l1=(dg2||s.tp)?E:(card+1)*per_ep;  // the list's experts
  const int T = s.shared_inter / kW;
  // Xe2 caps work-groups at 1,024 items (64 sub-groups of 16 lanes): at kM = 128 each sub-group handles two row passes
  // (r and r + 64), reusing key[PER] across passes while keeping kItems == 1,024.
  constexpr int kRouteGroupRows = kM > kStepRows64 ? kStepRows64 : kM;
  constexpr int kRowPasses = kM / kRouteGroupRows;
  static_assert(kM % kRouteGroupRows == 0, "moe route: kM divisible by kRouteGroupRows");
  constexpr int kItems = kRouteGroupRows * kRouteLanes;
  // The 64- and 128-row shapes (kWide): an expert's rows are 2 or 4 mask words. Each lane writes its own weight into
  // the record; the <= 32-row shapes also write the zeros of a slot's unrouted rows (wide records hold a row's own
  // slots only: the combine reads no others).
  constexpr bool kWide = kM > kStepRows32;
  constexpr bool kWide128 = kM > kStepRows64;
  constexpr int kMaskWords = kWide128 ? 4 : kWide ? 2 : 1;
  static_assert(!kWide || !kCpu, "moe route: the CPU path stops at 32 rows");
  constexpr int kEntries = PER * kRouteLanes;  // the experts an instance can list (>= l1 - l0)
  constexpr int kPerItem = std::max(1, kEntries / kItems);  // table entries an item zeroes
  constexpr int kBitWords = kEntries / 32;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> mask(sycl::range<1>(kEntries * kMaskWords), h);  // [expert][word]: its rows
    sycl::local_accessor<uint32_t, 1> present(sycl::range<1>(kBitWords), h);  // bit e: expert e is listed
    sycl::local_accessor<uint32_t, 1> cmask(sycl::range<1>(kCpu ? kEntries : 1), h);  // the pool's rows per expert
    sycl::local_accessor<uint32_t, 1> pooled(sycl::range<1>(kCpu ? kBitWords : 1), h);  // bit e: expert e has pool rows
    h.parallel_for<MoeRouteK<kM, PER, kCpu, kFull>>(
        sycl::nd_range<1>(kItems, kItems), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kRouteLanes)]] {
          const auto sg = it.get_sub_group();
          const int r0 = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int i = static_cast<int>(it.get_local_linear_id());
#pragma unroll
          for (int x = 0; x < kPerItem; ++x) {
            const int e = i * kPerItem + x;
            if (e < l1 - l0) {
#pragma unroll
              for (int mw = 0; mw < kMaskWords; ++mw) mask[e * kMaskWords + mw] = 0u;
              if constexpr (kCpu) cmask[e] = 0u;
            }
          }
          if (i < kBitWords) {
            present[i] = 0u;
            if constexpr (kCpu) pooled[i] = 0u;
          }
          const bool cpu_on = kCpu && cpu.mail != nullptr && rows >= cpu.min_rows && cpu.state[1] != 0u;
          int p_my_e[kRowPasses], p_el[kRowPasses], p_rank[kRowPasses], p_n_pool[kRowPasses];
          float p_wv[kRowPasses];
          bool p_in[kRowPasses], p_pool_e[kRowPasses];
          const uint8_t *p_blob[kRowPasses];
          uint32_t p_hit[kRowPasses];
#pragma unroll
          for (int p = 0; p < kRowPasses; ++p) {
            const int r = r0 + p * kRouteGroupRows;
            const float *lr = logits + static_cast<size_t>(r) * ld + lane;
            uint32_t key[PER];
#pragma unroll
            for (int x = 0; x < PER; ++x) {  // (kFull: every lane's PER keys exist; else a clamped load, then a select)
              const int e = x * kRouteLanes + lane;
              const bool live = kFull || e < E;
              key[x] = live ? route_key(lr[live ? x * kRouteLanes : 0], e) : 0u;
            }
            const float gate_logit = logits[static_cast<size_t>(r) * ld + E];  // the shared expert's, read with the keys
            uint32_t mine = 0u, top = 0u;  // lane j < K: the j-th largest key; top: the largest
            static_assert(PER==16 && kRouteLanes==16 && dg2);
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[2];key[3]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[5];key[4]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[7],y=key[6];key[7]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[8],y=key[9];key[8]=sycl::max(x,y);key[9]=sycl::min(x,y);}
          {const uint32_t x=key[11],y=key[10];key[11]=sycl::max(x,y);key[10]=sycl::min(x,y);}
          {const uint32_t x=key[12],y=key[13];key[12]=sycl::max(x,y);key[13]=sycl::min(x,y);}
          {const uint32_t x=key[15],y=key[14];key[15]=sycl::max(x,y);key[14]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[2];key[0]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[3];key[1]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[4];key[6]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[7],y=key[5];key[7]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[8],y=key[10];key[8]=sycl::max(x,y);key[10]=sycl::min(x,y);}
          {const uint32_t x=key[9],y=key[11];key[9]=sycl::max(x,y);key[11]=sycl::min(x,y);}
          {const uint32_t x=key[14],y=key[12];key[14]=sycl::max(x,y);key[12]=sycl::min(x,y);}
          {const uint32_t x=key[15],y=key[13];key[15]=sycl::max(x,y);key[13]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[3];key[2]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[4];key[5]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[7],y=key[6];key[7]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[8],y=key[9];key[8]=sycl::max(x,y);key[9]=sycl::min(x,y);}
          {const uint32_t x=key[10],y=key[11];key[10]=sycl::max(x,y);key[11]=sycl::min(x,y);}
          {const uint32_t x=key[13],y=key[12];key[13]=sycl::max(x,y);key[12]=sycl::min(x,y);}
          {const uint32_t x=key[15],y=key[14];key[15]=sycl::max(x,y);key[14]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[4];key[0]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[5];key[1]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[6];key[2]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[7];key[3]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[12],y=key[8];key[12]=sycl::max(x,y);key[8]=sycl::min(x,y);}
          {const uint32_t x=key[13],y=key[9];key[13]=sycl::max(x,y);key[9]=sycl::min(x,y);}
          {const uint32_t x=key[14],y=key[10];key[14]=sycl::max(x,y);key[10]=sycl::min(x,y);}
          {const uint32_t x=key[15],y=key[11];key[15]=sycl::max(x,y);key[11]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[2];key[0]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[3];key[1]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[6];key[4]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[7];key[5]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[10],y=key[8];key[10]=sycl::max(x,y);key[8]=sycl::min(x,y);}
          {const uint32_t x=key[11],y=key[9];key[11]=sycl::max(x,y);key[9]=sycl::min(x,y);}
          {const uint32_t x=key[14],y=key[12];key[14]=sycl::max(x,y);key[12]=sycl::min(x,y);}
          {const uint32_t x=key[15],y=key[13];key[15]=sycl::max(x,y);key[13]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[3];key[2]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[5];key[4]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[7];key[6]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[9],y=key[8];key[9]=sycl::max(x,y);key[8]=sycl::min(x,y);}
          {const uint32_t x=key[11],y=key[10];key[11]=sycl::max(x,y);key[10]=sycl::min(x,y);}
          {const uint32_t x=key[13],y=key[12];key[13]=sycl::max(x,y);key[12]=sycl::min(x,y);}
          {const uint32_t x=key[15],y=key[14];key[15]=sycl::max(x,y);key[14]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[8];key[0]=sycl::max(x,y);key[8]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[9];key[1]=sycl::max(x,y);key[9]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[10];key[2]=sycl::max(x,y);key[10]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[11];key[3]=sycl::max(x,y);key[11]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[12];key[4]=sycl::max(x,y);key[12]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[13];key[5]=sycl::max(x,y);key[13]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[14];key[6]=sycl::max(x,y);key[14]=sycl::min(x,y);}
          {const uint32_t x=key[7],y=key[15];key[7]=sycl::max(x,y);key[15]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[4];key[0]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[5];key[1]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[6];key[2]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[7];key[3]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[8],y=key[12];key[8]=sycl::max(x,y);key[12]=sycl::min(x,y);}
          {const uint32_t x=key[9],y=key[13];key[9]=sycl::max(x,y);key[13]=sycl::min(x,y);}
          {const uint32_t x=key[10],y=key[14];key[10]=sycl::max(x,y);key[14]=sycl::min(x,y);}
          {const uint32_t x=key[11],y=key[15];key[11]=sycl::max(x,y);key[15]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[2];key[0]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[3];key[1]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[6];key[4]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[7];key[5]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[8],y=key[10];key[8]=sycl::max(x,y);key[10]=sycl::min(x,y);}
          {const uint32_t x=key[9],y=key[11];key[9]=sycl::max(x,y);key[11]=sycl::min(x,y);}
          {const uint32_t x=key[12],y=key[14];key[12]=sycl::max(x,y);key[14]=sycl::min(x,y);}
          {const uint32_t x=key[13],y=key[15];key[13]=sycl::max(x,y);key[15]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[3];key[2]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[5];key[4]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[7];key[6]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[8],y=key[9];key[8]=sycl::max(x,y);key[9]=sycl::min(x,y);}
          {const uint32_t x=key[10],y=key[11];key[10]=sycl::max(x,y);key[11]=sycl::min(x,y);}
          {const uint32_t x=key[12],y=key[13];key[12]=sycl::max(x,y);key[13]=sycl::min(x,y);}
          {const uint32_t x=key[14],y=key[15];key[14]=sycl::max(x,y);key[15]=sycl::min(x,y);}
          {uint32_t v[8];
          v[0]=sycl::max(key[0],sycl::permute_group_by_xor(sg,key[7],1));
          v[1]=sycl::max(key[1],sycl::permute_group_by_xor(sg,key[6],1));
          v[2]=sycl::max(key[2],sycl::permute_group_by_xor(sg,key[5],1));
          v[3]=sycl::max(key[3],sycl::permute_group_by_xor(sg,key[4],1));
          v[4]=sycl::max(key[4],sycl::permute_group_by_xor(sg,key[3],1));
          v[5]=sycl::max(key[5],sycl::permute_group_by_xor(sg,key[2],1));
          v[6]=sycl::max(key[6],sycl::permute_group_by_xor(sg,key[1],1));
          v[7]=sycl::max(key[7],sycl::permute_group_by_xor(sg,key[0],1));
          key[0]=v[0];
          key[1]=v[1];
          key[2]=v[2];
          key[3]=v[3];
          key[4]=v[4];
          key[5]=v[5];
          key[6]=v[6];
          key[7]=v[7];
          }
          {const uint32_t x=key[0],y=key[4];key[0]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[5];key[1]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[6];key[2]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[7];key[3]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[2];key[0]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[3];key[1]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[6];key[4]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[7];key[5]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[3];key[2]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[5];key[4]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[7];key[6]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {uint32_t v[8];
          v[0]=sycl::max(key[0],sycl::permute_group_by_xor(sg,key[7],2));
          v[1]=sycl::max(key[1],sycl::permute_group_by_xor(sg,key[6],2));
          v[2]=sycl::max(key[2],sycl::permute_group_by_xor(sg,key[5],2));
          v[3]=sycl::max(key[3],sycl::permute_group_by_xor(sg,key[4],2));
          v[4]=sycl::max(key[4],sycl::permute_group_by_xor(sg,key[3],2));
          v[5]=sycl::max(key[5],sycl::permute_group_by_xor(sg,key[2],2));
          v[6]=sycl::max(key[6],sycl::permute_group_by_xor(sg,key[1],2));
          v[7]=sycl::max(key[7],sycl::permute_group_by_xor(sg,key[0],2));
          key[0]=v[0];
          key[1]=v[1];
          key[2]=v[2];
          key[3]=v[3];
          key[4]=v[4];
          key[5]=v[5];
          key[6]=v[6];
          key[7]=v[7];
          }
          {const uint32_t x=key[0],y=key[4];key[0]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[5];key[1]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[6];key[2]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[7];key[3]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[2];key[0]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[3];key[1]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[6];key[4]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[7];key[5]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[3];key[2]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[5];key[4]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[7];key[6]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {uint32_t v[8];
          v[0]=sycl::max(key[0],sycl::permute_group_by_xor(sg,key[7],4));
          v[1]=sycl::max(key[1],sycl::permute_group_by_xor(sg,key[6],4));
          v[2]=sycl::max(key[2],sycl::permute_group_by_xor(sg,key[5],4));
          v[3]=sycl::max(key[3],sycl::permute_group_by_xor(sg,key[4],4));
          v[4]=sycl::max(key[4],sycl::permute_group_by_xor(sg,key[3],4));
          v[5]=sycl::max(key[5],sycl::permute_group_by_xor(sg,key[2],4));
          v[6]=sycl::max(key[6],sycl::permute_group_by_xor(sg,key[1],4));
          v[7]=sycl::max(key[7],sycl::permute_group_by_xor(sg,key[0],4));
          key[0]=v[0];
          key[1]=v[1];
          key[2]=v[2];
          key[3]=v[3];
          key[4]=v[4];
          key[5]=v[5];
          key[6]=v[6];
          key[7]=v[7];
          }
          {const uint32_t x=key[0],y=key[4];key[0]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[5];key[1]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[6];key[2]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[7];key[3]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[2];key[0]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[3];key[1]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[6];key[4]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[7];key[5]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[3];key[2]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[5];key[4]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[7];key[6]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {uint32_t v[8];
          v[0]=sycl::max(key[0],sycl::permute_group_by_xor(sg,key[7],8));
          v[1]=sycl::max(key[1],sycl::permute_group_by_xor(sg,key[6],8));
          v[2]=sycl::max(key[2],sycl::permute_group_by_xor(sg,key[5],8));
          v[3]=sycl::max(key[3],sycl::permute_group_by_xor(sg,key[4],8));
          v[4]=sycl::max(key[4],sycl::permute_group_by_xor(sg,key[3],8));
          v[5]=sycl::max(key[5],sycl::permute_group_by_xor(sg,key[2],8));
          v[6]=sycl::max(key[6],sycl::permute_group_by_xor(sg,key[1],8));
          v[7]=sycl::max(key[7],sycl::permute_group_by_xor(sg,key[0],8));
          key[0]=v[0];
          key[1]=v[1];
          key[2]=v[2];
          key[3]=v[3];
          key[4]=v[4];
          key[5]=v[5];
          key[6]=v[6];
          key[7]=v[7];
          }
          {const uint32_t x=key[0],y=key[4];key[0]=sycl::max(x,y);key[4]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[5];key[1]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[6];key[2]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[3],y=key[7];key[3]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[2];key[0]=sycl::max(x,y);key[2]=sycl::min(x,y);}
          {const uint32_t x=key[1],y=key[3];key[1]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[6];key[4]=sycl::max(x,y);key[6]=sycl::min(x,y);}
          {const uint32_t x=key[5],y=key[7];key[5]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          {const uint32_t x=key[0],y=key[1];key[0]=sycl::max(x,y);key[1]=sycl::min(x,y);}
          {const uint32_t x=key[2],y=key[3];key[2]=sycl::max(x,y);key[3]=sycl::min(x,y);}
          {const uint32_t x=key[4],y=key[5];key[4]=sycl::max(x,y);key[5]=sycl::min(x,y);}
          {const uint32_t x=key[6],y=key[7];key[6]=sycl::max(x,y);key[7]=sycl::min(x,y);}
          top=key[0];
          if(lane==0)mine=key[0];
          if(lane==1)mine=key[1];
          if(lane==2)mine=key[2];
          if(lane==3)mine=key[3];
          if(lane==4)mine=key[4];
          if(lane==5)mine=key[5];
          if(lane==6)mine=key[6];
          if(lane==7)mine=key[7];
        const int my_e = lane < K ? route_key_expert(mine) : 0;
            const float my_v = lane < K ? route_key_value(mine) : 0.f;
            const float ex = lane < K ? sycl::exp(my_v - route_key_value(top)) : 0.f;
            const float z = sycl::reduce_over_group(sg, ex, sycl::plus<float>());
            const float wv = ex / z;
            if (lane < K) {
              rt->ids[r][lane] = my_e;
              rt->topw[r][lane] = wv;
            }
            if (lane == 0) rt->shared_gate[r] = 1.f / (1.f + sycl::exp(-static_cast<float>(bf16(gate_logit))));
            // The list covers this card's experts (EP) or all of them (TP).
            const bool in = lane < 8;
            const int el = in ? my_e - l0 : 0;
            const uint8_t *blob = in && blobs ? blobs[el] : nullptr;
            const uint32_t hit = in && hits ? hits[my_e] : 0u;
            const bool pool_e = cpu_on && in && cold[el] == 2;
            const int n_pool = cpu_on ? sycl::reduce_over_group(sg, pool_e ? 1 : 0, sycl::plus<int>()) : 0;  // this row's pool experts
            // The row's listed experts' count (its slot list: below, the combine's)
            const int n_in=8;
            if (lane == 0) rt->row_n[r] = n_in;
            int rank=0;
        #pragma unroll
        for(int k2=0;k2<8;k2++) {
          rank+=int(sycl::select_from_group(sg,my_e,k2)<my_e);
        }
        p_my_e[p] = my_e;
            p_el[p] = el;
            p_rank[p] = rank;
            p_wv[p] = wv;
            p_in[p] = in;
            p_blob[p] = blob;
            p_hit[p] = hit;
            p_pool_e[p] = pool_e;
            p_n_pool[p] = n_pool;
          }
          sycl::group_barrier(it.get_group());  // the tables zeroed
          auto atomic_or = [](uint32_t &word, uint32_t bit) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(word)
                .fetch_or(bit);
          };
#pragma unroll
          for (int p = 0; p < kRowPasses; ++p) {
            if (!p_in[p]) continue;
            const int r = r0 + p * kRouteGroupRows;
            const int el = p_el[p];
            atomic_or(mask[el * kMaskWords + (kWide ? r >> 5 : 0)], 1u << (kWide ? r & 31 : r));
            atomic_or(present[el >> 5], 1u << (el & 31));
            if constexpr (kCpu) {
              if (p_pool_e[p] && p_n_pool[p] >= cpu.min_cold) {
                atomic_or(cmask[el], 1u << r);
                atomic_or(pooled[el >> 5], 1u << (el & 31));
              }
            }
          }
          sycl::group_barrier(it.get_group());
          uint32_t listed[kBitWords];
#pragma unroll
          for (int w = 0; w < kBitWords; ++w) listed[w] = present[w];
          if (i == 0) {
            rt->count = bits_total(listed);
            rt->shared_lo = card * T / cards;
            rt->shared_hi = (card + 1) * T / cards;
          }
          int n_cpu = 0, cpu_index = kMoeCpuMax;  // the expert's index among the pool's experts (kMoeCpuMax: none)
          if constexpr (kCpu) {
            uint32_t pool_bits[kBitWords];
#pragma unroll
            for (int w = 0; w < kBitWords; ++w) pool_bits[w] = cpu_on ? pooled[w] : 0u;
            n_cpu = sycl::min(bits_total(pool_bits), kMoeCpuMax);  // <= rows x topk <= kMoeCpuMax (setup checks)
            if (p_in[0] && cmask[p_el[0]] != 0u) cpu_index = bits_below(pool_bits, p_el[0]);
          }
#pragma unroll
          for (int p = 0; p < kRowPasses; ++p) {
            if (!p_in[p]) continue;
            const int r = r0 + p * kRouteGroupRows;
            const int el = p_el[p];
            const int slot = bits_below(listed, el);
            rt->row_slot[r][p_rank[p]] = static_cast<int16_t>(slot);
            rt->weight[r][slot] = p_wv[p];
            // Only the eight-row, resident top-8 TP2 specialization uses the spare
            // second eight topw lanes. For compact output the unused rows 8..71
            // of the 128-row table hold one rank per active (slot, row).
            if constexpr(kM==8&&PER==16&&!kCpu&&kFull){
              static_assert(kMoeMaxTopk>=16&&kMoeRows>=72);
              rt->topw[r][8+p_rank[p]]=p_wv[p];
              rt->row_slot[8+slot][r]=static_cast<int16_t>(p_rank[p]);
            }
            const uint32_t mk = mask[el * kMaskWords];
            const uint32_t mk_hi = kWide ? mask[el * kMaskWords + 1] : 0u;
            const uint32_t mk_hi2 = kWide128 ? mask[el * kMaskWords + 2] : 0u;
            const uint32_t mk_hi3 = kWide128 ? mask[el * kMaskWords + 3] : 0u;
            int first = 0;
            if constexpr (kWide128) {
              first = mk != 0u       ? sycl::ctz(mk)
                    : mk_hi != 0u    ? 32 + sycl::ctz(mk_hi)
                    : mk_hi2 != 0u   ? 64 + sycl::ctz(mk_hi2)
                                     : 96 + sycl::ctz(mk_hi3 | 0x80000000u);
            } else {
              first = mk != 0u ? sycl::ctz(mk) : 32 + sycl::ctz(mk_hi | 0x80000000u);
            }
            if (r == first) {  // the expert's list entry
              const uint8_t *b = p_blob[p];
              if constexpr (kCpu) {
                if (cpu_index < kMoeCpuMax) {  // the pool's rows of it
                  const uint32_t cm = cmask[el];
                  rt->cpu_slot[cpu_index] = slot;
                  rt->cpu_blob[cpu_index] = b;
                  rt->cpu_mask[cpu_index] = cm;
                  cpu.mail->mask[cpu_index] = cm;
                  cpu.mail->blob[cpu_index] = reinterpret_cast<uint64_t>(b);
                  if (cm == mk) b = nullptr;  // every row the pool's: the card skips it
                }
              }
              rt->expert[slot] = p_my_e[p];
              rt->blob[slot] = b;
              const unsigned pad270=width270?((unsigned(*width270)>>24)&7u):0u;
              rt->mask[slot] = mk & (255u>>pad270);
              if constexpr (kWide) rt->mask_hi[slot] = mk_hi;
              if constexpr (kWide128) {
                rt->mask_hi2[slot] = mk_hi2;
                rt->mask_hi3[slot] = mk_hi3;
              }
              if (hits) hits[p_my_e[p]] = p_hit[p] + 1u;
              if constexpr (!kWide) {
#pragma unroll
                for (int rr = 0; rr < kM; ++rr)
                  if (!((mk >> rr) & 1u)) rt->weight[rr][slot] = 0.f;
              }
            }
          }
          if (cpu.mail && i == 0) rt->cpu_n = n_cpu;
          if (kCpu && n_cpu > 0) {  // uniform: x's rows to the pool, then the request
            using v4 = sycl::vec<uint32_t, 4>;
            const int chunks = rows * (H / 8);  // 16-byte chunks of the bf16 rows
            const v4 *src = reinterpret_cast<const v4 *>(xin);
            v4 *dst = reinterpret_cast<v4 *>(cpu.x);
            for (int w = i; w < chunks; w += kItems) dst[w] = src[w];
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::group_barrier(it.get_group());
            if (i == 0) {
              cpu.mail->n = n_cpu;
              cpu.mail->rows = rows;
              const uint32_t c = cpu.state[0] + 1u;
              cpu.state[0] = c;
              rt->cpu_req = c;
              sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>(cpu.mail->req)
                  .store(c);
            }
          }
        });
  });
}

// The shared expert's work-groups lead the gate_up / down grids. The shared slot computes every
// row (int8 chains of a k part, 1-4 blocks) and, dispatched last, was the launch's tail. Work-group slot g: 0 = the shared slot
// (`slots`), then the routed slots in list order.
inline int slot_of_group(int g, int slots) { return g == 0 ? slots : g - 1; }

// The routed experts' weights are read once per step, so their loads stream
// past L1 and do not allocate in L2 (L1 streaming + L2 uncached), which keeps the 24 MiB L2 for what a step reuses.
// The hints change no bits.
template <int N,int Cache842=0>
inline esimd::simd<uint8_t, N> wload(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  static_assert(Cache842>=0 && Cache842<=4);
  constexpr auto l1= Cache842==1 || Cache842==2 ? esimd::cache_hint::uncached :
                     Cache842==3 ? esimd::cache_hint::cached : esimd::cache_hint::streaming;
  constexpr auto l2= Cache842>=2 ? esimd::cache_hint::cached : esimd::cache_hint::uncached;
  constexpr auto kStream=esimd::properties{esimd::cache_hint_L1<l1>,esimd::cache_hint_L2<l2>,esimd::alignment<64>};
  // DG2: at most eight 32-byte GRFs per uncached/streaming LSC message.
  if constexpr (N <= 256) {
    return esimd::block_load<uint8_t, N>(p, kStream);
  } else {
    static_assert(N%256==0);
    esimd::simd<uint8_t, N> value;
#pragma unroll
    for (int j=0; j<N; j+=256) value.template select<256,1>(j)=esimd::block_load<uint8_t,256>(p+j,kStream);
    return value;
  }
}
template<int Cache842=0>
inline esimd::simd<uint8_t, kW4BlockBytes> wload_block(const uint8_t *p) SYCL_ESIMD_FUNCTION {  // w4:load_block, streamed
  esimd::simd<uint8_t, kW4BlockBytes> raw;
  raw.template select<512, 1>(0) = wload<512,Cache842>(p);
  raw.template select<512, 1>(512) = wload<512,Cache842>(p + 512);
  return raw;
}

// ---- W8 (MoeWFmt::w8r1): int8 rows, an fp32 scale per output row, bf16 activations ------------------------------------
// A (128-k group, 16-column tile) block is 2,048 codes in pack_dense_i8's order (8 calls x 256, the bf16 VNNI order of a
// DPAS B operand), streamed past L1 / L2 like the W4 blocks. Each call widens to bf16 exactly (dense.cpp load_call<i8>'s
// conversion) and feeds the slot's DPAS chains, which run on across the groups of a k part: no per-group scale. The
// parts are summed in part order, then the row scale is applied once (gate_up / down epilogues): dense_gemm's int8 path,
// so a routed expert's sums are dense_gemm's on the same matrix at the same k split, bit for bit.
constexpr int kW8Block = kW8BlockBytes;  // 2048 (pack.hpp)
template <int N>
inline esimd::simd<int8_t, N> wload_i8(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                             esimd::alignment<64>};
  // DG2: at most eight 32-byte GRFs per uncached/streaming LSC message.
  if constexpr (N <= 256) {
    return esimd::block_load<int8_t, N>(reinterpret_cast<const int8_t *>(p), kStream);
  } else {
    static_assert(N%256==0);
    esimd::simd<int8_t, N> value;
#pragma unroll
    for (int j=0; j<N; j+=256) value.template select<256,1>(j)=esimd::block_load<int8_t,256>(reinterpret_cast<const int8_t *>(p)+j,kStream);
    return value;
  }
}
// acc [NB][kR][16] += the rows of the pack's blocks in hm (entries [hh kR, hh kR + kR), rows of `ld` elements at x) over
// k [k0, k0 + 128) . one W8 block: per 64-k pass four calls loaded and widened once for every block, DPAS in call order
// (dot_calls, the W4 multi-block bodies' walk).
template <int kR, int NB, int kN>
inline void w8_group(esimd::simd<float, NB * kR * kW> &acc, const uint8_t *blk, const bf16 *x, int ld, int k0, uint32_t hm,
                     const RowPack<kN> &pk) SYCL_ESIMD_FUNCTION {
  static_assert(kN == NB * kR, "w8_group: the pack holds the blocks' rows");
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    esimd::simd<bf16, 4 * kCallElems> b;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const esimd::simd<int8_t, kCallElems> cv = wload_i8<kCallElems>(blk + (kk * 4 + c) * kCallElems);
      const esimd::simd<float, kCallElems> f = cv;  // exact: |q| <= 127
      b.template select<kCallElems, 1>(c * kCallElems) = f;
    }
    dot_calls<kR, NB, 4>(acc, b, x, ld, k0 + kk * 4 * kKCall, hm, pk);
  }
}

// ---- launch 3: gate_up -> h ---------------------------------------------------------------------
// A8 (MoeShape:a8): the routed experts read x as int8 (sc.xq, one scale per (row, 128-group)
// in sc.xs) on s8 x s4 DPAS; the shared expert keeps bf16 x.
// `live` routed slots launched (rows x topk of the step: the route record never lists more) beside the shared
// slot's work-groups (the grid's first: slot_of_group); a 1-row step launched kM x topk slots, 3 of 4 of them
// work-groups that only read the count and returned. -1 = all.
// MC rows computed (1-2 for a 1-2-row step; h keeps the kM layout, rows >= MC not written), bf16 x only.
// The operands of one gate_up launch, shared by its work-group bodies.
struct GateUpArgs {
  int H, I, SI, slots, topk, tiles, tiles_i, HW, G, sgu_tiles;
  const MoeRoute *rt;
  bf16 *h;
  MoeBlobLayout lay;
  const int8_t *sgu;
  const float *sgu_scale;
  const uint8_t *xq;
  const float *xs;
  const bf16 *x, *xr;
};

// One gate_up work-group (slot u, tile j): its k parts' sums for NB packed blocks of KR rows (the shape's every block, or
// one), then h for the stored rows. A slot with one block runs the NB = 1 body - its registers are the
// 8-row body's, where the four-block 32-row body spills at 128 GRF. The body is a function over an operand struct,
// not a lambda in the kernel. KR: the rows of one DPAS chain, kBlockRows or (one block, bf16 x) a smaller row tier.
// W8: the routed slots read W8 blocks (MoeWFmt::w8r1; bf16 x only), one chain per k part, the row scale after the parts.
template <int kM, int KS, bool A8, int MC, int NB, int KR, bool W8, int kN>
inline void gate_up_group(const GateUpArgs &a, int lid, int u, int j, const uint8_t *blob, const RowPack<kN> &pk) SYCL_ESIMD_FUNCTION {
  constexpr int kHS = kHalvesOf<MC>, kR = KR, kAcc = kR * kW;
  static_assert(KR == kBlockRows<MC> || (NB == 1 && !A8), "gate_up: a row tier on the one-block bf16 body only");
  static_assert(NB == 1 || NB == kHS || (NB == 2 && kTwoBlockTier<MC>), "gate_up: one block, a body's every block, or the two-block tier");
  static_assert(!W8 || !A8, "gate_up: W8 experts take bf16 x");
  const int proj = lid / KS, part = lid % KS;
  const bool shared = u == a.slots;
  const uint32_t hm = pack_blocks<kR>(pk.n);
  const int s_lo = a.rt->shared_lo;
  esimd::simd<float, NB * kAcc> acc(0.f);  // [block][kR][16]
  int col = j * kW;  // h column of this tile (the shared slot's: from its card's first tile)
  if (!shared) {
    if constexpr (W8) {  // one chain per k part over its groups (the row scales follow the parts' sum)
      const uint8_t *codes = blob + a.lay.gu_codes;
      const int nt = proj * a.tiles_i + j;
      for (int g = part * a.G / KS; g < (part + 1) * a.G / KS; ++g)
        w8_group<kR, NB>(acc, codes + (static_cast<size_t>(g) * 2 * a.tiles_i + nt) * kW8Block, a.xr, a.H, g * kGroup, hm, pk);
    } else {
    const uint8_t *codes = blob + a.lay.gu_codes;
    const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + a.lay.gu_scales);
    const int nt = proj * a.tiles_i + j;
    for (int g = part * a.G / KS; g < (part + 1) * a.G / KS; ++g) {
      const auto raw = wload_block(codes + (static_cast<size_t>(g) * 2 * a.tiles_i + nt) * kW4BlockBytes);
      const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * a.I + nt * kW);
      if constexpr (A8) {
        const auto b4 = raw;  // stored as s4 operands
#pragma unroll
        for (int hh = 0; hh < NB; ++hh) {
          if (!((hm >> hh) & 1u)) continue;  // a block with no packed rows
          esimd::simd<uint8_t, kR * kGroup> ah;
#pragma unroll
          for (int r = 0; r < kR; ++r)
            ah.template select<kGroup, 1>(r * kGroup) = esimd::block_load<uint8_t, kGroup>(a.xq + static_cast<size_t>(pk.row[hh * kR + r]) * a.H + g * kGroup);
          esimd::simd<int32_t, kAcc> gs = w4a8::dot_s8<kR, 4>(b4, ah);
          esimd::simd<float, kAcc> gf;
#pragma unroll
          for (int r = 0; r < kR; ++r) gf.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * a.xs[pk.row[hh * kR + r] * a.G + g];
          esimd::simd<float, kAcc> ab = acc.template select<kAcc, 1>(hh * kAcc);
          w4::apply_scale<kR>(ab, gf, scale);
          acc.template select<kAcc, 1>(hh * kAcc) = ab;
        }
      } else if constexpr (NB == 1) {
        w4::apply_scale<kR>(acc, w4::s4_group_dot<kR>(raw, a_group<kR>(a.xr, a.H, g * kGroup, pk)), scale);  // routed: the rotated x under MoeShape:rot
      } else {  // Each call's B once for every block (two 64-k passes: fewer live registers)
        esimd::simd<float, NB * kAcc> gsum(0.f);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) dot_calls<kR, NB, 4>(gsum, s4_calls<4>(raw, kk * 4), a.xr, a.H, g * kGroup + kk * 4 * kKCall, hm, pk);
#pragma unroll
        for (int hh = 0; hh < NB; ++hh) {
          if (!((hm >> hh) & 1u)) continue;
          esimd::simd<float, kAcc> ab = acc.template select<kAcc, 1>(hh * kAcc);
          w4::apply_scale<kR>(ab, gsum.template select<kAcc, 1>(hh * kAcc), scale);
          acc.template select<kAcc, 1>(hh * kAcc) = ab;
        }
      }
    }
    }  // (the int4 body)
  } else if constexpr (KR == kBlockRows<MC>) {  // the shared slot (every row: never a row tier)
    const int jt = s_lo + j, nt = proj * (a.SI / kW) + jt, calls = a.H / kKCall;
#pragma unroll
    for (int hh = 0; hh < NB; ++hh)
      acc.template select<kAcc, 1>(hh * kAcc) =
          i8_dot<kR>(a.sgu, a.sgu_tiles, nt, a.x + static_cast<size_t>(block_row0<MC>(pk, hh)) * a.H, a.H, part * calls / KS, (part + 1) * calls / KS);
    col = jt * kW;
    if (KS == 1) {
      const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(a.sgu_scale + nt * kW);
#pragma unroll
      for (int r = 0; r < NB * kR; ++r) acc.template select<kW, 1>(r * kW) *= sc16;
    }
  }
#pragma unroll
  for (int hh = 0; hh < NB; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((lid * NB + hh) * kAcc * sizeof(float)), acc.template select<kAcc, 1>(hh * kAcc));
  }
  esimd::barrier();
  if (lid != 0) return;
#pragma unroll
  for (int hh = 0; hh < NB; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::simd<float, kAcc> gs(0.f), us(0.f);
#pragma unroll
    for (int p = 0; p < KS; ++p) {
      gs += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>((p * NB + hh) * kAcc * sizeof(float)));
      us += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(((KS + p) * NB + hh) * kAcc * sizeof(float)));
    }
    if (shared && KS > 1) {
      const int jt = s_lo + j;
      const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(a.sgu_scale + jt * kW);
      const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(a.sgu_scale + (a.SI / kW + jt) * kW);
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        gs.template select<kW, 1>(r * kW) *= sg16;
        us.template select<kW, 1>(r * kW) *= su16;
      }
    }
    if constexpr (W8) {
      if (!shared) {  // the W8 row scales, once on the parts' sum (gate rows, then up rows of this card's columns)
        const float *rs = reinterpret_cast<const float *>(blob + a.lay.gu_scales);
        const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(rs + j * kW);
        const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(rs + a.I + j * kW);
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          gs.template select<kW, 1>(r * kW) *= sg16;
          us.template select<kW, 1>(r * kW) *= su16;
        }
      }
    }
    const esimd::simd<float, kAcc> gb = esimd::simd<bf16, kAcc>(gs);
    const esimd::simd<float, kAcc> ub = esimd::simd<bf16, kAcc>(us);
    // W8: the swiglu's product order pinned (w8_swiglu.hpp; the routed and the shared slot alike): left to the fast fp
    // model, the one-row bodies (MC = 1, the KR = 1 row tier) multiplied (g sigmoid(g)) u and the others (g u) sigmoid(g),
    // so a row's h depended on its step's rows. int4: the expression as it was.
    esimd::simd<bf16, kAcc> hv;
    if constexpr (W8) hv = w8sw::swiglu<kAcc>(gb, ub);
    else hv = gb * sigmoid_v<kAcc>(gb) * ub;
    bf16 *hp = a.h + static_cast<size_t>(entry_base<kM>(u)) * a.HW + col;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (hh * kR + r >= pk.n) continue;  // A block's tail (a repeated row) is not stored
      const esimd::simd<bf16, kW> row = hv.template select<kW, 1>(r * kW);
      row.copy_to(hp + static_cast<size_t>(row_entry<kM>(a.rt, u, pk.row[hh * kR + r], a.slots, a.topk)) * a.HW);
    }
  }
}

// Native DG2 8-row TP2 gate/up. One uniform shape avoids four live
// row-tier bodies and the 8x16 reduction on a single ESIMD thread.
#include <dlfcn.h>
// S4 groups of four bytes per column. Use the packed word directly, once
// for each adjacent pair of bytes. No signed arithmetic or half conversion.
inline esimd::simd<bf16,256> widen218(esimd::simd<uint8_t,128> bytes) SYCL_ESIMD_FUNCTION {
  using esimd::bfn_t;
  using V=esimd::simd<uint32_t,16>;
  constexpr auto F=((bfn_t::x^bfn_t::z)&bfn_t::y)|(bfn_t::z&~bfn_t::y);
  auto word=bytes.bit_cast_view<uint32_t>();
  esimd::simd<uint32_t,128> r;
#pragma unroll
  for(int h=0;h<2;h++){
    const V block=word.select<16,1>(h*16);
#pragma unroll
    for(int i=0;i<2;i++){
      const V u=block>>(16*i);
#pragma unroll
      for(int j=0;j<2;j++){
        V lb=esimd::bfn<F>(u,V(0x0fu<<(j*8)),V(0x4b000000u|(0x08u<<(j*8))));
        V hb=esimd::bfn<F>(u,V(0xf0u<<(j*8)),V(0x4b000000u|(0x80u<<(j*8))));
        esimd::simd<float,16> lo=lb.bit_cast_view<float>()*(j==0?1.f:1.f/256.f)-(j==0?8388616.f:32776.f);
        esimd::simd<float,16> hi=hb.bit_cast_view<float>()*(j==0?1.f/16.f:1.f/4096.f)-(j==0?524296.f:2056.f);
        V pair=hi.bit_cast_view<uint32_t>();
        pair.bit_cast_view<uint16_t>().select<16,2>(0)=lo.bit_cast_view<uint16_t>().select<16,2>(1);
        r.select<16,1>((h*4+i*2+j)*16)=pair;
      }
    }
  }
  return r.bit_cast_view<bf16>();
}
inline esimd::simd<bf16,256> move362(esimd::simd<uint8_t,128> bytes) SYCL_ESIMD_FUNCTION {
  using esimd::bfn_t;
  using V=esimd::simd<uint32_t,16>;
  constexpr auto F=(bfn_t::x & bfn_t::y) | bfn_t::z;
  esimd::simd<uint32_t,128> r;
#pragma unroll
  for(int i=0;i<8;i++){
    const V u=bytes.select<16,1>(16*i);
    V lb=esimd::bfn<F>(u,V(15u),V(0x4b000000u));
    V hb=esimd::bfn<F>(u,V(240u),V(0x4b000000u));
    esimd::simd<float,16> lo=lb.bit_cast_view<float>()-8388616.f;
    esimd::simd<float,16> hi=hb.bit_cast_view<float>()*0.0625f-524296.f;
    V pair=hi.bit_cast_view<uint32_t>();
    pair.bit_cast_view<uint16_t>().select<16,2>(0)=lo.bit_cast_view<uint16_t>().select<16,2>(1);
    r.select<16,1>(i*16)=pair;
  }
  return r.bit_cast_view<bf16>();
}
// Windows profiling options, constant within a process and its SYCL graphs.
static int tune842(const char *key,int lo,int hi,int def) {
  const char *s=std::getenv(key);
  if(!s)return def;
  char *end=nullptr; long v=std::strtol(s,&end,10);
  if(!end||*end||end==s||v<lo||v>hi)throw std::invalid_argument(key);
  return static_cast<int>(v);
}
template<int Cache842,int Tile842=0> class Gate362;
template<int Cache842,int Tile842=0>
static sycl::event arc_gate8_tuned(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const auto rt=sc.route;
  bf16 *h=sc.h;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_gu.w);
  const auto ss=w.shared_gu.scale;
  static const int waves=[](){
    if constexpr(Tile842==5||Tile842==6)return tune842("S842_GATE_GROUPS",8,64,32);
    return 64;
  }();
  const int jobs842=waves;
  return q.parallel_for<Gate362<Cache842,Tile842>>(sycl::nd_range<2>({static_cast<size_t>(jobs842+1),256},{1,16}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<8192>();
    const int group842=slot_of_group(int(it.get_group(0)),64);
    auto work842=[&](int u) SYCL_ESIMD_FUNCTION {
    constexpr int gu842=(Tile842==2||Tile842==4)?2:1;
    constexpr int half842=(Tile842==3)?2:1;
    const int j=it.get_group(1),lid=it.get_local_id(1),proj=lid/8,part=lid%8;
    const bool shared=u==64;
    const int tile=j+(shared?rt->shared_lo:0);
    const uint32_t mask=shared?255:rt->mask[u];
    if(!shared && u>=rt->count)return;
        if constexpr(Tile842==1||Tile842==4||Tile842==6){
      if(!shared && __builtin_popcount(mask)==1) {
        const int rv=__builtin_ctz(mask);
        const uint8_t* ptr=rt->blob[u];
        if(!ptr)return;
        const auto* scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
        const int ti=proj*16+j;
        esimd::simd<float,8> acc0(0.f),acc1(0.f);
        #pragma unroll gu842
        for(int g=part*2;g<(part+1)*2;g++){
          const uint8_t* src=ptr+layout.gu_codes+(g*32+ti)*1024;
          esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
          auto act=esimd::block_load<bf16,128>(x+rv*2048+g*128);
          auto bytes=wload_block<Cache842>(src);
          esimd::simd<float,8> lo(0.f),hi(0.f);
          #pragma unroll
          for(int t=0;t<8;++t){
            const esimd::simd<bf16,16> av=act.template select<16,1>(t*16);
            auto wv=widen218(bytes.template select<128,1>(t*128));
            esimd::simd<bf16,128> l,b;
            #pragma unroll
            for(int m=0;m<8;++m){
              l.template select<16,1>(m*16)=wv.template select<16,1>(m*32);
              b.template select<16,1>(m*16)=wv.template select<16,1>(m*32+16);
            }
            lo=xmx::dpas<8,1,float,float,bf16,bf16>(lo,l,av);
            hi=xmx::dpas<8,1,float,float,bf16,bf16>(hi,b,av);
          }
          acc0+=lo*sc16.template select<8,1>(0);
          acc1+=hi*sc16.template select<8,1>(8);
        }
        esimd::slm_block_store<float,8>(lid*64u,acc0);
        esimd::slm_block_store<float,8>(lid*64u+32u,acc1);
        esimd::barrier();
        if(lid>=2)return;
        esimd::simd<float,8> g(0.f),v(0.f);
        #pragma unroll
        for(int p=0;p<8;++p){
          g+=esimd::slm_block_load<float,8>(p*64u+lid*32u);
          v+=esimd::slm_block_load<float,8>((p+8)*64u+lid*32u);
        }
        const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
        const esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
        esimd::block_store<bf16,8>(h+(u*8+rv)*512+tile*16+8*lid,hv);
        return;
      }
    }
if(!shared && __builtin_popcount(mask)<=2) {
      const auto pk=pack_rows<2>(mask);
      const uint8_t *ptr=rt->blob[u];
      if(!ptr || !pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
      esimd::simd<float,16> acc0(0.f),acc1(0.f);
#pragma unroll gu842
      for(int g=part*2;g<(part+1)*2;g++){
        const uint8_t *src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto a0=esimd::block_load<bf16,128>(x+int(pk.row[0])*2048+g*128);
        auto a1=esimd::block_load<bf16,128>(x+int(pk.row[1])*2048+g*128);
        auto bytes=wload_block<Cache842>(src);
        esimd::simd<float,16> lo(0.f),hi(0.f);
#pragma unroll
        for(int t=0;t<8;t++){
          esimd::simd<bf16,32> av;
          av.template select<16,1>(0)=a0.template select<16,1>(t*16);
          av.template select<16,1>(16)=a1.template select<16,1>(t*16);
          auto wv=widen218(bytes.template select<128,1>(t*128));
          esimd::simd<bf16,128> l,h;
#pragma unroll
          for(int i=0;i<8;i++){
            l.template select<16,1>(i*16)=wv.template select<16,1>(i*32);
            h.template select<16,1>(i*16)=wv.template select<16,1>(i*32+16);
          }
          lo=xmx::dpas<8,2,float,float,bf16,bf16>(lo,l,av);
          hi=xmx::dpas<8,2,float,float,bf16,bf16>(hi,h,av);
        }
#pragma unroll
        for(int r=0;r<2;r++){
          acc0.template select<8,1>(r*8)+=lo.template select<8,1>(r*8)*sc16.template select<8,1>(0);
          acc1.template select<8,1>(r*8)+=hi.template select<8,1>(r*8)*sc16.template select<8,1>(8);
        }
      }
      esimd::slm_block_store<float,16>(lid*128u,acc0);
      esimd::slm_block_store<float,16>(lid*128u+64u,acc1);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[lid/2]);
      const int off=(lid%2)*64+(lid/2)*32;
      esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
      for(int p=0;p<8;p++){
        g+=esimd::slm_block_load<float,8>(p*128u+off);
        v+=esimd::slm_block_load<float,8>((8+p)*128u+off);
      }
      const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
      const esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
      esimd::block_store<bf16,8>(h+(u*8+rv)*512+tile*16+8*(lid%2),hv);
      return;
    }
    if(!shared && __builtin_popcount(mask)<=4) {
      const auto pk=pack_rows<4>(mask);
      const uint8_t *ptr=rt->blob[u];
      if(!ptr||!pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
      esimd::simd<float,32> acc0(0.f),acc1(0.f);
#pragma unroll gu842
      for(int g=part*2;g<(part+1)*2;g++){
        const uint8_t* src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        esimd::simd<float,32> lo(0.f),hi(0.f);
#pragma unroll half842
        for(int half=0;half<2;half++){
          auto bytes=wload<512,Cache842>(src+half*512);
          esimd::simd<bf16,256> act;
#pragma unroll
          for(int r=0;r<4;r++) act.template select<64,1>(r*64)=esimd::block_load<bf16,64>(x+int(pk.row[r])*2048+g*128+half*64);
#pragma unroll
          for(int t=0;t<4;t++){
            esimd::simd<bf16,64> av;
#pragma unroll
            for(int r=0;r<4;r++)av.template select<16,1>(r*16)=act.template select<16,1>(r*64+t*16);
            const esimd::simd<uint8_t,128> b=bytes.template select<128,1>(t*128);
            auto wv=widen218(b);
            esimd::simd<bf16,128> l,h;
#pragma unroll
            for(int i=0;i<8;i++){
              l.template select<16,1>(i*16)=wv.template select<16,1>(i*32);
              h.template select<16,1>(i*16)=wv.template select<16,1>(i*32+16);
            }
            lo=xmx::dpas<8,4,float,float,bf16,bf16>(lo,l,av);
            hi=xmx::dpas<8,4,float,float,bf16,bf16>(hi,h,av);
          }
        }
#pragma unroll
        for(int r=0;r<4;r++){
          acc0.template select<8,1>(r*8)+=lo.template select<8,1>(r*8)*sc16.template select<8,1>(0);
          acc1.template select<8,1>(r*8)+=hi.template select<8,1>(r*8)*sc16.template select<8,1>(8);
        }
      }
      esimd::slm_block_store<float,32>(lid*256u,acc0);
      esimd::slm_block_store<float,32>(lid*256u+128u,acc1);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[lid/2]);
      const int off=(lid%2)*128+(lid/2)*32;
      esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
      for(int p=0;p<8;p++){
        g+=esimd::slm_block_load<float,8>(p*256u+off);
        v+=esimd::slm_block_load<float,8>((8+p)*256u+off);
      }
      const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
      const esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
      esimd::block_store<bf16,8>(h+(u*8+rv)*512+tile*16+8*(lid%2),hv);
      return;
    }
    esimd::simd<float,128> sum(0.f);
    if(shared) {
      sum=i8_dot<8,2>(sw,64,tile+proj*32,x,2048,part*16,(part+1)*16);
    } else {
      const uint8_t *ptr=rt->blob[u];
      if(!ptr)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
#pragma unroll gu842
      for(int g=part*2;g<(part+1)*2;g++) {
        const uint8_t* src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        esimd::simd<float,128> z(0.f);
#pragma unroll half842
        for(int half=0;half<2;half++){
          auto bytes=wload<512,Cache842>(src+half*512);
          esimd::simd<bf16,512> act;
#pragma unroll
          for(int r=0;r<8;r++)
            act.template select<64,1>(r*64)=esimd::block_load<bf16,64>(x+r*2048+g*128+half*64);
#pragma unroll
          for(int t=0;t<4;t++){
            esimd::simd<bf16,128> a;
#pragma unroll
            for(int r=0;r<8;r++) a.template select<16,1>(r*16)=act.template select<16,1>(r*64+t*16);
            const esimd::simd<uint8_t,128> b=bytes.template select<128,1>(t*128);
            const auto wv=widen218(b);
            z=::arc_dg2::dpas<8,8,float,float,bf16,bf16>(z,wv,a);
          }
        }
        w4::apply_scale<8>(sum,z,sc16);
      }
    }
    esimd::slm_block_store<float,128>(lid*512u,sum);
    esimd::barrier();
    const int r=lid/2,b=(lid%2)*8;
    if((mask&(1u<<r))==0)return;
    esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
    for(int p=0;p<8;p++){
      g+=esimd::slm_block_load<float,8>(p*512u+lid*32u);
      v+=esimd::slm_block_load<float,8>(4096u+p*512u+lid*32u);
    }
    if (shared) {
      g*=esimd::block_load<float,8>(ss+tile*16+b);
      v*=esimd::block_load<float,8>(ss+512+tile*16+b);
    }
    const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
    esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
    esimd::block_store<bf16,8>(h+((u*8+r)*512+tile*16+b),hv);
      };
    if constexpr(Tile842==5||Tile842==6) {
      if(group842==64)work842(64);
      else{
        const int limit842=rt->count;
        for(int u842=group842;u842<limit842;u842+=jobs842){
          work842(u842);
          if(u842+jobs842<limit842)esimd::barrier();
        }
      }
    } else work842(group842);
  });
}
sycl::event arc_gate8(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  static const int policy=[](){
    const int p=tune842("S842_MOE_GATE_CACHE",0,4,0);
    std::fprintf(stderr,"S842 routed gate weights cache=%d down_groups=%d\n",p,tune842("S842_DOWN_GROUPS",8,64,32));
    return p;
  }();
  static const int tile=[](){
    const int val=tune842("S842_MOE_GATE_TILE",0,6,0);
    if(val)std::fprintf(stderr,"S842_MOE_GATE_TILE=%d\n",val);
    return val;
  }();
  if(tile){
    if(policy)throw std::invalid_argument("tile variants require streaming default cache");
    switch(tile){
      case 1:return arc_gate8_tuned<0,1>(q,x,w,sc);
      case 2:return arc_gate8_tuned<0,2>(q,x,w,sc);
      case 3:return arc_gate8_tuned<0,3>(q,x,w,sc);
      case 4:return arc_gate8_tuned<0,4>(q,x,w,sc);
      case 5:return arc_gate8_tuned<0,5>(q,x,w,sc);
      case 6:return arc_gate8_tuned<0,6>(q,x,w,sc);
    }
  }
  switch(policy){
    case 0:return arc_gate8_tuned<0>(q,x,w,sc);
    case 1:return arc_gate8_tuned<1>(q,x,w,sc);
    case 2:return arc_gate8_tuned<2>(q,x,w,sc);
    case 3:return arc_gate8_tuned<3>(q,x,w,sc);
    case 4:return arc_gate8_tuned<4>(q,x,w,sc);
    default:throw std::logic_error("invalid DG2 cache policy");
  }
}

class Down362;
template<int M>
inline esimd::simd<float,M*16> quarter362(esimd::simd<uint8_t,512> raw, esimd::simd<bf16,M*64> a) SYCL_ESIMD_FUNCTION {
  // Load packed pairs in their original nibble order. The widened FP32
  // integer codes have zero low words. Use the exact BF16 high words.
  esimd::simd<float,M*8> lo(0.f),hi(0.f);
#pragma unroll
  for(int t=0;t<4;t++){
    esimd::simd<bf16,M*16> av;
#pragma unroll
    for(int i=0;i<M;i++)av.template select<16,1>(i*16)=a.template select<16,1>(i*64+t*16);
    const esimd::simd<uint8_t,128> b=raw.select<128,1>(t*128);
    auto wv=move362(b);
    esimd::simd<bf16,128> l,h;
#pragma unroll
    for(int i=0;i<8;i++){
      l.select<16,1>(i*16)=wv.select<16,1>(i*32);
      h.select<16,1>(i*16)=wv.select<16,1>(i*32+16);
    }
    lo=xmx::dpas<8,M,float,float,bf16,bf16>(lo,l,av);
    hi=xmx::dpas<8,M,float,float,bf16,bf16>(hi,h,av);
  }
  esimd::simd<float,M*16> z;
#pragma unroll
  for(int i=0;i<M;i++){
    z.template select<8,1>(i*16)=lo.template select<8,1>(i*8);
    z.template select<8,1>(i*16+8)=hi.template select<8,1>(i*8);
  }
  return z;
}
template<int Cache842,int Tile842=0> class Down451;
template<int Cache842,int Tile842=0>
static sycl::event arc_down8_tuned(sycl::queue &q, const MoeWeights &w, const MoeScratch &sc,bool round_y) {
  const auto rt=sc.route;
  const bf16 *h=sc.h;
  float *part=sc.partial;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_down.w);
  const auto ss=w.shared_down.scale;
  static const int jobs=tune842("S842_DOWN_GROUPS",8,64,32);
  const int fold=jobs;
  return q.parallel_for<Down451<Cache842,Tile842>>(sycl::nd_range<2>({static_cast<size_t>(fold+1),128},{1,8}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
    const int first=slot_of_group(int(it.get_group(0)),64),t=it.get_global_id(1);
    const bool shared=first==64;
    const int limit=shared?65:rt->count;
#pragma unroll 1
    for (int u=first; u<limit; u+=fold) {
    const bf16 *hp=h+u*4096;
    float *out=part+u*16384+t*16;
    if(shared){
      const int start=rt->shared_lo;
      auto a=i8_dot<8,2>(sw,128,t,hp,512,start,start+8);
      a+=i8_dot<8,2>(sw,128,t,hp,512,start+8,start+16);
      const auto scale=esimd::block_load<float,16>(ss+t*16);
#pragma unroll
      for(int r=0;r<8;r++) {
        esimd::simd<float,16> v=a.template select<16,1>(r*16)*scale;
        esimd::block_store<float,16>(out+r*2048,v);
      }
      break;
    }
    const uint8_t *ptr=rt->blob[u];
    uint32_t mask=rt->mask[u];
    if(!ptr || !mask)continue;
    const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.dn_scales);
    auto body=[&]<int M>() SYCL_ESIMD_FUNCTION {
    constexpr int unG842=(Tile842==2||Tile842==4||Tile842==5)?2:1;
    constexpr int unP842=(Tile842==3||Tile842==5)?2:1;
      auto pk=pack_rows<M>(mask);
      esimd::simd<float,16*M> acc(0.f);
#pragma unroll unP842
      for(int p=0;p<2;p++){
        esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
        esimd::simd<float,M*16> z(0.f);
#pragma unroll unG842
        for(int g=p*2;g<(p+1)*2;g++){
          auto raw=wload<512,Cache842>(ptr+layout.dn_codes+(g*128+t)*512);
          auto a=a_piece<M,64>(hp,512,g*64,pk);
          w4::apply_scale<M>(z,quarter362<M>(raw,a),scale);
        }
        acc+=z;
      }
      if(round_y)acc=esimd::simd<bf16,M*16>(acc);
#pragma unroll
      for(int r=0;r<M;r++){
        if(r>=pk.n)continue;
        esimd::simd<float,16> val=acc.template select<16,1>(r*16);
        const int rv=int(pk.row[r]);
            esimd::block_store<float,16>(part+((rv*32+t/4)*8+int(rt->row_slot[8+u][rv]))*64+(t%4)*16,val);
      }
    };
    if constexpr(Tile842==1||Tile842==4){
      if(__builtin_popcount(mask)==1){
        body.template operator()<1>();
        continue;
      }
    }
    if(__builtin_popcount(mask)<=2)body.template operator()<2>();
    else if(__builtin_popcount(mask)<=4)body.template operator()<4>();
    else {
      // Keep only 32 input columns and 256 bytes of weights live.
      // Row-valid masked stores, and no gather of a dynamic row permutation.
      esimd::simd<float,128> acc(0.f);
#pragma unroll 1
      for(int p=0;p<2;p++){
        esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
        esimd::simd<float,128> z(0.f);
#pragma unroll 1
        for(int g=p*2;g<(p+1)*2;g++){
          esimd::simd<float,64> a0(0.f),a1(0.f);
#pragma unroll 1
          for(int hh=0;hh<2;hh++){
            auto raw=wload<256,Cache842>(ptr+layout.dn_codes+(g*128+t)*512+hh*256);
            esimd::simd<bf16,256> act;
#pragma unroll
            for(int r=0;r<8;r++){
              const int ar=(mask&(1u<<r))?r:__builtin_ctz(mask);
              act.template select<32,1>(r*32)=esimd::block_load<bf16,32>(hp+ar*512+g*64+hh*32);
            }
#pragma unroll
            for(int j=0;j<2;j++){
              esimd::simd<bf16,128> av,l,h;
              const auto wv0=move362(raw.template select<128,1>(j*128));
              auto wv=wv0;
#pragma unroll
              for(int r=0;r<8;r++){
                av.template select<16,1>(r*16)=act.template select<16,1>(r*32+j*16);
                l.template select<16,1>(r*16)=wv.template select<16,1>(r*32);
                h.template select<16,1>(r*16)=wv.template select<16,1>(r*32+16);
              }
              if(j==0){
#pragma unroll
                for(int k=0;k<2;k++){
                  esimd::simd<float,32> lo=a0.template select<32,1>(k*32),hi=a1.template select<32,1>(k*32);
                  esimd::simd<bf16,64> v=av.template select<64,1>(k*64);
                  a0.template select<32,1>(k*32)=xmx::dpas<8,4,float,float,bf16,bf16>(lo,l,v);
                  a1.template select<32,1>(k*32)=xmx::dpas<8,4,float,float,bf16,bf16>(hi,h,v);
                }
              }else{
                a0=xmx::dpas<8,8,float,float,bf16,bf16>(a0,l,av);
                a1=xmx::dpas<8,8,float,float,bf16,bf16>(a1,h,av);
              }
            }
          }
#pragma unroll
          for(int r=0;r<8;r++){
            z.template select<8,1>(r*16)+=a0.template select<8,1>(r*8)*scale.template select<8,1>(0);
            z.template select<8,1>(r*16+8)+=a1.template select<8,1>(r*8)*scale.template select<8,1>(8);
          }
        }
        acc+=z;
      }
      if(round_y)acc=esimd::simd<bf16,128>(acc);
#pragma unroll
      for(int r=0;r<8;r++)if(mask&(1u<<r)){
        esimd::simd<float,16> val=acc.template select<16,1>(r*16);
        const int rv=r;
            esimd::block_store<float,16>(part+((rv*32+t/4)*8+int(rt->row_slot[8+u][rv]))*64+(t%4)*16,val);
      }
    }
    }
  });
}
sycl::event arc_down8(sycl::queue &q, const MoeWeights &w, const MoeScratch &sc,bool round_y) {
  static const int policy=[](){
    const int p=tune842("S842_MOE_DOWN_CACHE",0,4,0);
    std::fprintf(stderr,"S842 routed down weights cache=%d down_groups=%d\n",p,tune842("S842_DOWN_GROUPS",8,64,32));
    return p;
  }();
  static const int tile=[](){
    const int val=tune842("S842_MOE_DOWN_TILE",0,5,0);
    if(val)std::fprintf(stderr,"S842_MOE_DOWN_TILE=%d\n",val);
    return val;
  }();
  if(tile){
    if(policy)throw std::invalid_argument("tile variants require streaming default cache");
    switch(tile){
      case 1:return arc_down8_tuned<0,1>(q,w,sc,round_y);
      case 2:return arc_down8_tuned<0,2>(q,w,sc,round_y);
      case 3:return arc_down8_tuned<0,3>(q,w,sc,round_y);
      case 4:return arc_down8_tuned<0,4>(q,w,sc,round_y);
      case 5:return arc_down8_tuned<0,5>(q,w,sc,round_y);
    }
  }
  switch(policy){
    case 0:return arc_down8_tuned<0>(q,w,sc,round_y);
    case 1:return arc_down8_tuned<1>(q,w,sc,round_y);
    case 2:return arc_down8_tuned<2>(q,w,sc,round_y);
    case 3:return arc_down8_tuned<3>(q,w,sc,round_y);
    case 4:return arc_down8_tuned<4>(q,w,sc,round_y);
    default:throw std::logic_error("invalid DG2 cache policy");
  }
}
// TP2, all experts resident, one slot, eight selected experts per row.
template<bool Dup>class Link124Post;
template<bool B16,bool Dup> class Link124Receive;
template<bool Dup>
sycl::event arc_combine_post(sycl::queue &q, const MoeScratch &sc, const MoeWire &w, int parity, bf16 *out,const int32_t* width270) {
  // DG2: three launches become two. Do not touch peer memory until
  // every row's partials exist. No inter-device wait in the sender.
  constexpr int H=2048,K=64;
  const auto rt=sc.route;
  const float *part=sc.partial;
  auto *buf=reinterpret_cast<bf16*>(sc.acc);
  const size_t off=static_cast<size_t>(parity&1)*kPairRows*H;
  auto *tx=w.peer_inbox+off;
  q.parallel_for<Link124Post<Dup>>(sycl::range<1>(8*H/K),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
     const int pos=int(id[0])*K;
     int place270=pos;
     if constexpr(Dup){
        int last270=7-int((unsigned(*width270)>>24)&7u);
        place270=(pos/H>last270?last270*H:pos/H*H)+pos%H;
     }
     const int r=place270/H;
     auto shared=esimd::block_load<float,K>(part+64*8*H+place270);
     const float sg=rt->shared_gate[r];
     // Tensor parallel, all 8 selected experts present on both devices.
     const auto packed=esimd::block_load<float,8>(&rt->topw[r][8]);
        esimd::simd<float,K> acc(0.f);
#pragma unroll
        for(int j=0;j<8;j+=2){
            esimd::simd<float,128> pv=esimd::block_load<float,128>(part+8*place270+j*K);
#pragma unroll
            for(int l=0;l<2;l++){
                const float weight=packed[j+l];
                if(weight!=0.f)acc=pv.select<K,1>(l*K)*weight+acc;
            }
        }
        acc=shared*sg+acc;
     esimd::simd<bf16,K> value=acc;
     esimd::simd<uint32_t,K/2> words=mail::pack_bf16<K>(value);
     words.merge(esimd::simd<uint32_t,K/2>(mail::kNanPairWord),words==kPairMailEmpty);
     esimd::block_store<uint32_t,K/2>(tx+pos,words,mail::kDg2Post);
     esimd::block_store<bf16,K>(buf+pos,value);
  });
  auto *rx=w.inbox+off,*error=w.error;
  const uint64_t limit=w.wait_cycles;
  constexpr uint32_t nan=mail::kNanPairWord;
  constexpr int D=K/2;
  return q.parallel_for<Link124Receive<true,Dup>>(sycl::range<1>(8*H/K),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t pos=id[0]*K;
    const auto p=rx+pos;
    const auto mine=esimd::block_load<bf16,K>(buf+pos);
    esimd::simd<uint32_t,D> got=esimd::block_load<uint32_t,D>(p,mail::kUc);
    if ((got==kPairMailEmpty).any()){
      const uint64_t begin=esimd::rdtsc();
      for(unsigned i=0;i<16384;++i){
        esimd::fence<esimd::memory_kind::global,esimd::fence_flush_op::none,esimd::fence_scope::tile>();
        got=esimd::block_load<uint32_t,D>(p,mail::kUc);
        if(!(got==kPairMailEmpty).any() || esimd::rdtsc()-begin>limit)break;
      }
    }
    if((got==kPairMailEmpty).any()){
      error[0]=1u;
      got=nan;
    }
    esimd::block_store<uint32_t,D>(p,esimd::simd<uint32_t,D>(kPairMailEmpty),mail::kDg2Post);
    const auto theirs=mail::unpack_bf16<K>(got);
    esimd::block_store<bf16,K>(out+pos,esimd::simd<bf16,K>(esimd::simd<float,K>(mine)+theirs));
  });
}

template<bool Dup>class Link179Post;
template<bool B16,bool Dup> class Link179Receive;
template<bool Dup>
sycl::event epoch_combine179(sycl::queue &q, const MoeScratch &sc, const MoeWire &w, int parity, bf16 *out,v179::View v, MoENorm842* n842,const int32_t* width270) {
  // DG2: three launches become two. Do not touch peer memory until
  // every row's partials exist. No inter-device wait in the sender.
  constexpr int H=2048,K=64;
  const auto rt=sc.route;
  const float *part=sc.partial;
  auto *buf=reinterpret_cast<bf16*>(sc.acc);
  auto*tx=v.tx;auto*rx=v.rx;auto*epochs=v.epoch;
  q.parallel_for<Link179Post<Dup>>(sycl::range<1>(8*H/K),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
     const int pos=int(id[0])*K;
     int place270=pos;
     if constexpr(Dup){
        int last270=7-int((unsigned(*width270)>>24)&7u);
        place270=(pos/H>last270?last270*H:pos/H*H)+pos%H;
     }
     const int r=place270/H;
     auto shared=esimd::block_load<float,K>(part+64*8*H+place270);
     const float sg=rt->shared_gate[r];
     // Tensor parallel, all 8 selected experts present on both devices.
     const auto packed=esimd::block_load<float,8>(&rt->topw[r][8]);
        esimd::simd<float,K> acc(0.f);
#pragma unroll
        for(int j=0;j<8;j+=2){
            esimd::simd<float,128> pv=esimd::block_load<float,128>(part+8*place270+j*K);
#pragma unroll
            for(int l=0;l<2;l++){
                const float weight=packed[j+l];
                if(weight!=0.f)acc=pv.select<K,1>(l*K)*weight+acc;
            }
        }
        acc=shared*sg+acc;
     esimd::simd<bf16,K> value=acc;
     esimd::simd<uint32_t,K/2> words=mail::pack_bf16<K>(value);
     words.merge(esimd::simd<uint32_t,K/2>(mail::kNanPairWord),words==kPairMailEmpty);
     const uint32_t t=epochs[id[0]];
     v179::put<K/2>(tx+(t&1u)*v179::S+pos,words,(t&2u)<<30);
     esimd::block_store<bf16,K>(buf+pos,value);
  });
  auto *error=w.error;
  const uint64_t limit=w.wait_cycles;
  constexpr uint32_t nan=mail::kNanPairWord;
  constexpr int D=K/2;
  if(n842) {
    if(n842->ready || n842->queue!=&q || n842->block!=out || !n842->shape ||
       !buf || !error || !limit || v.kind!=1 || !v.tx || !v.rx || !v.epoch)
      throw std::logic_error("S842 invalid registered MoE receive");
    auto& n=*n842;
    if(n.mode==2) n.ready=v179::receive_norm842<64,true>(
        q,*n.shape,n.res,buf,rx,epochs,error,limit,out,n.inj,n.ld,n.weight,n.xn);
    else if(n.mode==5) n.ready=v179::receive_norm842<64,false,false,true>(
        q,*n.shape,n.res,buf,rx,epochs,error,limit,out,n.inj,n.ld,n.weight,n.xn);
    else throw std::logic_error("S842 untested MoE receive");
    return *n.ready;
  }
  return q.parallel_for<Link179Receive<true,Dup>>(sycl::range<1>(8*H/K),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t pos=id[0]*K;
    const auto mine=esimd::block_load<bf16,K>(buf+pos);
    const uint32_t t=epochs[id[0]];
    auto got=v179::take<D>(rx+(t&1u)*v179::S+pos,(t&2u)<<30,error,limit);
    epochs[id[0]]=t+1;
    const auto theirs=mail::unpack_bf16<K>(got);
    esimd::block_store<bf16,K>(out+pos,esimd::simd<bf16,K>(esimd::simd<float,K>(mine)+theirs));
  });
}

} // anonymous
MoeEvents moe_decode(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire,
                     int parity, bf16 *out, int gu_ksplit, int dn_ksplit, const MoeCpuLink *cpu) {
  return moe_then_norm842(q,s,rows,x,w,sc,wire,parity,out,gu_ksplit,dn_ksplit,cpu,nullptr,nullptr);
}
MoeEvents moe_then_norm842(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire,
                     int parity, bf16 *out, int gu_ksplit, int dn_ksplit, const MoeCpuLink *cpu,MoENorm842* n842,const int32_t *width270) {
  static auto orig=reinterpret_cast<decltype(&moe_decode)>(s842_next_moe_decode());
  if(!orig)throw std::runtime_error("missing base MoE");
  if(!std::getenv("XEN_DG2_TWOPASS")||!std::getenv("XEN_DG2_MOE8")||*std::getenv("XEN_DG2_MOE8")!='1'||rows!=8 || s.cards!=2 || !s.tp || s.rot || s.a8 || s.hidden!=2048 || s.inter!=512 || s.experts!=256 || s.topk!=8 ||
    s.shared_inter!=512 || s.wfmt!=MoeWFmt::w4g128 || !sc.acc || !wire || !wire->peer_inbox || !wire->inbox || !wire->error || !wire->bf16 || wire->owner.on() || wire->quad.on() ||
    (cpu&&cpu->mail) || (gu_ksplit>0&&gu_ksplit!=8) || (dn_ksplit>0&&dn_ksplit!=2))
  {
      MoEScope842 scope842(wire);
      return orig(q,s,rows,x,w,sc,wire,parity,out,gu_ksplit,dn_ksplit,cpu);
  }
  if (rows < 1 || rows > kMoeRows || rows > s.rows_cap)
    throw std::invalid_argument("moe_decode: " + std::to_string(rows) + " rows, the scratch holds steps of 1.." + std::to_string(std::min(s.rows_cap, kMoeRows)) +
                                " (MoeShape::rows_cap)");
  if (rows > kStepRows32 && (s.rot || s.a8 || (cpu && cpu->mail)))
    throw std::invalid_argument("moe_decode: a step above 32 rows runs bf16 x only (no rot, no a8) and without the CPU path");
  if (s.rot && !s.a8 && (!sc.xr || s.hidden % kGroup || s.inter_local() % kHalf)) throw std::invalid_argument("moe_decode: rot needs sc.xr and 128 / 64-aligned shapes");
  if (s.a8 && (!s.tp || !sc.xq || !sc.xs || !sc.hq || !sc.hs || s.hidden % kGroup || s.inter_local() % kHalf))
    throw std::invalid_argument("moe_decode: a8 needs tp, sc.xq / xs / hq / hs and 128 / 64-aligned shapes");
  if ((s.cards != 1 && s.cards != 2 && s.cards != kWireCardsMax) || s.card < 0 || s.card >= s.cards || s.experts % s.cards ||
      s.experts > kMoeMaxExperts || s.topk < 1 || s.topk > kMoeMaxTopk || s.experts % 4)
    throw std::invalid_argument("moe_decode: shape");
  if (s.cards == kWireCardsMax && !s.tp) throw std::invalid_argument("moe_decode: four cards run the expert TP layout only (no EP4)");
  if (s.hidden % kGroup || s.inter % kGroup || s.shared_inter % (kKCall * s.cards) || (s.shared_inter / kW) % s.cards ||
      s.hidden % kCombineCols)
    throw std::invalid_argument("moe_decode: hidden and inter must be multiples of 128 (shared inter split by 16-k calls)");
  if (w.router.n < s.experts + 1 || w.router.k != s.hidden || w.router.kind != DenseKind::bf16)
    throw std::invalid_argument("moe_decode: router must be bf16 [experts + 1][hidden]");
  if (w.shared_gu.kind != DenseKind::i8 || w.shared_gu.n != 2 * s.shared_inter || w.shared_gu.k != s.hidden ||
      w.shared_down.kind != DenseKind::i8 || w.shared_down.n != s.hidden || w.shared_down.k != s.shared_inter)
    throw std::invalid_argument("moe_decode: shared expert must be int8 gate|up [2 si][hidden] and down [hidden][si]");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("moe_decode: a wire is needed exactly with more than one card");
  if (wire && (wire->quad.on() != (s.cards == kWireCardsMax) || (wire->quad.on() && !wire->quad.complete())))
    throw std::invalid_argument("moe_decode: four cards take the four-card wire (MoeWire::quad, every card's inbox), two cards the pair wire");
  // the owner mailbox holds kOwnerRowsMax rows per card, kPairRows / 4: the quad wire carries a step
  // above kPairRows rows until that capacity grows)
  if (wire && wire->owner.on() && rows > kPairRows)
    throw std::invalid_argument("moe_decode: an owner sum carries steps of up to " + std::to_string(kPairRows) + " rows, got " + std::to_string(rows));
  if (wire && wire->owner.on() && (s.cards != kWireCardsMax || !wire->owner.complete() || wire->owner.card != s.card || rows < kOwnerMinRows))
    throw std::invalid_argument("moe_decode: an owner sum (MoeWire::owner) needs four cards, this card's index, every card's inbox and 4+ rows");
  if (s.tp && s.inter % (kQuarter * s.cards))
    throw std::invalid_argument("moe_decode: tp needs inter a multiple of 32 x cards");
  static bool once=[](){fprintf(stderr,"Q4_OP720 ordered mix, exact BF16 TP2\n");return true;}();
  MoeEvents e;
  if (rows==8 && w.router.n==272 && w.router.k==2048 &&
        w.router.kind==DenseKind::bf16 && w.router.valid() && dense_auto_ksplit(272,2048)==16) {
        static bool logged=[](){std::fprintf(stderr,"Q4_OP654 BF16 8x272x2048 active\n");return true;}();
        e.router=arc654::project<8,16,false>(q,x,static_cast<const bf16*>(w.router.w),sc.logits);
    } else e.router=dense_gemm(q,rows,x,w.router,sc.logits);
  if(sc.stamps)stamp(q,sc.stamps);
  e.route=route<8,16,false,true>(q,s,8,sc.logits,w.router.n,w.blobs,sc.route,sc.hits,x,w.cold,cpu?*cpu:MoeCpuLink{},width270);
  if(sc.stamps)stamp(q,sc.stamps+1);
  e.gate_up=arc_gate8(q,x,w,sc);
  e.down=arc_down8(q,w,sc,s.down_bf16);
  if(sc.stamps)stamp(q,sc.stamps+2);
  const auto vv=v179::lookup(wire->inbox,wire->peer_inbox,1);
  if(width270){
    static const bool masked270=[](){std::fprintf(stderr,"S842 routed sibling alias active\n");return true;}();
    (void)masked270;
    if(vv.rx)e.combine=epoch_combine179<true>(q,sc,*wire,parity,out,vv,n842,width270);
    else e.combine=arc_combine_post<true>(q,sc,*wire,parity,out,width270);
  }else{
    if(vv.rx)e.combine=epoch_combine179<false>(q,sc,*wire,parity,out,vv,n842,nullptr);
    else e.combine=arc_combine_post<false>(q,sc,*wire,parity,out,nullptr);
  }
  return e;
}


} // namespace

namespace xenithium::kernels {
namespace native_pack {int8_t* get(sycl::queue&,const DenseWeights&);}
template<int KS,int M>
static void project842(sycl::queue &q,const T842*x,const DenseWeights&m,float*tmp,const PairWire *w,T842 *out,sycl::event *write,sycl::event *read,int source,v179::View v){
 const int8_t *b=native_pack::get(q,m);
 if(!b)throw std::runtime_error("S842 immutable native8 pack missing");
 if constexpr(M==11){
    static_assert(KS==4||KS==16);
    *write=v179::pair_out842<KS,2,1,4,0,2>(q,x,m,tmp,b,v.tx,v.epoch);
    *read=v179::rx839<2>(q,tmp,out,v.rx,v.epoch,w->error,w->wait_cycles);
 }else{
 *write=v179::emit839<2048,KS,M>(q,x,m,tmp,b,v.tx,v.epoch);
 *read=v179::rx839<M>(q,tmp,out,v.rx,v.epoch,w->error,w->wait_cycles);
 }
 static std::mutex lock;
 std::lock_guard<std::mutex> hold(lock);
 static std::map<std::pair<const void*,int>,size_t> seen;
 auto &count=seen[{v.rx,source}];
 if(++count==1)std::fprintf(stderr,"Q4_SEND842 source=%s KS=%d mode=%d ring=%d\n",source?"qsa":"gdn",KS,M,int(seen.size()));
}
extern "C" bool q4_send842(sycl::queue *q,int rows,const T842*x,const DenseWeights*m,float*tmp,int want,const PairWire*w,T842 *out,sycl::event *write,sycl::event *read,int source){
 static const bool on=[](){const char *v=std::getenv("XEN_DG2_NATIVE8");return v&&*v=='1';}();
 if(!on||rows!=8||!out||!w||!w->bf16||w->i8||w->owner.on()||w->quad.on()||!w->inbox||!w->peer_inbox||!w->error||
     m->k!=2048||m->n!=2048||m->kind!=DenseKind::i8||!m->valid()||!m->scale||!q->is_in_order()||!dg2pf::model_active())return false;
 const auto v=v179::lookup(w->inbox,w->peer_inbox,0);
 if(!v.rx||v.kind!=0)return false;
 const int split=want>0?want:dense_auto_ksplit(m->n,m->k);
 static const int gdn842=[]{
   const char *s=std::getenv("S842_POST_GDN");
   if(!s || !*s || !std::strcmp(s,"1"))return 1;
   if(!std::strcmp(s,"2"))return 2;
   if(!std::strcmp(s,"11"))return 11;
   throw std::invalid_argument("S842_POST_GDN expects 1, 2 or 11");
 }();
 static const int qsa842=[]{
   const char *s=std::getenv("S842_POST_QSA");
   if(!s || !*s || !std::strcmp(s,"1"))return 1;
   if(!std::strcmp(s,"2"))return 2;
   if(!std::strcmp(s,"11"))return 11;
   throw std::invalid_argument("S842_POST_QSA expects 1, 2 or 11");
 }();
 if(split==16 && source==0 && gdn842==11){
   project842<16,11>(*q,x,*m,tmp,w,out,write,read,source,v);return true;
 }
 if(split==16 && source==0 && gdn842==2){
   project842<16,2>(*q,x,*m,tmp,w,out,write,read,source,v);return true;
 }
 if(split==4 && source==1 && qsa842==11){
   project842<4,11>(*q,x,*m,tmp,w,out,write,read,source,v);return true;
 }
 if(split==4 && source==1 && qsa842==2){
   project842<4,2>(*q,x,*m,tmp,w,out,write,read,source,v);return true;
 }
 switch(split){
  case 16:project842<16,1>(*q,x,*m,tmp,w,out,write,read,source,v);break;
  case 8:project842<8,2>(*q,x,*m,tmp,w,out,write,read,source,v);break;
  case 4:project842<4,1>(*q,x,*m,tmp,w,out,write,read,source,v);break;
  default:return false;
 }
 return true;
}
}

namespace xenithium::kernels {
extern "C" const int8_t *q4_panel847(sycl::queue *,const DenseWeights *);
namespace v179 {
#include "post846.inc"
}
template<int K,int G,int M,int Mode>
static void draft_post847(sycl::queue&q,const T842*x,const DenseWeights&m,float*tmp,const PairWire*w,T842*out,v179::View v){
 const int8_t *b=q4_panel847(&q,&m);
 if(!b)throw std::runtime_error("S847 failed to resolve packed draft projection");
 v179::draft846<K,4,G,0,M,64,256,Mode>(q,x,m,tmp,b,v.tx,v.epoch);
 v179::rx839<1>(q,tmp,out,v.rx,v.epoch,w->error,w->wait_cycles);
 static bool logged=[](){std::fprintf(stderr,"Q4_DRAFT847 K=%d G=%d M=%d mode=%d\n",K,G,M,Mode);return true;}();(void)logged;
}
extern "C" bool q4_post847(sycl::queue *q,int rows,const T842*x,const DenseWeights*m,float*tmp,const PairWire*w,T842*out){
 static const bool on=[](){const char *v=std::getenv("XEN_DG2_NATIVE8");return v&&*v=='1';}();
 if(!on||rows!=8||!out||!w||!w->bf16||w->i8||w->owner.on()||w->quad.on()||!w->inbox||!w->peer_inbox||!w->error||
    m->n!=2048||m->kind!=DenseKind::i8||!m->valid()||!m->scale||!q->is_in_order()||!dg2pf::model_active()||dense_auto_ksplit(m->n,m->k)!=4)return false;
 const auto v=v179::lookup(w->inbox,w->peer_inbox,0);
 if(!v.rx||v.kind!=2)return false;
 switch(m->k){
  case 1024:draft_post847<1024,2,4,1>(*q,x,*m,tmp,w,out,v);break;
  case 3072:draft_post847<3072,2,4,1>(*q,x,*m,tmp,w,out,v);break;
  case 5120:draft_post847<5120,2,4,1>(*q,x,*m,tmp,w,out,v);break;
  default:return false;
 }
 return true;
}
}
