// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
extern "C" void *s842_next_panel367();
#include <mutex>
#include <set>
#include <vector>
#include <memory>
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <dlfcn.h>
#include <stdexcept>
namespace xenithium::kernels {
using bf16=sycl::ext::oneapi::bfloat16;
namespace head243{
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
class T243;
void image(sycl::queue&q,const bf16*x,bf16*y){
 q.parallel_for<T243>(sycl::nd_range<1>(512,16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int lane=it.get_global_id(0),h=lane/8,r=lane%8;
    e::simd<bf16,32> a=e::block_load<bf16,32>(x+r*2048+h*32);
    e::block_store<bf16,16>(y+h*256+r*16,a.select<16,1>(0).read());
    e::block_store<bf16,16>(y+h*256+r*16+128,a.select<16,1>(16).read());
 });
}
// Keep the source VNNI2 layout. Use native SIMD8 pairs and preserve
// each of the 128 DPAS additions in exactly its original order.
template<int J> inline e::simd<float,64> dot(e::simd<float,64> acc,e::simd<bf16,128> a,e::simd<int8_t,128> b) SYCL_ESIMD_FUNCTION {
   e::simd<float,128> u=b;
   e::simd<uint16_t,128> w=u.bit_cast_view<uint16_t>().select<128,2>(1);
   e::simd<bf16,128> v=w.bit_cast_view<bf16>();
   if constexpr(J==0){
    #pragma unroll
    for(int h=0;h<2;h++){
     e::simd<float,32> s=acc.select<32,1>(h*32);
     e::simd<bf16,64> t=a.select<64,1>(h*64);
     acc.select<32,1>(h*32)=mx::dpas<8,4,float,float,bf16,bf16>(s,v,t);
    }
    return acc;
   } else return mx::dpas<8,8,float,float,bf16,bf16>(acc,v,a);
}
#include "../../night322/src/head348.inc"
template<int Stripe,int Wg,int Chunk,int Hint,bool Prepare,int Prefetch> class HeadWide842;
template<int Stripe,int Wg,int Chunk,int Hint,bool Prepare,int Prefetch>
sycl::event native842(sycl::queue& q,const bf16* x,const DenseWeights& w,float* y,bf16* prep) {
    static_assert((Stripe==1||Stripe==2||Stripe==4||Stripe==8||Stripe==128)&&128%Stripe==0);
    static_assert(Chunk==1||Chunk==2||Chunk==4);
    static_assert(Prefetch>=0&&Prefetch<=8);
    const int n=w.n, T=n/8;
    auto b=static_cast<const int8_t*>(w.w);
    const float* scale=w.scale;
    if constexpr(Prepare)image(q,x,prep);
    return q.parallel_for<HeadWide842<Stripe,Wg,Chunk,Hint,Prepare,Prefetch>>(
      sycl::nd_range<1>(size_t((T+Wg-1)/Wg)*Wg,Wg),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
        const int t=it.get_global_id(0);
        if(t>=T)return;
        e::simd<float,64> sum(0.f);
        constexpr auto cold=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<4>};
        constexpr auto stream=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<4>};
        #pragma unroll 1
        for(int g=0;g<128;g+=Chunk){
            if constexpr(Prefetch){
                if(g+Prefetch<128){
                    const int a=g+Prefetch;
                    auto p=b+((a/Stripe*T+t)*Stripe+a%Stripe)*128;
                    e::prefetch<uint32_t,32>(reinterpret_cast<const uint32_t*>(p),e::properties{
                              e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
                }
            }
            e::simd<bf16,128*Chunk> act;
            if constexpr(!Prepare){
                #pragma unroll
                for(int r=0;r<8;r++)
                    act.template select<16*Chunk,1>(r*16*Chunk)=e::block_load<bf16,16*Chunk>(x+r*2048+g*16);
            }
            #pragma unroll
            for(int j=0;j<Chunk;j++){
                const int k=g+j;
                auto wp=b+((k/Stripe*T+t)*Stripe+k%Stripe)*128;
                e::simd<int8_t,128> block;
                if constexpr(Hint==2)block=e::block_load<int8_t,128>(wp,cold);
                else if constexpr(Hint==1)block=e::block_load<int8_t,128>(wp,stream);
                else block=e::block_load<int8_t,128>(wp);
                e::simd<bf16,128> av;
                if constexpr(Prepare)av=e::block_load<bf16,128>(prep+k*128);
                else{
                    #pragma unroll
                    for(int r=0;r<8;r++)
                        av.select<16,1>(r*16)=act.template select<16,1>(r*16*Chunk+j*16);
                }
                if(k%2==0)sum=dot<0>(sum,av,block);
                else sum=dot<1>(sum,av,block);
            }
        }
        const auto s=e::block_load<float,8>(scale+t*8);
        #pragma unroll
        for(int r=0;r<8;r++)
            e::block_store<float,8>(y+r*n+t*8,e::simd<float,8>(sum.select<8,1>(r*8)*s));
    });
}

// Pair two adjacent vocabulary columns of width 8. For W=2, use two
// four-row products on the even DPAS iterations and one eight-row product
// on odd ones, preserving the head348 reduction schedule.
template<int Stripe,int WG,int W,bool Prep,int Chunk,int Hint,int U>class Vocab842p;
template<int Stripe,int WG,int W,bool Prep,int Chunk,int Hint,int U>
sycl::event vocab_pair842(sycl::queue& q,const bf16* x,const DenseWeights& w,float* y,bf16* prep) {
    static_assert(WG>=2 && !(WG%2));
    static_assert(W>=0&&W<=2&&Hint>=0&&Hint<=3);
    static_assert(Stripe==0||Stripe==1||Stripe==2||Stripe==8||Stripe==128);
    static_assert(Chunk==1||Chunk==2||Chunk==4);
    const int n=w.n,T=n/8;
    const float* s=w.scale;
    const auto* b=static_cast<const int8_t*>(w.w);
    if(n%16||w.k!=2048||!s||!b||!x||!y||!q.is_in_order()||(Prep&&(!prep||prep==x)))
        throw std::invalid_argument("S842 paired vocabulary projection");
    if constexpr(Prep)image(q,x,prep);
    return q.parallel_for<Vocab842p<Stripe,WG,W,Prep,Chunk,Hint,U>>(
       sycl::nd_range<1>(size_t((T+WG-1)/WG)*WG,WG),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
        const int i=it.get_global_id(0),side=i&1;
        if(i>=T)return; // Number of tiles is even. Both members reach every product.
        e::simd<float,64> sum(0.f);
        constexpr auto stream=e::properties{e::cache_hint_L1<e::cache_hint::streaming>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<64>};
        constexpr auto cold=e::properties{e::cache_hint_L1<e::cache_hint::uncached>,e::cache_hint_L2<e::cache_hint::uncached>,e::alignment<64>};
        constexpr auto cached=e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>,e::alignment<64>};
#pragma unroll U
        for(int g=0;g<128;g+=Chunk){
            e::simd<bf16,64*Chunk> acts;
            if constexpr(!Prep && W!=2){
#pragma unroll
                for(int r=0;r<4;r++){
                    const int row=W==1?(r/2*4+side*2+(r&1)):side*4+r;
                    acts.template select<16*Chunk,1>(r*Chunk*16)=
                        e::block_load<bf16,16*Chunk>(x+row*2048+g*16);
                }
            }
            e::simd<int8_t,128*Chunk> bundle;
            if constexpr(Hint==3 && Stripe>=Chunk && Stripe>0){
                auto p=b+((g/Stripe*T+i)*Stripe+g%Stripe)*128;
                // Xe HPG can receive at most 8 GRFs for a single LSC message.
                if constexpr(Chunk==4){
                    bundle.template select<256,1>(0)=e::block_load<int8_t,256>(p,cold);
                    bundle.template select<256,1>(256)=e::block_load<int8_t,256>(p+256,cold);
                }else bundle=e::block_load<int8_t,128*Chunk>(p,cold);
            }
#pragma unroll
            for(int j=0;j<Chunk;j++){
                const int k=g+j;
                e::simd<int8_t,128> bytes;
                if constexpr(Stripe==0){
                    // Existing 16-column weights. Both neighbors use the
                    // same cached read and select their own half.
                    const int8_t* p=b+((k/8)*(T/2)+i/2)*2048+(k%8)*256;
                    auto raw=e::block_load<int8_t,256>(p,cached);
#pragma unroll
                    for(int r=0;r<8;r++)bytes.select<16,1>(16*r)=raw.select<16,1>(r*32+side*16);
                }else if constexpr(Hint==3 && Stripe>=Chunk)
                    bytes=bundle.template select<128,1>(128*j);
                else{
                    const int8_t* p=b+((k/Stripe*T+i)*Stripe+k%Stripe)*128;
                    if constexpr(Hint==1)bytes=e::block_load<int8_t,128>(p,stream);
                    else if constexpr(Hint==2)bytes=e::block_load<int8_t,128>(p,cold);
                    else bytes=e::block_load<int8_t,128>(p);
                }
                e::simd<float,128> fp=bytes;
                e::simd<uint16_t,128> u=fp.bit_cast_view<uint16_t>().select<128,2>(1);
                e::simd<bf16,128> wt=u.bit_cast_view<bf16>();
                bool split=W==1||(W==2&&!(k&1));
                e::simd<bf16,64> act;
                if constexpr(Prep){
                    if(split){
#pragma unroll
                        for(int h=0;h<2;++h)
                           act.select<32,1>(h*32)=e::block_load<bf16,32>(prep+k*128+64*h+32*side);
                    }else act=e::block_load<bf16,64>(prep+k*128+side*64);
                }else{
#pragma unroll
                    for(int r=0;r<4;r++) {
                        if constexpr(W==2){
                            const int row=split?(r/2*4+side*2+(r&1)):side*4+r;
                            act.select<16,1>(r*16)=e::block_load<bf16,16>(x+row*2048+k*16);
                        }else act.select<16,1>(r*16)=acts.template select<16,1>((r*Chunk+j)*16);
                    }
                }
                if(split){
#pragma unroll
                    for(int h=0;h<2;h++){
                        e::simd<float,32> c=sum.select<32,1>(h*32);
                        e::simd<bf16,32> a=act.select<32,1>(h*32);
                        sum.select<32,1>(h*32)=mx::dpasw<8,4,float,bf16,bf16>(c,wt,a);
                    }
                }else sum=mx::dpasw<8,8,float,bf16,bf16>(sum,wt,act);
            }
        }
        auto scale=e::block_load<float,8>(s+i*8);
#pragma unroll
        for(int r=0;r<8;r++)
            e::block_store<float,8>(y+r*n+i*8,e::simd<float,8>(sum.select<8,1>(r*8)*scale));
    });
}


// Row storage is unchanged. The scratch is consumed on the same in-order
// queue before greedy_pick can write it, including graph-replay execution.
sycl::event target842(sycl::queue& q,const bf16* x,const DenseWeights& w,float* y,void* scratch,int mode) {
    if(!q.is_in_order()||!scratch||w.k!=2048||w.n!=124160||w.kind!=DenseKind::i8||!w.valid()
       ||(reinterpret_cast<uintptr_t>(w.w)&63u)||(reinterpret_cast<uintptr_t>(scratch)&3u))
        throw std::invalid_argument("S842 target head arguments");
    bf16 *tmp=static_cast<bf16*>(scratch);
    switch(mode){
      case 34: return vocab_pair842<0,16,0,1,2,0,1>(q,x,w,y,tmp);
      case 36: return vocab_pair842<0,4,2,1,2,0,1>(q,x,w,y,tmp);
      default: throw std::invalid_argument("S842 target head choice");
    }
}
void invoke842(sycl::queue& q,int rows,const bf16* x,const DenseWeights& w,float* y,bf16* tmp,int mode) {
    if(rows!=8 || w.k!=2048 || w.n%16 || w.kind!=DenseKind::i8 || !w.valid() || !w.scale ||
       (reinterpret_cast<uintptr_t>(w.w)&3u)!=0 || !q.is_in_order() || !x || !tmp || !y || x==tmp)
        throw std::invalid_argument("S842 W8 draft head arguments");
    switch(mode){
        case 1:head348<0,true,8,false,1,2>(q,x,w,y,tmp);break;
        case 2:native842<2,16,2,2,true,0>(q,x,w,y,tmp);break;
        case 3:native842<8,4,2,2,false,0>(q,x,w,y,tmp);break;
      case 4:vocab_pair842<2,16,0,1,1,2,1>(q,x,w,y,tmp);break;
      case 5:vocab_pair842<2,4,1,0,2,2,1>(q,x,w,y,tmp);break;
        default:throw std::invalid_argument("unknown S842 W8 draft head");
    }
}

template<int L,bool P> class Proj;
template<int L,bool P>
sycl::event head(sycl::queue&q,const bf16*x,const DenseWeights&w,float*y,bf16*prep){
 const int n=w.n,T=w.n/16;
 auto b=static_cast<const int8_t*>(w.w);
 const float*s=w.scale;
 if constexpr(P)image(q,x,prep);
 return q.parallel_for<Proj<L,P>>(sycl::nd_range<1>(T,4),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
   int t=it.get_global_id(0);
   e::simd<float,64> lo(0.f),hi(0.f);
   for(int g=0;g<64;g++){
      const int8_t* wp=b+((g/4)*T+t)*2048+(g%4)*512;
      if constexpr(L>0){
        if(g+L<64){
          auto np=b+(((g+L)/4)*T+t)*2048+((g+L)%4)*512;
          #pragma unroll
          for(int j=0;j<2;j++)
            e::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(np+256*j),
             e::properties{e::cache_hint_L1<e::cache_hint::cached>,e::cache_hint_L2<e::cache_hint::cached>});
        }
      }
      e::simd<bf16,256> xa;
      if constexpr(!P){
        #pragma unroll
        for(int r=0;r<8;r++) xa.select<32,1>(r*32)=e::block_load<bf16,32>(x+r*2048+g*32);
      }
      #pragma unroll
      for(int j=0;j<2;j++){
        auto v=e::block_load<int8_t,256>(wp+j*256);
        e::simd<int8_t,128> l,h;
        e::simd<bf16,128> a;
        if constexpr(P)a=e::block_load<bf16,128>(prep+g*256+j*128);
        #pragma unroll
        for(int i=0;i<8;i++){
          if constexpr(!P)a.select<16,1>(i*16)=xa.select<16,1>(i*32+j*16);
          l.select<16,1>(16*i)=v.select<16,1>(32*i);
          h.select<16,1>(16*i)=v.select<16,1>(32*i+16);
        }
        if(j==0){lo=dot<0>(lo,a,l);hi=dot<0>(hi,a,h);}
        else {lo=dot<1>(lo,a,l);hi=dot<1>(hi,a,h);}
      }
   }
   auto scale=e::block_load<float,16>(s+t*16);
   #pragma unroll
   for(int r=0;r<8;r++){
      e::simd<float,16> v;
      v.select<8,1>(0)=lo.select<8,1>(8*r);
      v.select<8,1>(8)=hi.select<8,1>(8*r);
      e::block_store<float,16>(y+r*n+t*16,e::simd<float,16>(v*scale));
   }
 });
}
}
namespace native_pack {int8_t* get(sycl::queue&,const DenseWeights&);}
namespace mini250 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
template<int K,int KS,int G,int L,int M=8> class Step250;
template<int K,int KS,int G,int L,int M=8>
sycl::event down(sycl::queue &q,const bf16 *x,const DenseWeights&w,float *out,const int8_t *b){
  constexpr int P=K/128/KS;
  const int N=w.n;
  const float *sc=w.scale;
  return q.parallel_for<Step250<K,KS,G,L,M>>(sycl::nd_range<1>(size_t(N/M)*KS,KS*G*(8/M)),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    e::slm_init<KS*256*G>();
    const int tile=it.get_global_id(0)/(KS*(8/M)),part=it.get_local_id(0)%KS;
    const int rb=(it.get_local_id(0)/KS)%(8/M)*M;
    const unsigned off=(tile%G)*KS*256u+rb*32u;
    e::simd<float,M*8> acc(0.f);
#pragma unroll 2
    for(int g=part*(2*P);g<(part+1)*(2*P);g++){
      auto *wb=b+size_t(tile)*(8*K)+g*512;
      auto raw=e::block_load<int8_t,512>(wb);
      e::simd<bf16,M*64> a;
#pragma unroll
      for(int r=0;r<M;r++) a.template select<64,1>(r*64)=e::block_load<bf16,64>(x+(rb+r)*K+g*64);
      if(L&&g+1<(part+1)*(2*P)){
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
        // Break the repeated 8x8 src/dst read-suppression pattern at
        // entry to the dot group. The two 4x8 ops preserve the FMA order.
        if constexpr(M==8){if (j==0) {
          e::simd<float,32> lo=acc.template select<32,1>(0), hi=acc.template select<32,1>(32);
          e::simd<bf16,64> al=av.template select<64,1>(0), ah=av.template select<64,1>(64);
          acc.template select<32,1>(0)=mx::dpas<8,4,float,float,bf16,bf16>(lo,bv,al);
          acc.template select<32,1>(32)=mx::dpas<8,4,float,float,bf16,bf16>(hi,bv,ah);
        } else {
          acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,bv,av);
        }}else{acc=mx::dpas<8,M,float,float,bf16,bf16>(acc,bv,av);}
      }
    }
    e::slm_block_store<float,M*8>(off+part*256u,acc);
    e::barrier();
    for(int rr=part;rr<M;rr+=KS){
      e::simd<float,8> sum(0.f);
#pragma unroll
      for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(off+p*256u+rr*32u);
      sum*=e::block_load<float,8>(sc+tile*8);
      e::block_store<float,8>(out+(rb+rr)*N+tile*8,sum);
    }
  });
}
}

namespace dg2pf {
using Run=bool(*)(sycl::queue&,int,const bf16*,const DenseWeights&,float*,int,sycl::event&);
#ifdef SHADOW252
struct Test {
  sycl::queue q;
  float* ref{};
  uint32_t* counts{};
  Test(const sycl::queue&other):q(other.get_context(),other.get_device(),sycl::property::queue::in_order{}){
    ref=sycl::malloc_device<float>(8*131072,q);
    counts=sycl::malloc_device<uint32_t>(12,q);
    if(!ref||!counts)throw std::bad_alloc();
    q.memset(counts,0,48).wait_and_throw();
  }
  ~Test(){try{
     uint32_t v[12];q.memcpy(v,counts,48).wait_and_throw();
     std::fprintf(stderr,"Q4_PROJ252 a1024=%u bad=%u nf=%u b3072=%u bad=%u nf=%u c5120=%u bad=%u nf=%u\n",v[0],v[1],v[2],v[4],v[5],v[6],v[8],v[9],v[10]);
     sycl::free(ref,q);sycl::free(counts,q);
  }catch(...){std::fprintf(stderr,"Q4_HEAD246 failed\n");}}
};
static auto& tests(){
 static auto *v=new std::vector<std::unique_ptr<Test>>();return *v;
}
static Test& test(sycl::queue&q){
 static std::mutex mu;std::lock_guard<std::mutex> hold(mu);
 for(auto&v:tests())if(v->q.get_device()==q.get_device()&&v->q.get_context()==q.get_context())return *v;
 tests().emplace_back(new Test(q));return *tests().back();
}
void reset(){
 static auto orig=reinterpret_cast<decltype(&reset)>(nullptr);
 if(!orig)throw std::runtime_error("missing reset");
 tests().clear();orig();
}
class Check252;
static thread_local bool baseline=false;
#endif
bool native8_run(sycl::queue &q,int rows,const bf16*x,const DenseWeights&w,float*y,int ks,sycl::event&ev){
 static const auto orig=reinterpret_cast<Run>(s842_next_panel367());
 if(!orig)throw std::runtime_error("native8_run missing");
#ifdef SHADOW252
 if(baseline)return orig(q,rows,x,w,y,ks,ev);
#endif
 if(rows==8&&w.k==2048&&(w.n==124160||w.n==81984||w.n==65600||w.n==53184||w.n==32768||w.n==20480||w.n==40960||w.n==49152)&&w.kind==DenseKind::i8&&w.valid()&&w.scale
     &&q.is_in_order()&&model_active()&&(ks>0?ks:dense_auto_ksplit(w.n,w.k))==1){
   if(w.n!=124160){
     static const bool ok=[&](){std::fprintf(stderr,"Q4_V819 native draft projection per-card=%d ks=1\n",w.n);return true;}();(void)ok;
   }
   static bool first=[](){std::fprintf(stderr,"Q4_XMX246 activation-preserving vocab kernel\n");return true;}();
   if((reinterpret_cast<uintptr_t>(w.w)&3u)==0){
     static const bool first355=[](){std::fprintf(stderr,"Q4_V355 streamed vocab active\n");return true;}();
     (void)first355;
     ev=head243::head348<0,false,4,false,1,2>(q,x,w,y,nullptr);
   }else{
     ev=head243::head<2,false>(q,x,w,y,nullptr);
   }
   return true;
 }
 static const bool allowed=[](){const char*v=std::getenv("XEN_DG2_NATIVE8");return v&&*v=='1';}();
 if(!allowed||rows!=8||w.n!=2048||(w.k!=1024&&w.k!=3072&&w.k!=5120)||w.kind!=DenseKind::i8||!w.valid()||!w.scale||
    !q.is_in_order()||!model_active()||(ks>0?ks:dense_auto_ksplit(w.n,w.k))!=4)
     return orig(q,rows,x,w,y,ks,ev);
 const int8_t *b=native_pack::get(q,w);
 if(!b)return orig(q,rows,x,w,y,ks,ev);
 static bool marker=[](){std::fprintf(stderr,"Q4_XMX252 immutable projections n=2048, K=1024/3072/5120\n");return true;}();
#ifdef SHADOW252
 auto &d=test(q);
 auto *ref=d.ref;auto *stats=d.counts+(w.k==1024?0:w.k==3072?4:8);
 baseline=true;
 try{dense_gemm(q,rows,x,w,ref,ks);}catch(...){baseline=false;throw;}
 baseline=false;
#endif
 if(w.k==1024)ev=mini250::down<1024,4,2,0,4>(q,x,w,y,b);
 else if(w.k==3072)ev=mini250::down<3072,4,2,0,4>(q,x,w,y,b);
 else ev=mini250::down<5120,4,2,0,4>(q,x,w,y,b);

#ifdef SHADOW252
 const unsigned nel=w.n*8;
 ev=q.parallel_for<Check252>(sycl::range<1>(nel),[=](sycl::id<1> ii){
   int i=ii[0];
   using Atom=sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,sycl::access::address_space::global_space>;
   if(!i)Atom(stats[0]).fetch_add(1);
   if(sycl::bit_cast<uint32_t>(y[i])!=sycl::bit_cast<uint32_t>(ref[i]))Atom(stats[1]).fetch_add(1);
   if(!sycl::isfinite(y[i])||!sycl::isfinite(ref[i]))Atom(stats[2]).fetch_add(1);
 });
#endif
 return true;
}
}
}
