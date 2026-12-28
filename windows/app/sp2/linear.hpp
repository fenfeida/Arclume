#pragma once
// S842 native DSpine2 W8A16 reference path. 8 output channels per DPAS,
// each B tile has 8 adjacent pairs in the reduction dimension.
// Packed by tools/spine_pack.py and checked against independent CPU products.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <stdexcept>
#include <cstdint>
namespace sp2 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
using bf=sycl::ext::oneapi::bfloat16;
struct Matrix {
    const int8_t* w=nullptr;
    const float* scale=nullptr;
    int n=0,k=0;
};
template<int R,int S> class Dense;
template<int R,int S>
inline sycl::event project(sycl::queue& q,Matrix m,const bf* in,bf* out,int ldi=0,int ldo=0) {
    static_assert(R==1 || R==8);
    static_assert(S>0 && S<=32 && (S&(S-1))==0);
    if(!ldi)ldi=m.k;if(!ldo)ldo=m.n;
    if(m.n<8 || m.n%8 || m.k<=0 || m.k%(S*64) || ldi<m.k || ldo<m.n || ldi%8 || ldo%8 ||
       !m.w||!m.scale||!in||!out)throw std::invalid_argument("SP2 project shape");
    const int L=m.k/(S*64),k=m.k;
    const auto* W=m.w;const auto* scales=m.scale;
    return q.parallel_for<Dense<R,S>>(sycl::nd_range<1>(size_t(m.n/8)*S,S),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        if constexpr(S>1)e::slm_init<S*R*32>();
        const int col=it.get_group(0)*8,id=it.get_local_id(0);
        const int8_t *wb=W+col*k+id*L*512;
        const bf* x=in+id*L*64;
        auto sc=e::block_load<float,8>(scales+col);
        e::simd<float,R*8> acc(0.f);
#pragma unroll 2
        for(int l=0;l<L;++l){
            auto raw=e::block_load<int8_t,512>(wb+l*512);
            e::simd<bf,R*64> a;
#pragma unroll
            for(int r=0;r<R;++r)
                a.template select<64,1>(64*r)=e::block_load<bf,64>(x+r*ldi+64*l);
#pragma unroll
            for(int h=0;h<4;++h){
                e::simd<int8_t,128> codes=raw.template select<128,1>(h*128);
                e::simd<float,128> expanded=codes;
                e::simd<uint16_t,128> words=expanded.template bit_cast_view<uint16_t>().template select<128,2>(1);
                e::simd<bf,128> b=words.template bit_cast_view<bf>();
                e::simd<bf,R*16> v;
#pragma unroll
                for(int r=0;r<R;++r)v.template select<16,1>(16*r)=a.template select<16,1>(64*r+16*h);
                if constexpr(R==8){
                    if(h==0){
                        const e::simd<float,32> al=acc.template select<32,1>(0),ah=acc.template select<32,1>(32);
                        const e::simd<bf,64> xl=v.template select<64,1>(0),xh=v.template select<64,1>(64);
                        acc.template select<32,1>(0)=mx::dpas<8,4,float,float,bf,bf>(al,b,xl);
                        acc.template select<32,1>(32)=mx::dpas<8,4,float,float,bf,bf>(ah,b,xh);
                    }else acc=mx::dpas<8,8,float,float,bf,bf>(acc,b,v);
                }else acc=mx::dpas<8,1,float,float,bf,bf>(acc,b,v);
            }
        }
        if constexpr(S>1){
#pragma unroll
            for(int r=0;r<R;++r)e::slm_block_store<float,8>((r*S+id)*32u,acc.template select<8,1>(r*8));
            e::barrier();
        }
        for(int r=id;r<R;r+=S) {
            e::simd<float,8> val(0.f);
            if constexpr(S==1)val=acc.template select<8,1>(8*r);
            else {
                constexpr int T=S<8?S:8;
#pragma unroll
                for(int j=0;j<S;j+=T){
                    auto p=e::slm_block_load<float,T*8>((r*S+j)*32u);
#pragma unroll
                    for(int u=0;u<T;++u)val+=p.template select<8,1>(8*u);
                }
            }
            e::block_store<bf,8>(out+r*ldo+col,e::simd<bf,8>(val*sc));
        }
    });
}
template<int R>
inline sycl::event linear(sycl::queue& q,Matrix m,const bf* in,bf* out,int ldi=0,int ldo=0,int forced=0) {
    int ks=forced;
    if(!ks){
        ks=1;
        const int cap=R==1?16:8;
        while(ks<cap && (m.n/8)*ks<1600 && !(m.k%(128*ks)))ks*=2;
        if(m.n<=512 && !(m.k%2048))ks=32;
    }
    switch(ks) {
#define SP2_KS(S) case S: return project<R,S>(q,m,in,out,ldi,ldo)
    SP2_KS(1); SP2_KS(2); SP2_KS(4); SP2_KS(8); SP2_KS(16); SP2_KS(32);
#undef SP2_KS
    default: throw std::invalid_argument("SP2 split");
    }
}
} // namespace sp2