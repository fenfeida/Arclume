// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// DG2 port, local 2026. Use Intel native SIMD8 XMX for logical 16-wide tiles.
// Keeps the engine's serialized VNNI layout and the original reduction order.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>
namespace arc_dg2 {
namespace e = sycl::ext::intel::esimd;
namespace h = sycl::ext::intel::esimd::xmx;
using h::dpas_argument_type;
using e::simd;

template <int Depth,int Rows,typename T,typename CT,typename BT,typename AT,
    dpas_argument_type BP=h::detail::dpas_precision_from_type<BT>(),
    dpas_argument_type AP=h::detail::dpas_precision_from_type<AT>(),
    int N,int BN,int AN>
ESIMD_INLINE simd<T,N> dpas(simd<CT,N> c,simd<BT,BN> b,simd<AT,AN> a) SYCL_ESIMD_FUNCTION {
    static_assert(Depth==8 && N==16*Rows);
    static_assert(BN*sizeof(BT)%64==0);
    constexpr int L=4/sizeof(BT);
    constexpr int groups=BN/(16*L);
    simd<T,N> result;
    #pragma unroll
    for(int half=0;half<2;half++){
        simd<CT,8*Rows> ch;
        simd<BT,BN/2> bh;
        #pragma unroll
        for(int r=0;r<Rows;r++)ch.template select<8,1>(8*r)=c.template select<8,1>(16*r+8*half);
        #pragma unroll
        for(int k=0;k<groups;k++)bh.template select<8*L,1>(8*L*k)=b.template select<8*L,1>((16*k+8*half)*L);
        simd<T,8*Rows> d;
        // DG2: the partial-height BF16 path fails identity tests after unrolling.
        if constexpr(Rows<8 && sizeof(AT)==2 && sizeof(BT)==2) {
          static_assert(AN == Rows*16);
          simd<CT,64> c8(0); c8.template select<8*Rows,1>(0)=ch;
          simd<AT,128> a8(0.f); a8.template select<AN,1>(0)=a;
          simd<T,64> t8=h::dpas<Depth,8,T,CT,BT,AT,BP,AP>(c8,bh,a8);
          d=t8.template select<8*Rows,1>(0);
        } else d=h::dpas<Depth,Rows,T,CT,BT,AT,BP,AP>(ch,bh,a);
        #pragma unroll
        for(int r=0;r<Rows;r++)result.template select<8,1>(16*r+8*half)=d.template select<8,1>(8*r);
    }
    return result;
}
template <int Depth,int Rows,typename T,typename BT,typename AT,
    dpas_argument_type BP=h::detail::dpas_precision_from_type<BT>(),
    dpas_argument_type AP=h::detail::dpas_precision_from_type<AT>(),
    int BN,int AN>
ESIMD_INLINE simd<T,16*Rows> dpas(simd<BT,BN> b,simd<AT,AN> a) SYCL_ESIMD_FUNCTION {
    return arc_dg2::dpas<Depth,Rows,T,T,BT,AT,BP,AP>(simd<T,16*Rows>(0),b,a);
}

// Xe-HPG lacks the 2D message used by Xe2. Map full rows to LSC loads;
// clamp tails to the surface, matching the original out-of-bounds zero fill.
template <typename T,int W,int H,int Blocks=1,bool Transpose=false,bool Transform=false,typename... P>
ESIMD_INLINE simd<T,W*H*Blocks> load_2d(const T* ptr,unsigned width_minus_1,unsigned height_minus_1,
        unsigned pitch_minus_1,int x,int y,P... ) SYCL_ESIMD_FUNCTION {
    static_assert(!(Transpose&&Transform));
    constexpr int Q=4/sizeof(T);
    static_assert(!Transform||H%Q==0);
    const unsigned stride=(pitch_minus_1+1)/sizeof(T);
    const unsigned width=(width_minus_1+1)/sizeof(T);
    simd<T,W*H*Blocks> v;
    #pragma unroll
    for(int b=0;b<Blocks;b++){
        #pragma unroll
        for(int r=0;r<H;r++){
            const int ix=x+b*W;
            const int iy=y+r;
            simd<T,W> row(0);
            if(unsigned(iy)<=height_minus_1){
                const T* base=ptr+static_cast<size_t>(iy)*stride;
                if(ix>=0 && unsigned(ix+W)<=width){
                    row=e::block_load<T,W>(base+ix);
                } else if(ix<int(width)&&ix+W>0) {
                    #pragma unroll
                    for(int col=0;col<W;col++)if(unsigned(ix+col)<width)row[col]=base[ix+col];
                }
            }
            if constexpr(Transpose)
                v.template select<W,H>(b*H*W+r)=row;
            else if constexpr(Transform)
                v.template select<W,Q>(b*H*W+(r/Q)*W*Q+(r%Q))=row;
            else
                v.template select<W,1>((b*H+r)*W)=row;
        }
    }
    return v;
}
template <typename T,int W,int H,int Blocks=1,typename... P>
ESIMD_INLINE void prefetch_2d(const T* ptr,unsigned width_minus_1,unsigned height_minus_1,
              unsigned pitch_minus_1,int x,int y,P...) SYCL_ESIMD_FUNCTION {
    // A prefetch carries no output. Only prefetch contiguous valid spans.
    if (pitch_minus_1+1==W*Blocks*sizeof(T)&&x==0&&unsigned(y+H-1)<=height_minus_1&&y>=0) {
        constexpr auto hints = e::properties{e::cache_hint_L1<e::cache_hint::cached>, e::cache_hint_L2<e::cache_hint::cached>};
        e::prefetch<uint32_t, W*sizeof(T)/4>(reinterpret_cast<const uint32_t *>(ptr+static_cast<size_t>(y)*W*Blocks), hints);
    }
}
template <typename T,int W,int H,typename... P>
ESIMD_INLINE void store_2d(T* dst,unsigned width_minus_1,unsigned height_minus_1,unsigned pitch_minus_1,
                  int x,int y,simd<T,W*H> values,P...) SYCL_ESIMD_FUNCTION {
    const unsigned stride=(pitch_minus_1+1)/sizeof(T),width=(width_minus_1+1)/sizeof(T);
    #pragma unroll
    for(int r=0;r<H;r++){
        if(unsigned(y+r)>height_minus_1)continue;
        T* base=dst+static_cast<size_t>(y+r)*stride;
        simd<T,W> row=values.template select<W,1>(r*W);
        if(x>=0&&unsigned(x+W)<=width)e::block_store<T,W>(base+x,row);
        else {
            #pragma unroll
            for(int j=0;j<W;j++)if(unsigned(x+j)<width)base[x+j]=row[j];
        }
    }
}
}

