#pragma once
// Host-side filter for 8 rows, 2 shards, 20 tiles of 16 scores each.
// Each shard has twenty disjoint tiles. The minimum of its tile maxima
// is a lower bound on the twentieth largest logit. The larger of the two
// bounds works on their union. Include ALL ties and preserve original
// enumeration. The model's sampler continues to rank, normalize and draw.
#include <emmintrin.h>
#include <bit>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace cut_candidates270 {
inline bool safe(const float* x,int n){
    // Test bit patterns even under fast-math. Reject NaNs, infinities,
    // or extreme values before doing any ordered floating comparisons.
    const auto sign=_mm_set1_epi32(0x7fffffff),bound=_mm_set1_epi32(0x47800000);
    auto all=_mm_set1_epi32(-1);
    for(int i=0;i<n;i+=4){
        const auto u=_mm_and_si128(sign,_mm_castps_si128(_mm_loadu_ps(x+i)));
        all=_mm_and_si128(all,_mm_cmpgt_epi32(bound,u));
    }
    return _mm_movemask_epi8(all)==65535;
}
inline __m128 peak(const float* p){
    const auto x=_mm_max_ps(_mm_loadu_ps(p),_mm_loadu_ps(p+4));
    const auto y=_mm_max_ps(_mm_loadu_ps(p+8),_mm_loadu_ps(p+12));
    const auto z=_mm_max_ps(x,y);
    const auto h=_mm_max_ps(z,_mm_shuffle_ps(z,z,_MM_SHUFFLE(1,0,3,2)));
    return _mm_max_ps(h,_mm_shuffle_ps(h,h,_MM_SHUFFLE(2,3,0,1)));
}
inline int collect(const int32_t* ids,const float* v,int32_t* out,float* w){
    auto f0=peak(v),f1=peak(v+320);
    for(int i=16;i<320;i+=16){
        f0=_mm_min_ps(f0,peak(v+i));
        f1=_mm_min_ps(f1,peak(v+320+i));
    }
    const auto floor=_mm_max_ps(f0,f1);
    int count=0;
    for(int i=0;i<640;i+=16){
        unsigned mask=unsigned(_mm_movemask_ps(_mm_cmpge_ps(_mm_loadu_ps(v+i),floor)))|
                     (unsigned(_mm_movemask_ps(_mm_cmpge_ps(_mm_loadu_ps(v+i+4),floor)))<<4)|
                     (unsigned(_mm_movemask_ps(_mm_cmpge_ps(_mm_loadu_ps(v+i+8),floor)))<<8)|
                     (unsigned(_mm_movemask_ps(_mm_cmpge_ps(_mm_loadu_ps(v+i+12),floor)))<<12);
        while(mask){
            const int k=i+std::countr_zero(mask);
            out[count]=ids[k];w[count]=v[k];++count;
            mask&=mask-1;
        }
    }
    return count;
}
}
