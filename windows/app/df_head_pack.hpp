// Alternative transient storage of the compact W8 DFlash vocabulary.
// The main target, fallback vocabulary and checkpoint keep their own layouts.
// Entry (row, 16*k+i) belongs to the same DPAS fragment and scale as before.
// Each worker writes disjoint 8-row tiles after quantization has completed.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
namespace q4_head842 {
template<int Stripe>
inline void pack(const int8_t* codes,int n,int k,int begin,int end,int8_t* output) {
    static_assert(Stripe==2||Stripe==8);
    if(!codes||!output||n<=0||n>124160||n%16||k!=2048||begin<0||
       begin>=end||end>n||begin%8||end%8)
        throw std::invalid_argument("S842 compact W8 layout shape");
    for(int tile=begin/8;tile<end/8;tile++){
        const auto* rows=codes+tile*8*2048;
        for(int call=0;call<128;call++){
            auto* fragment=output+((call/Stripe*(n/8)+tile)*Stripe+call%Stripe)*128;
            for(int lane=0;lane<8;lane++){
                auto* x=rows+lane*2048+call*16;
                for(int j=0;j<8;j++)
                    std::memcpy(fragment+16*j+2*lane,x+2*j,2);
            }
        }
    }
}
}