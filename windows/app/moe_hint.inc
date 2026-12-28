    if constexpr(Pipeline842!=0){
        if(!shared){
            // TP2 weights. There are 16 gate blocks of 16 lanes per
            // expert. Each block of the down codes is 64 KiB. All
            // prefetch addresses stay in the logical 256 KiB array.
            const int active842=rt->count;
            const int target842=Pipeline842>=9?u-active842:u;
            if(target842>=0 && target842<active842){
                const uint8_t* codes842=rt->blob[target842];
                const int bits842=__builtin_popcount(rt->mask[target842]);
                if(codes842 && (Pipeline842!=7 || bits842>2) && (Pipeline842!=8 || bits842<=2)){
                    constexpr int blocks842=Pipeline842==1?1:Pipeline842==2||Pipeline842==10?2:Pipeline842==3?0:4;
                    constexpr auto hint842=esimd::properties{
                       esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                       esimd::cache_hint_L2<esimd::cache_hint::cached>};
                    const int index842=j*16+lid;
                    if constexpr(Pipeline842==3 || Pipeline842==5 || Pipeline842==11){
                        if(index842<32)esimd::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(
                            codes842+layout.dn_scales+index842*256),hint842);
                    }
                    if constexpr(blocks842>0){
#pragma unroll
                        for(int u842=0;u842<blocks842;++u842){
                            const int tile842=Pipeline842==6 ?
                                (index842*4+u842) : (index842+u842*256);
                            esimd::prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(
                                codes842+layout.dn_codes+tile842*256),hint842);
                        }
                    }
                }
            }
        }
    }
