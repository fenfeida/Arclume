// Exact BF16 candidate tile selection on DG2. The low half is an
// inverted, absolute tile index. For the 124160-column shard, even
// the last valid NaN tile has a key greater than a padding lane.
template<int Strategy,int Fixed>
static inline int top_lane842(sycl::sub_group sg,uint32_t (&v)[16],int t) {
    const int T=Fixed?Fixed:t;
    const int ln=int(sg.get_local_linear_id());
    uint32_t prev=0xffffffffu;
    int chosen=65535;
    if constexpr(Strategy==2) {
        // Local descending bitonic sort. Pop one frontier maximum at a time.
#pragma unroll
        for(int k=2;k<=16;k*=2) {
#pragma unroll
            for(int d=k/2;d;d/=2) {
#pragma unroll
                for(int j=0;j<16;j++)if((j&d)==0){
                    const auto a=v[j],b=v[j|d];
                    const bool high=(j&k)==0;
                    v[j]=high?sycl::max(a,b):sycl::min(a,b);
                    v[j|d]=high?sycl::min(a,b):sycl::max(a,b);
                }
            }
        }
    }
#pragma unroll 1
    for(int k=0;k<T;k++){
        uint32_t winner=0;
        if constexpr(Strategy==2)winner=v[0];
        else {
#pragma unroll
            for(int i=0;i<16;i++){
                auto r=v[i];
                if constexpr(Strategy==1)r=r<prev?r:0u;
                winner=sycl::max(winner,r);
            }
        }
        prev=sycl::reduce_over_group(sg,winner,sycl::maximum<uint32_t>());
        if(ln==k)chosen=int(65535u-(prev&65535u));
        if constexpr(Strategy==2){
            const bool take=winner==prev;
#pragma unroll
            for(int i=0;i<15;i++)v[i]=take?v[i+1]:v[i];
            if(take)v[15]=0;
        }else if constexpr(Strategy==0) {
#pragma unroll
            for(int i=0;i<16;i++)if(v[i]==prev)v[i]=0;
        }
    }
    return chosen;
}
template<int Strategy,int Fixed,bool Exchange>class TargetTiles842;
template<int Strategy,int Fixed,bool Exchange>
static sycl::event select_local842(sycl::queue &q,int rows,int nt,int ns,int t,
                  const uint32_t *keys,const uint32_t *skeys,int32_t *out,int stride){
    if(nt!=7760||ns!=485||t<1||t>32||(Fixed&&t!=Fixed)||stride<t||rows!=8)
        throw std::logic_error("target candidates: shape");
    return q.parallel_for<TargetTiles842<Strategy,Fixed,Exchange>>(
        sycl::nd_range<1>(size_t(rows)*32,32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]]{
        const auto sg=it.get_sub_group();
        const int r=int(it.get_group(0)),lane=int(it.get_local_id(0));
        const int count=Fixed?Fixed:t;
        uint32_t v[16];
#pragma unroll
        for(int i=0;i<16;i++) {
            int id=i*32+lane;
            v[i]=(id<485)?((skeys[r*485+id]<<16)|(65535u-uint32_t(id))):0;
        }
        int position=top_lane842<Strategy,Fixed>(sg,v,count);
#pragma unroll
        for(int i=0;i<16;i++){
            int pick=2*i+lane/16;
            int best=sycl::select_from_group(sg,position,pick);
            int id=best*16+lane%16;
            v[i]=pick<count?((keys[r*7760+id]<<16)|(65535u-uint32_t(id))):0u;
        }
        int chosen=top_lane842<Strategy,Fixed>(sg,v,count),rank=0;
        if constexpr(Exchange){
#pragma unroll
            for(int i=0;i<32;i++)rank+=sycl::select_from_group(sg,chosen,i)<chosen;
        }else {
#pragma unroll 1
            for(int i=0;i<count;i++)rank+=sycl::select_from_group(sg,chosen,i)<chosen;
        }
        if(lane<count)out[r*stride+rank]=chosen;
    });
}
