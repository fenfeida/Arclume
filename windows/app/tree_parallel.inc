// The successor distribution depends only on (depth, predecessor).
// Seven proposals therefore need at most 1 + 6*16 conditional distributions.
// Keep the original 16x16 summation order, arithmetic and strict tie breaks.
namespace spread270 {
constexpr int Heads=97, Width=16, Slots=8, Rank=256;
static_assert(kDfTopK==Width && kTreeRows>=8);
inline int token(uint64_t key,int sub_k,int sub_s0){
    int v=int(0xfffffffeu-uint32_t(key));
    return sub_k>0 && v>=sub_k?v-sub_k+sub_s0:v;
}
inline float value(uint64_t key){
    uint32_t o=uint32_t(key>>32);
    return sycl::bit_cast<float>(((o&0x8000)?(o&0x7fffu):(~o&0xffffu))<<16);
}
template<int M>class Matrix;
template<bool Stage>class Select;
template<int Mode>
sycl::event prepare(sycl::queue &q,const uint64_t* keys,const float *hp,
                   const bf16* pred,const bf16* succ,const int32_t* anchor,
                   int sub_k,int sub_s0,float inv_temp,float *buf) {
    constexpr int stride=(Mode&1)?17:16;
    constexpr bool warp=Mode&2;
    return q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> part(sycl::range<1>(warp?1:stride*16),h);
        sycl::local_accessor<float,1> scores(sycl::range<1>(16),h);
        h.parallel_for<Matrix<Mode>>(sycl::nd_range<1>(Heads*256,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int g=it.get_group(0),i=it.get_local_id(0),b=i/16,p=i%16;
            const int d=g?1+(g-1)/16:0;
            int prev=g?token(keys[16+g-1],sub_k,sub_s0):*anchor;
            uint64_t key=keys[(d+1)*16+b];
            const int t=token(key,sub_k,sub_s0);
            const bf16* P=pred+prev*Rank+p*16;
            const bf16* S=succ+t*Rank+p*16;
            const float* H=hp+(d+1)*Rank+p*16;
            float a=0.f;
            if constexpr(Mode&8){
                #pragma unroll
                for(int j=0;j<16;++j)a+=bfr(float(P[j])*bfr(H[j]))*float(S[j]);
            }else{
                #pragma unroll 4
                for(int j=0;j<16;++j)a+=bfr(float(P[j])*bfr(H[j]))*float(S[j]);
            }
            if constexpr(warp){
                float z=0.f;
                #pragma unroll
                for(int j=0;j<16;++j)z+=sycl::select_from_group(it.get_sub_group(),a,j);
                if(!p)scores[b]=(value(key)+z)*inv_temp;
            }else{
                part[b*stride+p]=a;
                sycl::group_barrier(it.get_group());
                if(i<16){
                    float z=0.f;
                    #pragma unroll
                    for(int j=0;j<16;++j)z+=part[i*stride+j];
                    scores[i]=(value(keys[(d+1)*16+i])+z)*inv_temp;
                }
            }
            sycl::group_barrier(it.get_group());
            if(i<16) {
                const float me=scores[i];
                int rank=0;
                float mx=scores[0];
                #pragma unroll
                for(int c=0;c<16;++c) {
                    const float v=scores[c];
                    rank+=v>me || (v==me && c<i);
                    mx=sycl::fmax(mx,v);
                }
                float norm=0.f;
                #pragma unroll
                for(int c=0;c<16;++c)norm+=sycl::exp(scores[c]-mx);
                if(rank<Slots) {
                    buf[g*Slots+rank]=me-mx-sycl::log(norm);
                    buf[Heads*Slots+g*Slots+rank]=float(i);
                }
            }
        });
    });
}

template<bool Stage>
sycl::event select_tree(sycl::queue& q,const uint64_t* keys,const float* buf,
                        int sub_k,int sub_s0,int32_t* out){
    constexpr int G=Stage?128:16,H=Heads*Slots;
    return q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> local(sycl::range<1>(Stage?H*2:1),h);
        sycl::local_accessor<int32_t,1> word(sycl::range<1>(Stage?112:1),h);
        h.parallel_for<Select<Stage>>(sycl::nd_range<1>(G,G),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int lane=it.get_local_id(0);
            auto sg=it.get_sub_group();
            if constexpr(Stage){
                for(int j=lane;j<2*H;j+=G)local[j]=buf[j];
                if(lane<112)word[lane]=token(keys[lane+16],sub_k,sub_s0);
                sycl::group_barrier(it.get_group());
                if(lane>=16)return;
            }
            int row=0,index=0,depth=0,col=0,parent=0;
            float prob=0.f;
            #pragma unroll 1
            for(int count=1;count<=7;++count) {
                const int j=row*Slots+index;
                const float lp=Stage?local[j]:buf[j];
                const int k=int(Stage?local[j+H]:buf[j+H]);
                const float p=lane<count?prob+lp:-std::numeric_limits<float>::infinity();
                const float best=sycl::reduce_over_group(sg,p,sycl::maximum<float>());
                const int id=sycl::reduce_over_group(sg,p==best?lane:16,sycl::minimum<int>());
                const int pos=sycl::select_from_group(sg,depth*16+k,id);
                if(lane==id)++index;
                if(lane==count){
                    parent=id;
                    col=pos;
                    depth=1+pos/16;
                    // The seventh child will never be expanded.
                    row=count==7?0:1+pos;
                    prob=best;
                }
            }
            if(!lane)out[0]=7;
            for(int j=lane;j<kTreeRows;j+=16){
                const int tok=Stage?word[col]:token(keys[16+col],sub_k,sub_s0);
                if(j>=1&&j<=7) {
                    out[j]=tok;
                    out[kTreeRows+j]=parent;
                }
                if(j>=7){
                    out[1+j]=0;
                    out[1+kTreeRows+j]=0;
                }
            }
        });
    });
}
template<int Mode>
sycl::event plan(sycl::queue& q,const uint64_t* keys,const float* hp,const bf16* pred,
                 const bf16* succ,const int32_t* anchor,int sub_k,int sub_s0,
                 int32_t* out,float inv_temp,float* buf) {
    prepare<Mode&~4>(q,keys,hp,pred,succ,anchor,sub_k,sub_s0,inv_temp,buf);
    return select_tree<bool(Mode&4)>(q,keys,buf,sub_k,sub_s0,out);
}
}
