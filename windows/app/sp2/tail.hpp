#pragma once
#include "bridge.hpp"
namespace sp2 {
// A numerical test head for the first 98,176 target vocabulary rows.
// All selection happens on-device. The target's own head is unchanged.
struct Selector {
    static constexpr int N=98176, tiles=(N+1023)/1024;
    static constexpr int K=16;
    bf *logits,*hn,*en,*hp,*ep,*mid,*delta;
    float *scores;
    uint64_t *top;
    uint32_t *ids,*prev;
    Selector(Scratch& a) {
        logits=a.take<bf>(8*N);hn=a.take<bf>(8*H);en=a.take<bf>(H);
        hp=a.take<bf>(8*8192);ep=a.take<bf>(8192);
        mid=a.take<bf>(4096);delta=a.take<bf>(H);
        scores=a.take<float>(B*K);top=a.take<uint64_t>(B*tiles*K);
        ids=a.take<uint32_t>(B*K);prev=a.take<uint32_t>(B);
    }
};
class TopTile;class TopPick;
template<int R> inline uint64_t take_max(sycl::nd_item<1> it,uint64_t(&row)[R]){
    uint64_t u=0;
#pragma unroll
    for(int j=0;j<R;++j)if(row[j]>u)u=row[j];
    auto best=sycl::reduce_over_group(it.get_group(),u,sycl::maximum<uint64_t>());
#pragma unroll
    for(int j=0;j<R;++j)if(row[j]==best)row[j]=0;
    return best;
}
inline void shortlist(sycl::queue& q,Selector t,Matrix lm,const bf* h) {
    constexpr int N=Selector::N,T=Selector::tiles,K=Selector::K;
    if(lm.n!=N||lm.k!=H)throw std::runtime_error("SP2 LM shape");
    linear<8>(q,lm,h,t.logits);
    q.parallel_for<TopTile>(sycl::nd_range<1>(B*T*256,256),[=](sycl::nd_item<1> it){
        const int g=it.get_group(0),r=g/T,j=it.get_local_id(0);
        uint64_t row[4]{};
#pragma unroll
        for(int i=0;i<4;++i){
            int k=(g%T)*1024+j+256*i;
            if(k<N)row[i]=(uint64_t(sortable(fp(t.logits[r*N+k]),0))<<32)|(0xffffffffu-k);
        }
        for(int k=0;k<K;++k){
            uint64_t b=take_max(it,row);if(!j)t.top[g*K+k]=b;
        }
    });
    static_assert(T==96);
    q.parallel_for<TopPick>(sycl::nd_range<1>(B*256,256),[=](sycl::nd_item<1> it){
        int r=it.get_group(0),j=it.get_local_id(0);uint64_t row[6];
#pragma unroll
        for(int k=0;k<6;++k)row[k]=t.top[r*T*K+j+256*k];
        for(int k=0;k<K;++k){
            uint64_t b=take_max(it,row);if(!j)t.ids[r*K+k]=0xffffffffu-uint32_t(b);
        }
    });
}
class CorrectEmbed;class CorrectAct;class CorrectScore;class CorrectPick;
inline void correct(sycl::queue& q,const Store& w,Selector t,Matrix lm,
                    const bf* h,const bf* embed,const bf* table){
    constexpr int K=Selector::K;
    norm(q,w.coeff("tail.hn",H),const_cast<bf*>(h),t.hn);
    linear<8>(q,w.mat("tail.h",8192,H),t.hn,t.hp);
    auto* ew=w.coeff("tail.en",H);
    const auto aux=w.mat("tail.e",8192,H),down=w.mat("tail.d",H,4096);
    for(int step=0;step<B;++step){
        q.parallel_for<CorrectEmbed>(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it){
            const int j=it.get_local_id(0);
            const bf* src=step?table+t.prev[step-1]*H:embed;
            float v[8],ss=0.f;
#pragma unroll
            for(int i=0;i<8;++i){float a=fp(src[j+256*i]);v[i]=a;ss+=a*a;}
            float inv=inv_rms(it,ss);
#pragma unroll
            for(int i=0;i<8;++i)t.en[j+256*i]=bf(v[i]*inv*ew[j+i*256]);
        });
        linear<1>(q,aux,t.en,t.ep);
        q.parallel_for<CorrectAct>(sycl::range<1>(4096),[=](sycl::id<1> jj){
            int j=jj[0];const bf* a=t.hp+step*8192+j;
            float gate=rn(fp(a[0])+fp(t.ep[j]));
            float up=rn(fp(a[4096])+fp(t.ep[4096+j]));
            t.mid[j]=bf(silu(gate)*up);
        });
        linear<1>(q,down,t.mid,t.delta);
        q.parallel_for<CorrectScore>(sycl::nd_range<1>(K*256,256),[=](sycl::nd_item<1> it){
            const int slot=step*K+it.get_group(0),id=t.ids[slot],j=it.get_local_id(0);
            // Each packed int8 pair runs along K, adjacent pairs along N.
            const int8_t* src=lm.w+(id&~7)*H+2*(id%8);
            float sum=0.f;
#pragma unroll
            for(int i=j;i<H;i+=256){
                float x=rn(fp(h[step*H+i])+fp(t.delta[i]));
                sum+=x*float(src[(i/2)*16+i%2]);
            }
            sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
            if(!j)t.scores[slot]=sum*lm.scale[id];
        });
        q.single_task<CorrectPick>([=](){
            int best=step*K;
            for(int i=1;i<K;++i)if(t.scores[step*K+i]>t.scores[best])best=step*K+i;
            t.prev[step]=t.ids[best];
        });
    }
}
} // namespace sp2
