#pragma once
// DSpine2 entry for one anchor. 2048-wide state, five layer taps and a known
// input token. The seven output rows have an eighth private padding row.
#include "store.hpp"
#include <functional>
namespace sp2 {
inline constexpr int H=2048, B=7;
inline float sig(float x){return 1.f/(1.f+sycl::native::exp(-x));}
inline float silu(float x){return x*sig(x);}
inline float rn(float x){
    uint32_t u=sycl::bit_cast<uint32_t>(x);
    u=(u+0x7fffu+((u>>16)&1u))&0xffff0000u;
    return sycl::bit_cast<float>(u);
}
inline uint16_t bits(float x){return static_cast<uint16_t>(sycl::bit_cast<uint32_t>(rn(x))>>16);}
inline float fp(float x){return x;}
inline float fp(bf x){return float(x);}
struct Scratch {
    uint8_t* base=nullptr;
    size_t cursor=0,cap=0;
    template<class T> T* take(size_t n) {
        cursor=(cursor+255)&~size_t(255);
        if(cursor>cap || (cap-cursor)/sizeof(T)<n)throw std::runtime_error("SP2 arena size");
        auto* p=reinterpret_cast<T*>(base+cursor);cursor+=sizeof(T)*n;return p;
    }
};
class EntryAux;class EntryHF;class EntryNorm;class EntryLat;
class EntryCtx;class EntryState;class EntryFlatten;
struct Activations {
    bf *taps=nullptr,*bnd=nullptr,*embed=nullptr; // h, 5 aux; 2 x 3 boundary; anchor
    bf *au=nullptr,*mid=nullptr,*temp=nullptr,*hf=nullptr,*cn=nullptr,*cc=nullptr;
    bf *cat=nullptr,*gate=nullptr,*latent=nullptr,*row=nullptr,*h=nullptr,*ctx=nullptr;
    float *arms=nullptr;
    explicit Activations(Scratch& a) {
        taps=a.take<bf>(6*H);bnd=a.take<bf>(6*H);embed=a.take<bf>(H);
        au=a.take<bf>(5*H);mid=a.take<bf>(512);temp=a.take<bf>(H);hf=a.take<bf>(H);
        cn=a.take<bf>(5*H);cc=a.take<bf>(6*H);
        cat=a.take<bf>(4*H);gate=a.take<bf>(H);latent=a.take<bf>(3072);row=a.take<bf>(6*H);
        h=a.take<bf>(8*H);ctx=a.take<bf>(5*H);arms=a.take<float>(1);
    }
};
// Use fixed peer groups for the normalization sums and the same FP32
// epsilon throughout. TP ranks read identical local copies of the taps.
inline float inv_rms(sycl::nd_item<1> it,float ss,float eps=1.e-6f){
    float sum=sycl::reduce_over_group(it.get_group(),ss,sycl::plus<float>());
    return sycl::rsqrt(sum*(1.f/H)+eps);
}
inline void entry(sycl::queue& q,const Store& w,Activations t){
    auto* auxn=w.coeff("aux.n",5*H);
    q.parallel_for<EntryAux>(sycl::nd_range<1>(5*256,256),[=](sycl::nd_item<1> it){
        int g=int(it.get_group(0)),j=int(it.get_local_id(0));float s=0;
        for(int i=j;i<H;i+=256){float x=fp(t.taps[(g+1)*H+i]);s+=x*x;}
        const float inv=inv_rms(it,s);
        for(int i=j;i<H;i+=256)t.au[g*H+i]=bf(fp(t.taps[(g+1)*H+i])*inv*auxn[g*H+i]);
    });
    linear<1>(q,w.mat("aux.d",512,5*H),t.au,t.mid);
    q.parallel_for<EntryLat>(sycl::range<1>(512),[=](sycl::id<1> i){t.mid[i[0]]=bf(silu(fp(t.mid[i[0]])));});
    linear<1>(q,w.mat("aux.u",H,512),t.mid,t.temp);
    auto *nw=w.coeff("eh.n",4*H);
    q.parallel_for<EntryNorm>(sycl::nd_range<1>(2*256,256),[=](sycl::nd_item<1> it){
        const int g=it.get_group(0),j=it.get_local_id(0);
        float ss=0.f,x[8];
        for(int i=0;i<8;++i){
            int k=j+i*256;
            x[i]=g?rn(fp(t.taps[k])+fp(t.temp[k])):fp(t.embed[k]);ss+=x[i]*x[i];
            if(g)t.hf[k]=bf(x[i]);
        }
        const float avg=sycl::reduce_over_group(it.get_group(),ss,sycl::plus<float>())*(1.f/H);
        if(!j&&!g)*t.arms=sycl::sqrt(sycl::fmax(avg,1.e-6f));
        const float inv=sycl::rsqrt(avg+1.e-6f);
        for(int i=0;i<8;++i){
            const int k=j+256*i+g*H;
            t.cat[k]=bf(x[i]*inv*nw[k]);t.cat[k+2*H]=bf(x[i]*inv*nw[k+2*H]);
        }
    });
    linear<1>(q,w.mat("mtp",H,2*H),t.cat,t.gate);
    linear<1>(q,w.mat("slot.d",3072,2*H),t.cat+2*H,t.latent);
    q.parallel_for<EntryFlatten>(sycl::range<1>(6*H),[=](sycl::id<1> ii){
        const int i=int(ii[0]);
        if(i<3072)t.latent[i]=bf(silu(fp(t.latent[i])));
        t.cc[i]=t.taps[(i+H)%(6*H)];
    });
    for(int i=0;i<6;++i)
        linear<1>(q,w.mat("slot.u"+std::to_string(i),H,512),t.latent+512*i,t.row+H*i);
    linear<1>(q,w.mat("ctx",H,6*H),t.cc,t.temp);
    auto *prob=w.coeff("ctx.p",30),*norm=w.coeff("ctx.n",H);
    q.parallel_for<EntryCtx>(sycl::nd_range<1>(5*256,256),[=](sycl::nd_item<1> it){
        int g=it.get_group(0),j=it.get_local_id(0);
        float ss=0.f,x[8];
        for(int h=0;h<8;++h){
            int i=j+h*256;
            float u=0;
            for(int l=0;l<6;++l)u+=prob[g*6+l]*fp(t.cc[l*H+i]);
            x[h]=rn(fp(t.temp[i])+rn(u));ss+=x[h]*x[h];
        }
        float inv=inv_rms(it,ss);
        for(int h=0;h<8;++h){
            int i=j+h*256;t.cn[g*H+i]=bf(x[h]*inv*norm[i]);
        }
    });
    for(int i=0;i<5;++i)
        linear<1>(q,w.mat(std::to_string(i)+".ctx",H,H),t.cn+H*i,t.ctx+H*i);
    auto* emb=w.coeff("slot.e",6*H);
    q.parallel_for<EntryState>(sycl::range<1>(8*H),[=](sycl::id<1> ii){
        const int i=int(ii[0]);
        t.h[i]=i<H?bf(fp(t.embed[i])+fp(t.gate[i])):
            i<B*H?bf((*t.arms)*(emb[i-H]+fp(t.row[i-H]))):bf(0.f);
    });
}
} // namespace sp2