#pragma once
#include "qsa.hpp"
namespace sp2 {
struct Work {
    bf *x,*n,*coef,*a,*g,*gu,*mid,*d;
    Attention attn;
    Work(Scratch& ar):attn(ar){
        x=ar.take<bf>(8*H);n=ar.take<bf>(8*H);coef=ar.take<bf>(8*512);
        a=ar.take<bf>(8*H);g=ar.take<bf>(8*H);gu=ar.take<bf>(8*6144);
        mid=ar.take<bf>(8*3072);d=ar.take<bf>(8*H);
    }
};
class NormH;class MixInput;class MixOutput;class MlpAct;
inline void norm(sycl::queue& q,const float* weight,bf* h,bf* out,const bf* ctx=nullptr){
    q.parallel_for<NormH>(sycl::nd_range<1>(8*256,256),[=](sycl::nd_item<1> it){
        const int r=it.get_group(0),j=it.get_local_id(0);int off=r*H;
        float ss=0.f,x[8];
        if(r==B){for(int k=j;k<H;k+=256)out[off+k]=bf(0.f);return;}
        for(int k=0;k<8;++k){
            int i=j+k*256;float v=fp(h[off+i]);
            if(ctx){v=rn(v+fp(ctx[i]));h[off+i]=bf(v);}
            ss+=v*v;x[k]=v;
        }
        const float inv=inv_rms(it,ss);
        for(int k=0;k<8;++k){
            int i=j+k*256;
            out[off+i]=bf(x[k]*inv*weight[i]);
        }
    });
}
inline float conv(const bf* in,const bf* coef,const float* base,int r,int j,int step){
    const bf* dyn=coef+r*512+j/16+step*256;
    const float* w=base+j+step*2*H;
    float s=fp(in[r*H+j])*(fp(dyn[0])+w[0]);
    if(r)s+=fp(in[(r-1)*H+j])*(fp(dyn[128])+w[H]);
    return rn(s);
}
inline void mix_before(sycl::queue& q,const Store& w,const std::string& name,Work t,bf* h,const bf* ctx=nullptr){
    auto* weight=w.coeff(name+"n",H),*base=w.coeff(name+"ck",4*H);
    norm(q,weight,h,t.n,ctx);
    linear<8>(q,w.mat(name+"cp",512,H),t.n,t.coef);
    q.parallel_for<MixInput>(sycl::range<1>(8*H),[=](sycl::id<1> ii){
        int i=ii[0];t.x[i]=bf(i<B*H?conv(t.n,t.coef,base,i/H,i%H,0):0.f);
    });
}
inline void mix_after(sycl::queue& q,const Store& w,const std::string& name,
                      Work t,bf* h,const bf* in,const bf* extra=nullptr){
    auto* base=w.coeff(name+"ck",4*H);
    q.parallel_for<MixOutput>(sycl::range<1>(B*H),[=](sycl::id<1> ii){
        const int i=ii[0],r=i/H,j=i%H;
        auto* dy=t.coef+r*512+j/16+256;
        auto* wt=base+2*H+j;
        float x=(extra?rn(fp(in[i])+fp(extra[i])):fp(in[i]))*(fp(dy[0])+wt[0]);
        if(r)x+=(extra?rn(fp(in[i-H])+fp(extra[i-H])):fp(in[i-H]))*(fp(dy[128])+wt[H]);
        h[i]=bf(fp(h[i])+rn(x));
    });
}
inline void mlp(sycl::queue& q,const Store& w,const std::string& p,Work t,bf* h){
    mix_before(q,w,p+"m",t,h);
    linear<8>(q,w.mat(p+"gu",6144,H),t.x,t.gu);
    q.parallel_for<MlpAct>(sycl::range<1>(8*3072),[=](sycl::id<1> ii){
        int i=ii[0],j=(i/3072)*6144+i%3072;
        t.mid[i]=bf(silu(fp(t.gu[j]))*fp(t.gu[j+3072]));
    });
    linear<8>(q,w.mat(p+"down",H,3072),t.mid,t.d);
}
} // namespace sp2
