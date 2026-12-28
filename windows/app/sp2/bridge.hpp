#pragma once
#include "layer.hpp"
namespace sp2 {
struct Bridge {
    bf *state,*snd,*q,*gd,*mid,*up,*lm,*e,*en,*kv,*u,*write;
    uint32_t *best,*ids;
    float *prob,*weights;
    Bridge(Scratch& a){
        state=a.take<bf>(8*H);snd=a.take<bf>(8*H);q=a.take<bf>(8*512);
        gd=a.take<bf>(8*768);mid=a.take<bf>(8*384);up=a.take<bf>(8*H);
        lm=a.take<bf>(8*8192);e=a.take<bf>(8*H);en=a.take<bf>(8*H);
        kv=a.take<bf>(8*1024);u=a.take<bf>(8*512);write=a.take<bf>(8*H);
        best=a.take<uint32_t>(6*512);ids=a.take<uint32_t>(6*16);
        prob=a.take<float>(6*16);weights=a.take<float>(8*8*8);
    }
};
// Sort signed BF16 logits in descending order. On a tie prefer the smaller
// core-vocabulary index. All indices here are local to bridge.core_ids.
inline uint32_t sortable(float x,int d) {
    const uint32_t u=sycl::bit_cast<uint32_t>(x);
    return ((u^((u&0x80000000u)?0xffff0000u:0x80000000u))&0xffff0000u)|(65535u-d);
}
class Bact; class Badd; class Bbest; class Bmerge; class Bprob; class Bemb;
class Bweights; class Battn; class Bwrite;
inline void bridge(sycl::queue& q,const Store& w,int hop,Bridge t,bf* h,const bf* embed){
    const std::string p="b"+std::to_string(hop)+".";
    norm(q,w.coeff(p+"state",H),h,t.state);
    norm(q,w.coeff(p+"read",H),h,t.snd);
    linear<8>(q,w.mat("bq",512,H),t.state,t.q);
    linear<8>(q,w.mat(p+"gd",768,H),t.snd,t.gd);
    q.parallel_for<Bact>(sycl::range<1>(8*384),[=](sycl::id<1> ii){
        int i=ii[0],d=i/384*768+i%384;
        t.mid[i]=bf(silu(fp(t.gd[d]))*fp(t.gd[d+384]));
    });
    linear<8>(q,w.mat(p+"up",H,384),t.mid,t.up);
    q.parallel_for<Badd>(sycl::range<1>(8*H),[=](sycl::id<1> ii){
        int i=ii[0];t.up[i]=bf(fp(t.snd[i])+fp(t.up[i]));
    });
    linear<8>(q,w.mat("core.lm",8192,H),t.up,t.lm);
    q.parallel_for<Bbest>(sycl::nd_range<1>(6*8192,256),[=](sycl::nd_item<1> it){
        int i=it.get_global_id(0),g=it.get_group(0),j=it.get_local_id(0);
        uint32_t val=sortable(fp(t.lm[i]),i%8192);
        for(int b=0;b<16;++b){
            auto a=sycl::reduce_over_group(it.get_group(),val,sycl::maximum<uint32_t>());
            if(!j)t.best[g*16+b]=a;
            if(val==a)val=0u;
        }
    });
    q.parallel_for<Bmerge>(sycl::nd_range<1>(6*256,256),[=](sycl::nd_item<1> it){
        int r=it.get_group(0),j=it.get_local_id(0);
        uint32_t x=t.best[r*512+j],y=t.best[r*512+j+256];
        for(int b=0;b<16;++b){
            auto a=sycl::reduce_over_group(it.get_group(),sycl::max(x,y),sycl::maximum<uint32_t>());
            if(!j)t.ids[r*16+b]=65535u-(a&65535u);
            if(x==a)x=0u;if(y==a)y=0u;
        }
    });
    auto* beta=w.coeff("b.beta",2)+hop;
    q.parallel_for<Bprob>(sycl::nd_range<1>(6*16,16),[=](sycl::nd_item<1> it){
        int r=it.get_group(0),i=it.get_global_id(0);
        const bf* lg=t.lm+r*8192;
        float a=sycl::exp((fp(lg[t.ids[i]])-fp(lg[t.ids[r*16]]))*(*beta));
        float s=sycl::reduce_over_group(it.get_group(),a,sycl::plus<float>());
        t.prob[i]=a/s;
    });
    auto* em=w.bf16("core.e",8192*H);
    q.parallel_for<Bemb>(sycl::range<1>(B*H),[=](sycl::id<1> ii){
        int i=ii[0],r=i/H,d=i%H;
        if(!r){t.e[i]=embed[d];return;}
        float a=0.f;
        for(int j=(r-1)*16;j<r*16;++j)a+=t.prob[j]*fp(em[t.ids[j]*H+d]);
        t.e[i]=bf(a);
    });
    norm(q,w.coeff(p+"emb",H),t.e,t.en);
    linear<8>(q,w.mat("bkv",1024,H),t.en,t.kv);
    q.parallel_for<Bweights>(sycl::nd_range<1>(B*8*B*64,64),[=](sycl::nd_item<1> it){
        int g=it.get_group(0),j=it.get_local_id(0),u=g/B,r=u/8,c=g%B;
        if(c>r)return;
        float a=fp(t.q[u*64+j])*fp(t.kv[c*1024+(u%8)*64+j]);
        a=sycl::reduce_over_group(it.get_group(),a,sycl::plus<float>());
        if(!j)t.weights[u*8+c]=a*.125f-.25f*sycl::exp2(float(u%8)/7.f)*(r-c);
    });
    q.parallel_for<Battn>(sycl::range<1>(B*512),[=](sycl::id<1> ii){
        int i=ii[0],r=i/512,d=i%512,u=i/64;
        const auto* a=t.weights+u*8;
        float m=a[0];
        for(int j=1;j<=r;++j)m=sycl::fmax(m,a[j]);
        float sum=0.f,acc=0.f;
        for(int j=0;j<=r;++j){
            float p=sycl::native::exp(a[j]-m);sum+=p;acc+=p*fp(t.kv[j*1024+512+d]);
        }
        t.u[i]=bf(acc/sum);
    });
    linear<8>(q,w.mat(p+"write",H,512),t.u,t.write);
    auto* scale=w.coeff("b.w",2)+hop;
    q.parallel_for<Bwrite>(sycl::nd_range<1>(B*256,256),[=](sycl::nd_item<1> it){
        int r=it.get_group(0),j=it.get_local_id(0);
        float ss=0.f;
        for(int i=j;i<H;i+=256){float a=fp(h[r*H+i]);ss+=a*a;}
        float s=sycl::reduce_over_group(it.get_group(),ss,sycl::plus<float>());
        float g=sycl::sqrt(sycl::fmax(s*(1.f/H),1.e-30f))*(*scale);
        for(int i=j;i<H;i+=256){
            int k=r*H+i;h[k]=bf(fp(h[k])+g*fp(t.write[k]));
        }
    });
}
} // namespace sp2
