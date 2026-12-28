#pragma once
#include "entry.hpp"

namespace sp2 {
// A QSA layer reads one of the target model's KV heads on each card.
// The sub-block of 7 new keys is private and never mutates the target cache.
struct Prefix {
    const int8_t* k;
    const float* ks;
    const uint8_t* v;
    const bf* vs;
    const int* pages;
    const int* pos;
    int row(int n) const {
        return pages ? 64*pages[n/64]+n%64 : n;
    }
};
constexpr int KEYS=2048, PITCH=2112, QKV=4608;
struct Attention {
    bf *qkv,*q,*kv,*o,*sm,*adapt;
    float *score;
    Attention(Scratch& a) {
        qkv=a.take<bf>(8*QKV);q=a.take<bf>(8*H);
        kv=a.take<bf>(8*256);o=a.take<bf>(8*H);sm=a.take<bf>(8*256);
        adapt=a.take<bf>(8*H);score=a.take<float>(8*8*PITCH);
    }
};
class QsaPrepare; class QsaScore; class QsaProb; class QsaContext;
class QsaAdapter; class QsaMerge;

inline void qsa(sycl::queue& q,const Store& w,const std::string& p,
                Attention t,const bf* x,bf* y,Prefix pre,int limit=KEYS) {
    if(limit<1||limit>KEYS)throw std::invalid_argument("SP2 KV length");
    auto *qn=w.coeff(p+"qnorm",256),*kn=w.coeff(p+"knorm",256);
    auto *sc=w.coeff(p+"qsc",H),*sink=w.coeff(p+"sink",8);
    linear<8>(q,w.mat(p+"qkv",QKV,H),x,t.qkv);
    q.parallel_for<QsaPrepare>(sycl::nd_range<1>(B*9*128,128),[=](sycl::nd_item<1> it) {
        int g=it.get_group(0),r=g/9,h=g%9,j=it.get_local_id(0);
        const bf* src=t.qkv+r*QKV+512*h;
        const float* weights=(h==8?kn:qn);
        bf* dst=(h==8?t.kv+r*256:t.q+r*H+h*256);
        float a=fp(src[j]),b=fp(src[j+128]);
        float sum=sycl::reduce_over_group(it.get_group(),a*a+b*b,sycl::plus<float>());
        float inv=sycl::rsqrt(sum*(1.f/256.f)+1e-6f);
        a=rn(a*inv*weights[j]);b=rn(b*inv*weights[j+128]);
        if(j<64){
            int other=j^32;
            float u=rn(fp(src[other])*inv*weights[other]);
            float angle=(*pre.pos+r)*sycl::exp(-16.11809565f*(float(j&31)/32.f));
            a=rn(a*sycl::cos(angle)+(j>=32?u:-u)*sycl::sin(angle));
        }
        if(h!=8){a*=sc[h*256+j];b*=sc[h*256+j+128];}
        dst[j]=bf(a);dst[128+j]=bf(b);
    });
    const int span=(limit+B+7)&~7;
    q.parallel_for<QsaScore>(sycl::nd_range<1>(B*8*span*16,128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int idx=it.get_global_id(0)/16,j=it.get_global_id(0)%16,g=idx/span,c=idx%span;
        int pos=*pre.pos,count=sycl::min(pos,limit);
        if(c>count+g/8)return;
        int n=c<count?pre.row(pos-count+c):c-count;
        const bf* a=t.q+g*256;
        float sum=0;
        if(c<count){
            const int8_t* src=pre.k+n*256;
#pragma unroll
            for(int d=j;d<256;d+=16)sum+=fp(a[d])*float(src[d]);
            sum*=pre.ks[n];
        }else{
#pragma unroll
            for(int d=j;d<256;d+=16)sum+=fp(a[d])*fp(t.kv[n*256+d]);
        }
        sum=sycl::reduce_over_group(it.get_sub_group(),sum,sycl::plus<float>());
        if(j==0)t.score[g*PITCH+c]=sum*.0625f;
    });
    q.parallel_for<QsaProb>(sycl::nd_range<1>(B*8*128,128),[=](sycl::nd_item<1> it){
        int g=it.get_group(0),j=it.get_local_id(0);
        int len=sycl::min(*pre.pos,limit)+g/8+1;
        float* s=t.score+g*PITCH;
        float m=sink[g%8];
        for(int k=j;k<len;k+=128)m=sycl::fmax(m,s[k]);
        m=sycl::reduce_over_group(it.get_group(),m,sycl::maximum<float>());
        float sum=j?0.f:sycl::native::exp(sink[g%8]-m);
        for(int k=j;k<len;k+=128){float b=sycl::native::exp(s[k]-m);sum+=b;s[k]=b;}
        sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
        for(int k=j;k<len;k+=128)s[k]/=sum;
    });
    // Sixteen lanes read one quantized group of 32 consecutive channels.
    // Eight subgroups divide the keys and share 2x8x16 partial sums.
    q.submit([=](sycl::handler& cgh){
        sycl::local_accessor<float,1> buf(256,cgh);
        cgh.parallel_for<QsaContext>(sycl::nd_range<1>(B*8*8*128,128),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int idx=it.get_group(0),g=idx/8,chunk=idx%8;
            const int j=it.get_local_id(0),d=chunk*32+(j%16)*2;
            const int pos=*pre.pos,count=sycl::min(pos,limit);
            const float* prob=t.score+g*PITCH;
            float a=0.f,b=0.f;
            for(int k=j/16;k<count;k+=8){
                int n=pre.row(pos-count+k);
                int u=pre.v[n*128+d/2];
                float sc=fp(pre.vs[n*8+chunk])*prob[k];
                a+=sc*float(((u&15)^8)-8);b+=sc*float(((u>>4)^8)-8);
            }
            const int r=g/8;
            if(j/16<=r){
                const int k=j/16;
                const bf* v=t.qkv+k*QKV+4352+d;
                a+=prob[count+k]*fp(v[0]);b+=prob[count+k]*fp(v[1]);
            }
            buf[j]=a;buf[j+128]=b;
            sycl::group_barrier(it.get_group());
            if(j<16){
                for(int k=16;k<128;k+=16){a+=buf[k+j];b+=buf[k+j+128];}
                const bf* gate=t.qkv+r*QKV+(g%8)*512+256+d;
                t.o[g*256+d]=bf(a*sig(fp(gate[0])));t.o[g*256+d+1]=bf(b*sig(fp(gate[1])));
            }
        });
    });
    linear<8>(q,w.mat(p+"o",H,H),t.o,y);
}
// TP reduction of y is performed before this step.
inline void adapt(sycl::queue& q,const Store& w,const std::string& p,Attention t,bf* y) {
    linear<8>(q,w.mat(p+"oad",256,H),y,t.sm);
    q.parallel_for<QsaAdapter>(sycl::range<1>(8*256),[=](sycl::id<1> i){
        t.sm[i[0]]=bf(silu(fp(t.sm[i[0]])));
    });
    linear<8>(q,w.mat(p+"oau",H,256),t.sm,t.adapt);
    q.parallel_for<QsaMerge>(sycl::range<1>(B*H),[=](sycl::id<1> i){
        y[i[0]]=bf(fp(y[i[0]])+fp(t.adapt[i[0]]));
    });
}
} // namespace sp2
