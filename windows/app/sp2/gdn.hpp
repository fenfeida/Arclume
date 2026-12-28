#pragma once
#include "entry.hpp"
namespace sp2 {
// Read-only access to two committed GDN states, [16 heads][value][key].
// The triangular solve applies only to proposals within the same block.
struct Gdn {
    bf *xb,*before,*mat,*o;
    float *qk,*pr,*qkdot,*kkdot,*rq,*rk,*v,*mid;
    Gdn(Scratch& a){
        xb=a.take<bf>(8*H);before=a.take<bf>(8*4096);
        mat=a.take<bf>(8*6176);o=a.take<bf>(8*H);
        qk=a.take<float>(8*2048);pr=a.take<float>(16*2*8);
        qkdot=a.take<float>(16*8*8);kkdot=a.take<float>(16*8*8);
        rq=a.take<float>(8*H);rk=a.take<float>(8*H);v=a.take<float>(8*H);mid=a.take<float>(8*H);
    }
};
template<bool> class GdnBoundary;
template<bool> class GdnConv;
template<bool> class GdnPrefix;
template<bool> class GdnRec;
template<bool> class GdnOutput;
class GdnDecay;class GdnCoeffs;
constexpr float QS=0.08838834764831844f;
template<bool WY>
inline void gdn_inner(sycl::queue& q,const Store& w,const std::string& p,Gdn t,const bf* x,
                      const bf* bnd,const float* state,bf* out){
    constexpr int Q=1024,C=WY?4096:1024,M=WY?6176:3072;
    auto* kernel=w.coeff(p+"gc",C*4),*gn=w.coeff(p+"gn",128);
    q.parallel_for<GdnBoundary<WY>>(sycl::range<1>(8*H),[=](sycl::id<1> i){
        t.xb[i[0]]=i[0]<3*H?bnd[i[0]]:bf(0.f);
    });
    auto gi=w.mat(p+"gi",M,H);
    linear<8>(q,gi,x,t.mat);
    gi.n=C;linear<8>(q,gi,t.xb,t.before);
    q.parallel_for<GdnConv<WY>>(sycl::nd_range<1>(B*C,128),[=](sycl::nd_item<1> it){
        int i=it.get_global_id(0),r=i/C,d=i%C;
        float a=0.f;
#pragma unroll
        for(int j=0;j<4;++j){
            int u=r+j-3;
            float b=fp(u<0?t.before[(u+3)*C+d]:t.mat[u*M+d]);
            a+=b*kernel[d*4+j];
        }
        a=silu(a);
        if(d<2048){
            float ss=sycl::reduce_over_group(it.get_group(),a*a,sycl::plus<float>());
            t.qk[r*2048+d]=a*sycl::rsqrt(ss+1.e-6f);
        }else if constexpr(WY)t.v[r*H+d-2048]=a;
    });
    if constexpr(WY) {
        auto* ga=w.coeff(p+"ga",16),*gb=w.coeff(p+"gb",16);
        q.parallel_for<GdnDecay>(sycl::range<1>(16),[=](sycl::id<1> ii){
            int h=ii[0];
            float cum=0.f,factor=-sycl::exp(ga[h]);
#pragma unroll
            for(int r=0;r<B;++r){
                auto* u=t.mat+r*M+6144+h;
                float v=fp(u[0])+gb[h];
                cum+=factor*(sycl::fmax(0.f,v)+sycl::log(1.f+sycl::exp(-sycl::fabs(v))));
                t.pr[h*16+r]=cum;t.pr[h*16+8+r]=sig(fp(u[16]));
            }
        });
        q.parallel_for<GdnCoeffs>(sycl::nd_range<1>(16*B*B*128,128),[=](sycl::nd_item<1> it){
            int g=it.get_group(0),d=it.get_local_id(0),h=g/(B*B),r=g/B%B,j=g%B;
            if(j>r)return;
            int kh=(h/2)*128+d;
            const float k=t.qk[j*2048+1024+kh];
            float a=t.qk[r*2048+kh]*k,b=t.qk[r*2048+1024+kh]*k;
            a=sycl::reduce_over_group(it.get_group(),a,sycl::plus<float>());
            b=sycl::reduce_over_group(it.get_group(),b,sycl::plus<float>());
            if(!d){
                float scale=sycl::exp(sycl::fmin(0.f,t.pr[h*16+r]-t.pr[h*16+j]));
                t.qkdot[h*64+r*8+j]=a*(QS*scale);
                t.kkdot[h*64+r*8+j]=b*(scale*t.pr[h*16+8+r]);
            }
        });
    }
    q.parallel_for<GdnPrefix<WY>>(sycl::nd_range<1>(H,1),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int i=it.get_global_id(0),kh=i/256;
        e::simd<float,128> s=e::simd<bf,128>(e::block_load<float,128>(state+128*i));
#pragma unroll 1
        for(int r=0;r<B;++r){
            auto* src=t.qk+r*2048+kh*128;
            e::simd<float,128> u=e::simd<bf,128>(e::block_load<float,128>(src));
            t.rq[r*H+i]=e::reduce<float>(u*s,std::plus<>())*QS;
            if constexpr(WY){
                e::simd<float,128> v=e::simd<bf,128>(e::block_load<float,128>(src+Q));
                t.rk[r*H+i]=e::reduce<float>(v*s,std::plus<>());
            }
        }
    });
    if constexpr(WY) {
        q.parallel_for<GdnRec<WY>>(sycl::range<1>(H),[=](sycl::id<1> ii){
            int i=ii[0],h=i/128;
            float rhs[B]={};
#pragma unroll
            for(int r=0;r<B;++r){
                float decay=sycl::exp(t.pr[h*16+r]);
                float val=(t.v[r*H+i]-t.rk[r*H+i]*decay)*t.pr[h*16+8+r];
                float output=t.rq[r*H+i]*decay;
#pragma unroll
                for(int j=0;j<r;++j){
                    val-=t.kkdot[h*64+r*8+j]*rhs[j];
                    output+=t.qkdot[h*64+r*8+j]*rhs[j];
                }
                rhs[r]=val;t.mid[r*H+i]=output+t.qkdot[h*64+r*8+r]*val;
            }
        });
    }
    q.parallel_for<GdnOutput<WY>>(sycl::nd_range<1>(B*H,128),[=](sycl::nd_item<1> it){
        int i=it.get_global_id(0),r=i/H,d=i%H;
        float a=WY?t.mid[i]:t.rq[i],gate=fp(t.mat[r*M+C+d]);
        float sum=sycl::reduce_over_group(it.get_group(),a*a,sycl::plus<float>());
        t.o[i]=bf(a*sycl::rsqrt(sum*(1.f/128.f)+1.e-6f)*gn[d%128]*sig(gate));
    });
    linear<8>(q,w.mat(p+"go",H,H),t.o,out);
}
inline void gdn(sycl::queue& q,const Store& w,const std::string& p,int i,Gdn t,
                const bf* x,const bf* bnd,const float* state,bf* out) {
    if(i==2)gdn_inner<false>(q,w,p,t,x,bnd,state,out);
    else gdn_inner<true>(q,w,p,t,x,bnd,state,out);
}
} // namespace sp2
