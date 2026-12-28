// Conditional proposal calibration. These scores determine the proposed
// tree only. Sampling and verification are performed by the target model.
namespace spread270 {
#include "policy_u.inc"
class Estimate;
inline sycl::event score_tree(sycl::queue& q,const uint64_t* keys,int sub_k,int sub_s0,
                             float* buf,const DraftNoiseRec* noise,int policy) {
    return q.submit([&](sycl::handler &h){
        h.parallel_for<Estimate>(sycl::nd_range<1>(16*Heads,16),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg=it.get_sub_group();
            const int row=it.get_group(0),j=it.get_local_id(0);
            const int d=row?2+(row-1)/16:1;
            const auto nz=*noise;
            bool sampled=nz.inv_t>0.f;
            bool apply=sampled?((policy&1)&&nz.inv_t>=1.f&&nz.inv_t<=2.f):bool(policy&2);
            auto* prior=keys+16*d;
            const float raw=buf[2048+16*row+j];
            const auto key=prior[j];
            const float best=value(prior[0]),b=value(key);
            float score=.8f*raw,miss=0.f,blend=(policy&4)?.55f:1.f;
            if(apply) {
                int parent=row?(row-1)%16:0;
                const auto* pc=prior-16;
                const float delta=d>1?sycl::clamp(value(pc[parent])-value(pc[0]),-6.f,0.f):0.f;
                const float margin=d>1?sycl::clamp(value(pc[0])-value(pc[1]),0.f,8.f):0.f;
                const float gap=sycl::clamp(best-value(prior[1]),0.f,8.f);
                const float top=buf[4000+row*4],clead=buf[4001+row*4];
                const float x=b-best,v=raw-b,r=sycl::clamp(raw-top,-10.f,0.f);
                const float a=j==0,p=j==int(buf[4002+row*4]);
                const int tok=token(key,sub_k,sub_s0);
                const float g=sampled?sycl::clamp(util::gumbel(nz.key,nz.pos+uint64_t(d-1),tok),-17.f,17.f)/nz.inv_t:0.f;
                float evidence=0.f,link=0.f,npeak=0.f,nmass=0.f;
                if(d<7) {
                    int next=1+(d-1)*16+j;
                    float nn=buf[4000+next*4],xx=value(prior[16]);
                    npeak=buf[4001+next*4];
                    nmass=buf[4003+next*4];
                    evidence=sycl::clamp(nn-xx-1.25f*nmass,-6.f,6.f);
                    link=sycl::clamp(buf[2048+16*next]-xx,-6.f,6.f);
                }
                const float* w=local_policy[(sampled?3:0)+(d<3?d-1:2)];
                float z=w[0]*x+w[1]*v+w[2]*g+w[3]*sycl::clamp(x,-2.f,0.f)+w[4]*a+
                      w[8]*p+w[9]*r+w[10]*sycl::clamp(r,-2.f,0.f)+w[11]*sycl::clamp(g,-1.f,1.5f)+
                      .25f*(w[12]*r*g+w[13]*g*clead+w[14]*delta*v+w[15]*margin*v+w[16]*gap*p+w[17]*clead*a)+
                      w[18]*evidence+w[19]*link+w[20]*npeak+w[21]*nmass+w[22]*nmass*r*.25f+
                      w[23]*sycl::clamp(v,-2.f,2.f)+w[24]*sycl::fabs(v)+w[25]*delta*r*.25f+
                      (w[26]*r+w[27]*g)*(d*.15f);
                score=(1.f-blend)*.8f*(x+v)+blend*z;
                miss=w[5]+w[6]*sycl::fmax(-9.f,value(prior[15])-best)+w[7]*sycl::fmax(-4.f,value(prior[1])-best)+
                     w[28]*sycl::clamp(top-best,-4.f,4.f)+w[29]*clead+w[30]*delta+w[31]*(d-3.f);
            }
            float mx=sycl::reduce_over_group(sg,score,sycl::maximum<float>());
            float e=sycl::exp(score-mx),norm=0.f;
            int n=0;
            #pragma unroll
            for(int k=0;k<16;++k){
                float y=sycl::select_from_group(sg,score,k);
                n+=(y>score || (y==score && k<j));
                norm+=sycl::select_from_group(sg,e,k);
            }
            if(apply)norm+=blend*sycl::exp(miss-mx);
            if(n<Slots){
                buf[row*Slots+n]=score-mx-sycl::log(norm);
                buf[Heads*Slots+row*Slots+n]=float(j);
            }
        });
    });
}
inline sycl::event calibrated(sycl::queue& q,const uint64_t* keys,const float* hp,const bf16* pred,
                 const bf16* succ,const int32_t* anchor,int sub_k,int sub_s0,
                 int32_t* out,float* buf,const DraftNoiseRec* nz,int policy) {
    prepare<26>(q,keys,hp,pred,succ,anchor,sub_k,sub_s0,1.f,buf);
    score_tree(q,keys,sub_k,sub_s0,buf,nz,policy);
    return select_tree<false>(q,keys,buf,sub_k,sub_s0,out);
}
}
