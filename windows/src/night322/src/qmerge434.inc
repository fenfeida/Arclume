// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Single-slot QSA decode. The row and head are uniform within each subgroup.
// Use exactly the same chunk order, scale, and BF16 rounding as QsaMergeK.
template<bool TREE,int U,int SG,int MODE> class Merge434;
template<bool TREE,int U,int SG,int MODE>
sycl::event merge434(sycl::queue&q,const QsaShape &s,int rows,int ldy,const SegW &sw,const QsaScratch &sc){
  static_assert(kD==256 && kTile==64 && kQsaTiles==33);
  const int hq=s.hq(),hkv=s.hkv(),G=s.lgrp(),rstride=sw.stride, seg_rows=sw.seg_rows;
  const float *part=sc.part,*y=sc.y;
  const int32_t *sel_n=sc.sel_n,*rec=sw.rec;
  bf16 *out=sc.attn;
  constexpr int slots=kQsaTiles;
  return q.parallel_for<Merge434<TREE,U,SG,MODE>>(sycl::nd_range<3>({size_t(rows),size_t(hkv),size_t(G)*kD},{1,1,kD}),
  [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
    const int r=it.get_group(0),k=it.get_group(1),j=it.get_group(2);
    const int d=it.get_local_id(2),h=k*G+j;
    const SegRow sr=seg_row(rec,rstride,seg_rows,r);
    int p=sr.pos;
    if constexpr(TREE)p=tree_row(rec,rstride,sr).vp;
    const int nb=(p+1)/kQsaCompress;
    const int tokens=(nb<=kQsaTopBlocks?nb:sel_n[r])*kQsaCompress+(p+1-nb*kQsaCompress);
    const int nt=(tokens+kTile-1)/kTile;
    const float *pb=part+(size_t(r*hkv+k)*slots*G+j)*kPartStride;
    const size_t ts=size_t(G)*kPartStride;
    float L=0.f,O=0.f,M=-INFINITY;
    if constexpr(MODE==0){
#pragma unroll 8
      for(int t=0;t<nt;t++)M=sycl::fmax(M,pb[t*ts+kD]);
#pragma unroll 1
      for(int t0=0;t0<nt;t0+=U){
        float mv[U],lv[U],ov[U];
#pragma unroll
        for(int i=0;i<U;i++){
          int t=sycl::min(t0+i,nt-1);
          mv[i]=pb[t*ts+kD];lv[i]=pb[t*ts+kD+1];ov[i]=pb[t*ts+d];
        }
#pragma unroll
        for(int i=0;i<U;i++){
          float e=t0+i<nt?sycl::exp(mv[i]-M):0.f;
          L+=lv[i]*e;O+=ov[i]*e;
        }
      }
    }else{
      auto sg=it.get_sub_group();
      const int lane=sg.get_local_linear_id();
      constexpr int R=32/SG;
      float v[R],l[R],w[R];
#pragma unroll
      for(int b=0;b<R;b++){
        int c=lane+b*SG;
        v[b]=c<nt?pb[c*ts+kD]:-INFINITY;
        l[b]=c<nt?pb[c*ts+kD+1]:0.f;
        M=sycl::fmax(M,v[b]);
      }
      M=sycl::reduce_over_group(sg,M,sycl::maximum<float>());
      float last=nt==33?pb[32*ts+kD]:-INFINITY;
      M=sycl::fmax(M,last);
#pragma unroll
      for(int b=0;b<R;b++)w[b]=sycl::exp(v[b]-M);
#pragma unroll
      for(int i=0;i<32;i+=U){
        if constexpr(MODE==2){if(i>=nt)break;}
        float ov[U];
#pragma unroll
        for(int c=0;c<U;c++){
          int t=i+c;
          ov[c]=t<nt?pb[t*ts+d]:0.f;
        }
#pragma unroll
        for(int c=0;c<U;c++){
          unsigned b=(i+c)/SG,z=(i+c)%SG;
          float e=sycl::group_broadcast(sg,w[b],z);
          float lz=sycl::group_broadcast(sg,l[b],z);
          L+=lz*e;O+=ov[c]*e;
        }
      }
      if(nt==33){
        float e=sycl::exp(last-M);
        L+=pb[32*ts+kD+1]*e;O+=pb[32*ts+d]*e;
      }
    }
    const float a=bfr(O/L);
    const float gt=bfr(y[size_t(r)*ldy+h*2*kD+kD+d]);
    const float sg=bfr(1.f/(1.f+sycl::exp(-gt)));
    out[(size_t(r)*hq+h)*kD+d]=bf16(a*sg);
  });
}
