// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Single-slot QSA decode. The row and head are uniform within each subgroup.
// Use exactly the same chunk order, scale, and BF16 rounding as QsaMergeK.
template<bool TREE,int U,int SG,int MODE> class Merge781;
template<bool TREE,int U,int SG,int MODE>
sycl::event merge781(sycl::queue&q,const QsaShape &s,int rows,int ldy,const SegW &sw,const QsaScratch &sc){
  static_assert(kD==256 && kTile==64 && kQsaTiles==33);
  constexpr int hq=8,hkv=1,G=8;
  const int rstride=sw.stride, seg_rows=sw.seg_rows;
  const float *part=sc.part,*y=sc.y;
  const int32_t *sel_n=sc.sel_n,*rec=sw.rec;
  bf16 *out=sc.attn;
  constexpr int slots=kQsaTiles;
  return q.parallel_for<Merge781<TREE,U,SG,MODE>>(sycl::nd_range<3>({size_t(rows),size_t(hkv),size_t(G)*kD},{1,1,kD}),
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
    constexpr size_t ts=G*kPartStride;
    float L=0.f,O=0.f,M=-INFINITY;
    static_assert(SG==32 && (U==4||U==8));
    constexpr bool wave=(MODE==1 || MODE==3 || MODE==5);
    constexpr bool useBulk=MODE>=2;
    const int nfull=useBulk && nt>=32?32:0;
    if constexpr(wave){
      auto sg=it.get_sub_group();
      const int lane=sg.get_local_linear_id();
      float v=lane<nt?pb[lane*ts+kD]:-INFINITY;
      M=sycl::reduce_over_group(sg,v,sycl::maximum<float>());
      if(nt==33)M=sycl::fmax(M,pb[32*ts+kD]);
    }else{
#pragma unroll 8
      for(int i=0;i<nt;i++)M=sycl::fmax(M,pb[i*ts+kD]);
    }
    if constexpr(useBulk){
      if(nfull){
#pragma unroll 1
        for(int t0=0;t0<32;t0+=U){
          float mv[U],lv[U],ov[U];
#pragma unroll
          for(int i=0;i<U;i++){
            const float *b=pb+(t0+i)*ts;
            if constexpr(MODE>=4){
              sycl::float2 p;
              __builtin_memcpy(&p,b+kD,sizeof(p));
              mv[i]=p[0];lv[i]=p[1];
            }else{
              mv[i]=b[kD];lv[i]=b[kD+1];
            }
            ov[i]=b[d];
          }
#pragma unroll
          for(int i=0;i<U;i++){
            float e=sycl::exp(mv[i]-M);
            L+=lv[i]*e;O+=ov[i]*e;
          }
        }
      }
    }
#pragma unroll 1
      for(int t0=nfull;t0<nt;t0+=U){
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
    const float a=bfr(O/L);
    const float gt=bfr(y[size_t(r)*ldy+h*2*kD+kD+d]);
    const float sg=bfr(1.f/(1.f+sycl::exp(-gt)));
    out[(size_t(r)*hq+h)*kD+d]=bf16(a*sg);
  });
}
