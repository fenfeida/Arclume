// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S290: SIMD8 DPAS. One work-item scores eight neighboring keys and 2, 4, or 8 consecutive rows.
// Gather the query in VNNI order. Preserve the eight BF16 DPAS slices, the ReLU and ordered sum.
// Do not create a 4KB transposed query image in registers for each work-item.
template<bool TREE,int NR> class Q4Score290;
template<bool TREE,int NR>
sycl::event score290(sycl::queue &q, int rows, const QsaCache &c, const SegW &sw, int blk_bound, const QsaScratch &sc, int stride, int r_lo = 0,
                  int r_hi = std::numeric_limits<int>::max()) {
  static_assert(kID==128 && kM==4 && kQsaIdxHeads==4 && kQsaPageBlocks==16 && (NR==2||NR==4||NR==8));
  constexpr int W=16;
  const int nw = std::max(1, (blk_bound+8*W-1)/(8*W));
  const int sr_rows=seg_size(rows,sw.seg_rows),nseg=seg_count(rows,sw.seg_rows),gps=(sr_rows+NR-1)/NR;
  const bf16 *iq0 = sc.iq,*kc = c.kc,*tkc = c.tkc;
  const int32_t *pages0=c.pages,*rec=sw.rec;
  const int slot_pages=c.slot_pages,rstride=sw.stride,seg_rows=sw.seg_rows;
  uint32_t *out0=sc.score;
  return q.parallel_for<Q4Score290<TREE,NR>>(
    sycl::nd_range<3>({size_t(nseg),size_t(gps),size_t(nw)*W},{1,1,W}),
    [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
      const int sg=it.get_group(0),gi=it.get_group(1), bg=(it.get_group(2)*W+it.get_local_id(2))*8;
      int sg0=0,seg_n=0;
      seg_span(seg_rows,rows,sg,sg0,seg_n);
      const int r0=sg0+gi*NR;
      const int nr=seg_n-gi*NR<NR?seg_n-gi*NR:NR;
      if(nr<=0 || r0+nr<=r_lo || r0>=r_hi)return;
      const SegRow srw=seg_row(rec,rstride,seg_rows,r0);
      const int pos0=srw.pos-srw.j;
      // Match the rounded 4-row group's stores exactly, even for an incomplete final page.
      const int gr0=(gi*NR)&~3,grn=seg_n-gr0<4?seg_n-gr0:4;
      const int gmax=NR==8?(srw.pos+nr)/4:(pos0+gr0+grn)/4;
      if(bg>=gmax)return;
      const int32_t* pages=pages0+size_t(srw.slot)*slot_pages;
      const size_t row=size_t(pages[bg/16])*16+(bg&15);
      const float inv=1.f/sycl::sqrt(float(kID));
      uint64_t tw=0;
      if constexpr(TREE)tw=rstride>=kSegRec?rec_word(rec+srw.seg*rstride,kSegTree,kSegTreeHi):0ull;
      const bool correction=TREE && (tw&kTreeFlag) && bg+8>pos0/4;
      auto score_pair=[&](int rel,int keep, esimd::simd<bf16,1024>& A) SYCL_ESIMD_FUNCTION {
        const int r=r0+rel;
        const uint32_t *src=reinterpret_cast<const uint32_t*>(iq0+size_t(r)*4*kID);
        esimd::simd<uint32_t,8> off(0,256);
        if(rel+1>=nr)off &= 1023u;
        esimd::simd<float,64> acc(0.f);
#pragma unroll
        for(int j=0;j<8;++j) {
          esimd::simd<bf16,128> a;
#pragma unroll
          for(int m=0;m<8;m++)a.template select<16,1>(m*16)=A.template select<16,1>(m*kID+j*16);
          esimd::simd<uint32_t,64> raw=esimd::gather<uint32_t,64,8>(src+j*8,off);
          esimd::simd<bf16,128> b=raw.template bit_cast_view<bf16>();
          acc=xmx::dpas<8,8,float,float,bf16,bf16>(acc,b,a);
        }
#pragma unroll
        for(int u=0;u<2;u++){
          if(rel+u<nr && (keep<0 || keep==u)){
            esimd::simd<float,8> sum(0.f);
#pragma unroll
            for(int h=0;h<4;h++){
              esimd::simd<float,8> v=acc.template select<8,8>(u*4+h);
              v.merge(esimd::simd<float,8>(0.f),v<0.f);
              sum+=v;
            }
            sum*=inv;
            esimd::simd<uint32_t,8> key=sum.template bit_cast_view<uint32_t>();
            key &= 0x7fffffffu;
            esimd::block_store<uint32_t,8>(out0+size_t(r+u)*stride+bg,key);
          }
        }
      };
      auto read_keys=[&]() SYCL_ESIMD_FUNCTION {
        esimd::simd<bf16,1024> A;
#pragma unroll
        for(int j=0;j<4;j++)A.template select<256,1>(j*256)=esimd::block_load<bf16,256>(kc+row*kID+j*256);
        return A;
      };
      if constexpr(TREE) {
        if(correction){
          for(int ir=0;ir<nr;ir++){
            int dep=0;
            const uint64_t anc=tree_anc_word(tw,srw.j+ir,&dep);
            const int nb=(pos0+dep+1)/4;
            auto A=read_keys();
#pragma unroll
            for(int m=0;m<8;m++){
              const int t=(bg+m)*4+3-pos0;
              if(t>=0 && bg+m<nb)
                A.template select<128,1>(m*kID)=esimd::block_load<bf16,128>(tkc+size_t(sg0+anc_row(anc,t))*kID);
            }
            score_pair(ir&~1,ir&1,A);
          }
          return;
        }
      }
      auto A=read_keys();
#pragma unroll
      for(int rel=0;rel<NR;rel+=2){
        if(rel<nr) {
          if constexpr(NR==8){
            const int z=rel&~3;
            if(bg>=(srw.pos+(nr<z+4?nr:z+4))/4)continue;
          }
          score_pair(rel,-1,A);
        }
      }
    });
}
