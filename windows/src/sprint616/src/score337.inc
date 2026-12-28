// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S337, a single 8-row tree. Producer stores IQ as [row pair, k16 group, 8 heads, 16].
// An extra workgroup at the FRONT handles the two possible partial K tiles.
// Its 16 work-items each handle one tree row and tile, eliminating a serial
// variable-length loop from the very last workgroup. All other tiles are history.
template<int NR> class Score337;
template<int NR>
sycl::event score337(sycl::queue&q, const QsaCache&c,const SegW&sw,int bound,const QsaScratch&sc,int stride){
  static_assert(NR==2||NR==4||NR==8);
  constexpr int W=16;
  const int groups=(bound+W*8-1)/(W*8);
  const int32_t *rec=sw.rec,*pg=c.pages;
  const int slot_pages=c.slot_pages;
  const bf16 *iq=sc.iq,*kc=c.kc,*tkc=c.tkc;
  uint32_t *dst=sc.score;
  return q.parallel_for<Score337<NR>>(sycl::nd_range<1>(size_t(groups*(8/NR)+1)*W,W),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL{
    const int group=it.get_group(0), li=it.get_local_id(0);
    const int pos0=rec[kSegPos];
    const int stop=(pos0/4)&~7;
    const bool edge=group==0;
    const int r0=edge?(li&7):((group-1)&(8/NR-1))*NR;
    const int bg=edge?stop+(li&8):(((group-1)/(8/NR))*W+li)*8;
    if(edge?bg>=(pos0+4+(r0&4))/4:bg>=stop)return;
    const int32_t *pages=pg+size_t(rec[kSegSlot])*slot_pages;
    const size_t row=size_t(pages[bg/16])*16+(bg&15);
    esimd::simd<bf16,1024> keys;
#pragma unroll
    for(int t=0;t<4;t++) keys.template select<256,1>(t*256)=esimd::block_load<bf16,256>(kc+row*128+t*256);
    if(edge){
      const uint64_t tw=rec_word(rec,kSegTree,kSegTreeHi);
      if(tw&kTreeFlag){
        int depth=0;
        const uint64_t path=tree_anc_word(tw,r0,&depth);
        const int nb=(pos0+depth+1)/4;
#pragma unroll
        for(int off=0;off<8;off++){
          const int t=(bg+off)*4+3-pos0;
          if(t>=0 && bg+off<nb)
            keys.template select<128,1>(off*128)=esimd::block_load<bf16,128>(tkc+size_t(anc_row(path,t))*128);
        }
      }
    }
    const float inv=1.f/sycl::sqrt(float(kID));
    auto pair=[&](int r,int n) SYCL_ESIMD_FUNCTION {
      esimd::simd<float,64> acc(0.f);
#pragma unroll
      for(int k=0;k<8;k++){
        esimd::simd<bf16,128> a;
#pragma unroll
        for(int m=0;m<8;m++)a.template select<16,1>(m*16)=keys.template select<16,1>(m*128+k*16);
        const auto b=esimd::block_load<bf16,128>(iq+(r&~1)*512+k*128);
#pragma unroll
        for(int piece=0;piece<2;piece++){
          esimd::simd<float,32> sum=acc.template select<32,1>(piece*32);
          esimd::simd<bf16,64> v=a.template select<64,1>(piece*64);
          acc.template select<32,1>(piece*32)=xmx::dpas<8,4,float,float,bf16,bf16>(sum,b,v);
        }
      }
#pragma unroll
      for(int j=0;j<2;j++){
        if(n==2||j==(r&1)){
          esimd::simd<float,8> sum(0.f);
#pragma unroll
          for(int h=0;h<4;h++){
            esimd::simd<float,8> v=acc.template select<8,8>(j*4+h);
            v.merge(esimd::simd<float,8>(0.f),v<0.f);
            sum+=v;
          }
          sum*=inv;
          esimd::simd<uint32_t,8> o=sum.template bit_cast_view<uint32_t>();
          o&=0x7fffffffu;
          esimd::block_store<uint32_t,8>(dst+size_t((r&~1)+j)*stride+bg,o);
        }
      }
    };
    if(edge){pair(r0,1);return;}
    esimd::simd<float,64> acc[NR/2];
#pragma unroll
    for(int p=0;p<NR/2;p++)acc[p]=esimd::simd<float,64>(0.f);
#pragma unroll
    for(int k=0;k<8;k++){
      esimd::simd<bf16,128> a;
#pragma unroll
      for(int m=0;m<8;m++)a.template select<16,1>(m*16)=keys.template select<16,1>(m*128+k*16);
#pragma unroll
      for(int p=0;p<NR/2;p++){
        const auto b=esimd::block_load<bf16,128>(iq+(r0+2*p)*512+k*128);
#pragma unroll
        for(int piece=0;piece<2;piece++){
          esimd::simd<float,32> sum=acc[p].template select<32,1>(piece*32);
          esimd::simd<bf16,64> v=a.template select<64,1>(piece*64);
          acc[p].template select<32,1>(piece*32)=xmx::dpas<8,4,float,float,bf16,bf16>(sum,b,v);
        }
      }
    }
#pragma unroll
    for(int p=0;p<NR/2;p++){
#pragma unroll
      for(int j=0;j<2;j++){
        {
          esimd::simd<float,8> sum(0.f);
#pragma unroll
          for(int h=0;h<4;h++){
            esimd::simd<float,8> v=acc[p].template select<8,8>(j*4+h);
            v.merge(esimd::simd<float,8>(0.f),v<0.f);
            sum+=v;
          }
          sum*=inv;
          esimd::simd<uint32_t,8> o=sum.template bit_cast_view<uint32_t>();
          o&=0x7fffffffu;
          esimd::block_store<uint32_t,8>(dst+size_t(r0+2*p+j)*stride+bg,o);
        }
      }
    }
  });
}
