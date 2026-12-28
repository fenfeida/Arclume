// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

// S294. Transpose only the temporary BF16 indexer operands, never the persistent KV.
// The 8x8 dot result has query head as its outer axis. One key tile serves NR rows.
// Indexer temporary storage expires before attention's partials are written.
struct Packed294 {
  bf16 *k=nullptr,*q=nullptr;
};
class Reformat294;
sycl::event reformat294(sycl::queue&q,const QsaCache&c,const SegW&sw,const bf16*iq,int m,int keys,Packed294 z){
  const int nk=(keys+7)/8;
  const int nq=m/2; // only complete 64-row score batches read this image
  const bf16 *kc=c.kc;
  const int32_t *pt=c.pages,*rec=sw.rec;
  const int ps=c.slot_pages,st=sw.stride;
  const int n=nk+nq;
  return q.parallel_for<Reformat294>(sycl::nd_range<1>((size_t(n)+15)/16*16,16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    const int u=it.get_global_id(0);
    if(u>=n)return;
    if(u<nk){
      const int slot=st>=kSegRec?rec[kSegSlot]:0;
      const int pg=pt[size_t(slot)*ps+u/2];
      const uint32_t*src=reinterpret_cast<const uint32_t*>(kc+(size_t(pg)*2+(u&1))*1024);
      esimd::simd<uint32_t,8> off(0,256);
#pragma unroll
      for(int j=0;j<8;j++){
        auto a=esimd::gather<uint32_t,64,8>(src+j*8,off);
        esimd::block_store<uint32_t,64>(reinterpret_cast<uint32_t*>(z.k)+size_t(u)*512+j*64,a);
      }
    }else{
      int t=u-nk;
      esimd::simd<bf16,1024> a;
#pragma unroll
      for(int l=0;l<4;l++)a.template select<256,1>(l*256)=esimd::block_load<bf16,256>(iq+size_t(t)*1024+l*256);
#pragma unroll
      for(int j=0;j<8;j++){
        esimd::simd<bf16,128> b;
#pragma unroll
        for(int h=0;h<8;h++)b.template select<16,1>(h*16)=a.template select<16,1>(h*128+j*16);
        esimd::block_store<bf16,128>(z.q+size_t(t)*1024+j*128,b);
      }
    }
  });
}
template<int NR,int NB>class Score294;
template<int NR,int NB>
sycl::event batch294(sycl::queue&q,Packed294 z,int b,int pos,int keys,int stride,uint32_t*out){
  constexpr int G=8, A=NR/2,B=NB/8;
  static_assert((NR==4||NR==8||NR==16)&&(NB==8||NB==16));
  const size_t iters=(keys+NB*G-1)/(NB*G);
  return q.parallel_for<Score294<NR,NB>>(
    sycl::nd_range<2>({64/NR,iters*G},{1,G}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
      const int row=it.get_group(0)*NR,bg=(it.get_group(1)*G+it.get_local_id(1))*NB;
      if(bg>=(pos+row+NR)/4)return;
      const float inv=1.f/sycl::sqrt(128.f);
      const bf16 *qs=z.q+size_t(b+row)*512;
      const bf16 *ks=z.k+size_t(bg)*128;
      esimd::simd<float,64> acc[A*B];
#pragma unroll
      for(int i=0;i<A*B;i++)acc[i]=0.f;
#pragma unroll
      for(int blk=0;blk<8;blk++){
        esimd::simd<bf16,128> kv[B];
#pragma unroll
        for(int h=0;h<B;h++){
          if(!h || bg+8*h<keys)kv[h]=esimd::block_load<bf16,128>(ks+h*1024+blk*128);
          else kv[h]=0.f;
        }
#pragma unroll
        for(int a=0;a<A;a++){
          auto qa=esimd::block_load<bf16,128>(qs+a*1024+blk*128);
#pragma unroll
          for(int h=0;h<B;h++){
            acc[a*B+h]=xmx::dpas<8,8,float,float,bf16,bf16>(acc[a*B+h],kv[h],qa);
          }
        }
      }
#pragma unroll
      for(int a=0;a<A;a++){
#pragma unroll
        for(int h=0;h<B;h++){
          if(bg+8*h<(pos+row+((a/2)+1)*4)/4){
#pragma unroll
            for(int j=0;j<2;j++){
              esimd::simd<float,8> sum(0.f);
#pragma unroll
              for(int u=0;u<4;u++){
                esimd::simd<float,8> d=acc[a*B+h].template select<8,1>(j*32+u*8);
                d.merge(esimd::simd<float,8>(0.f),d<0.f);
                sum+=d;
              }
              sum*=inv;
              esimd::simd<uint32_t,8> result=sum.template bit_cast_view<uint32_t>();
              result&=0x7fffffffu;
              esimd::block_store<uint32_t,8>(out+size_t(row+a*2+j)*stride+bg+h*8,result);
            }
          }
        }
      }
    });
}
