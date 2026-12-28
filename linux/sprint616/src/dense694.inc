// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// DG2 Qwen4 W8A8 dense: shared integer accumulator and exact two-scale epilogue.
// The weight path is constant for the whole model. The activation transform is timed each call.
namespace xenithium::kernels::dg2pf {
namespace x694=sycl::ext::intel::esimd::xmx;
class APack694;
template<int M,int N,bool Pair,int U,bool Strip> class S8Group694;
static sycl::event apack694(sycl::queue &q,int m,int k,const int8_t*in,int8_t*out){
 return q.parallel_for<APack694>(sycl::range<1>(size_t(m)*k/128),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL {
   const int i=int(it[0]),r=i/(k/128),chunk=(i%(k/128))*4;
   const auto v=es::block_load<int8_t,128>(in+i*128);
   auto *p=out+(r/64)*(64*k)+chunk*2048+(r%64)*32;
#pragma unroll
   for(int j=0;j<4;j++)es::block_store<int8_t,32>(p+2048*j,v.select<32,1>(32*j));
 });
}
template<int M,int N,bool Pair,int U,bool Strip>
static sycl::event dense694(sycl::queue&q,int m,int n,int k,const int8_t*a,const int8_t*b,const float *rs,const float *cs,float *dst){
 static_assert((M==16||M==32)&&(N==16||N==32)&&M*N<=512);
 if(m%128||n%128||k%128||k!=2048)throw std::invalid_argument("S694 shape");
 // Within each work-group adjacent items are a fused pair with different columns.
 constexpr int RN=N/8,RM=M/8,L=4,W=4,GR=M*L,GC=N*W,WG=L*W,AK=Pair?128:256;
 const int groups=(m/GR)*(n/GC);
 return q.parallel_for<S8Group694<M,N,Pair,U,Strip>>(sycl::nd_range<1>(size_t(groups*WG),WG),
  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
   const int g=int(it.get_group(0)),lid=int(it.get_local_id(0));
   const int gm=Strip?(g/8)%(m/GR):g/(n/GC);
   const int gn=Strip?(g/8/(m/GR))*8+g%8:g%(n/GC);
   const int r=gm*GR+(lid/W)*M,c=gn*GC+(lid%W)*N;
   const int8_t *ap=a+(r/64)*(64*2048)+(r%64)*32+(Pair?(lid&1)*128:0);
   const int8_t *bp=b+(c/64)*(64*2048)+(c%64)*32;
   es::simd<int32_t,64> sum[RM*RN];
#pragma unroll
   for(int i=0;i<RM*RN;i++)sum[i]=0;
#pragma unroll U
   for(int p=0;p<64;p++){
      es::simd<int8_t,AK> aa[RM];
      es::simd<int8_t,256> bb[RN];
#pragma unroll
      for(int rr=0;rr<RM;rr++)aa[rr]=es::block_load<int8_t,AK>(ap+p*2048+rr*256);
#pragma unroll
      for(int cc=0;cc<RN;cc++)bb[cc]=es::block_load<int8_t,256>(bp+p*2048+cc*256);
#pragma unroll
      for(int cc=0;cc<RN;cc++){
#pragma unroll
       for(int rr=0;rr<RM;rr++){
        if constexpr(Pair)sum[cc*RM+rr]=x694::dpasw<8,8,int32_t,int8_t,int8_t>(sum[cc*RM+rr],bb[cc],aa[rr]);
        else sum[cc*RM+rr]=x694::dpas<8,8,int32_t,int32_t,int8_t,int8_t>(sum[cc*RM+rr],bb[cc],aa[rr]);
       }
      }
   }
   const auto row=es::block_load<float,M>(rs+r);
   const auto col=es::block_load<float,N>(cs+c);
#pragma unroll
   for(int rr=0;rr<M;rr++){
     es::simd<int32_t,N> ints;
#pragma unroll
     for(int cc=0;cc<RN;cc++)ints.template select<8,1>(cc*8)=sum[cc*RM+rr/8].template select<8,1>((rr%8)*8);
     const es::simd<float,N> scale=col*row[rr];
     es::simd<float,N> val=es::simd<float,N>(ints)*scale;
     es::block_store<float,N>(dst+(r+rr)*n+c,val);
   }
 });
}
}
