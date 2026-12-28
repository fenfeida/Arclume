// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// DG2 Qwen4 W8A8 dense: shared integer accumulator and exact two-scale epilogue.
// The weight path is constant for the whole model. The activation transform is timed each call.
namespace xenithium::kernels::dg2pf {
namespace x714=sycl::ext::intel::esimd::xmx;
// One-time replacement for the S632 reordering. Keep the same persistent byte count.
// Input VNNI2 [K/128,N/16,8,8,16,2]; output [N/64,K/32,8,8,8,4].
template<int K> class WPack714;
template<int K>
static sycl::event wpack714(sycl::queue &q,int n,const int8_t *in,int8_t *packed){
 if(n%512||n<512||n>10240)throw std::invalid_argument("weight columns");
 return q.parallel_for<WPack714<K>>(sycl::range<1>(size_t(n)*(K/4)),[=](sycl::id<1> it){
   const int i=it[0],j=i%512,b=i/512;
   const int c=b/(K/32)*64+j/64*8+j%8;
   const int k=b%(K/32)*32+j/8%8*4;
   size_t off=(size_t(k/128)*(n/16)+c/16)*2048+(k/16%8)*256+(k/2%8)*32+(c%16)*2;
   sycl::vec<int8_t,4> data;
   data[0]=in[off];data[1]=in[off+1];data[2]=in[off+32];data[3]=in[off+33];
   reinterpret_cast<sycl::vec<int8_t,4>*>(packed)[i]=data;
 });
}
template<int K,bool Tail> class APack714;
template<int K,int M,int N,bool Pair,int U,bool Strip,bool Tail> class S8Group714;
// Padding lanes duplicate the final legal row and scale, and are never stored to dst.
template<int K,bool Tail>static sycl::event apack714(sycl::queue &q,int rows,int m,const int8_t*in,const float *sc,int8_t*out,float *tmp){
 static_assert(K==512||K==2048);constexpr int k=K;
 return q.parallel_for<APack714<K,Tail>>(sycl::range<1>(size_t(m)*(K/128)),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL {
   const int i=int(it[0]),r=i/(K/128),chunk=i%(K/128);
   const int read=Tail&&r>=rows?rows-1:r;
   if constexpr(Tail)if(chunk==0)tmp[r]=sc[read];
   auto v=es::block_load<int8_t,128>(in+read*k+chunk*128);
   auto *p=out+(r/64)*(64*k)+chunk*8192+(r%64)*32;
#pragma unroll
   for(int j=0;j<4;j++)es::block_store<int8_t,32>(p+2048*j,v.select<32,1>(32*j));
 });
}
template<int K,int M,int N,bool Pair,int U,bool Strip,bool Tail>
static sycl::event dense714(sycl::queue&q,int rows,int m,int n,int k,const int8_t*a,const int8_t*b,const float *rs,const float *cs,float *dst){
 static_assert((M==16||M==32)&&(N==16||N==32)&&M*N<=512);
 if(rows<=0||m<rows||m-rows>=4*M||(!Tail&&m!=rows)||m%(4*M)||n%(4*N*8)||k!=K)throw std::invalid_argument("S714 shape");
 // Within each work-group adjacent items are a fused pair with different columns.
 constexpr int RN=N/8,RM=M/8,L=4,W=4,GR=M*L,GC=N*W,WG=L*W,AK=Pair?128:256;
 const int groups=(m/GR)*(n/GC);
 return q.parallel_for<S8Group714<K,M,N,Pair,U,Strip,Tail>>(sycl::nd_range<1>(size_t(groups*WG),WG),
  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
   const int g=int(it.get_group(0)),lid=int(it.get_local_id(0));
   const int gm=Strip?(g/8)%(m/GR):g/(n/GC);
   const int gn=Strip?(g/8/(m/GR))*8+g%8:g%(n/GC);
   const int r=gm*GR+(lid/W)*M,c=gn*GC+(lid%W)*N;
   const int8_t *ap=a+(r/64)*(64*K)+(r%64)*32+(Pair?(lid&1)*128:0);
   const int8_t *bp=b+(c/64)*(64*K)+(c%64)*32;
   es::simd<int32_t,64> sum[RM*RN];
#pragma unroll
   for(int i=0;i<RM*RN;i++)sum[i]=0;
#pragma unroll U
   for(int p=0;p<K/32;p++){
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
        if constexpr(Pair)sum[cc*RM+rr]=x714::dpasw<8,8,int32_t,int8_t,int8_t>(sum[cc*RM+rr],bb[cc],aa[rr]);
        else sum[cc*RM+rr]=x714::dpas<8,8,int32_t,int32_t,int8_t,int8_t>(sum[cc*RM+rr],bb[cc],aa[rr]);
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
     if constexpr(Tail)if(r+rr>=rows)continue;
     es::block_store<float,N>(dst+(r+rr)*n+c,val);
   }
 });
}

template<int K,int M,int N,bool Strip,bool Tail>
static sycl::event run714(sycl::queue &q,int m,int n,const int8_t *a,const int8_t*b,const float*rs,const float*cs,int8_t*scratch,float*dst){
 constexpr int L=M*4;
 const int padded=((m+L-1)/L)*L;
 if(m<1||m>2560||n>10240||(!Tail&&m!=padded))throw std::invalid_argument("run714 dimensions");
 float *tmp=reinterpret_cast<float*>(scratch+size_t(padded)*K);
 apack714<K,Tail>(q,m,padded,a,rs,scratch,tmp);
 return dense714<K,M,N,true,1,Strip,Tail>(q,m,padded,n,K,scratch,b,Tail?tmp:rs,cs,dst);
}
template<int K,int M,int N,bool Strip>
static sycl::event auto714(sycl::queue &q,int m,int n,const int8_t *a,const int8_t*b,const float*rs,const float*cs,int8_t*scratch,float*dst){
 if(m%(M*4))return run714<K,M,N,Strip,true>(q,m,n,a,b,rs,cs,scratch,dst);
 return run714<K,M,N,Strip,false>(q,m,n,a,b,rs,cs,scratch,dst);
}
}
