// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S787. BF16 split K = 1 or 4. Output remains FP32 in [split][row][col] order.
// B logical [N,K] in CPU test and A [rows,K]. Padding is never read past N.
// Packed order [N/16,K/16,2,8,8,2] and [rows/64,K/16,64,16].
namespace xenithium::kernels::bf787 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
using bf=sycl::ext::oneapi::bfloat16;
class Weight;
class Input;
static sycl::event pack(sycl::queue &q,int k,int n,const bf *b,bf *p){
 if(n%16||k%16)throw std::runtime_error("S787 pack dimensions");
 return q.parallel_for<Weight>(sycl::range<1>(size_t(k)*n/2),[=](sycl::id<1> it){
    const int i=it[0],g=i/128,t=i%128;
    const int col=g/(k/16)*16+t/64*8+t%8;
    const int r=g%(k/16)*16+(t%64)/8*2;
    p[2*i]=b[col*k+r];
    p[2*i+1]=b[col*k+r+1];
 });
}
static sycl::event xform(sycl::queue&q,int rows,int k,const bf*in,bf*packed){
 if(rows<1||rows%64||k%64)throw std::runtime_error("S787 input dimensions");
 return q.parallel_for<Input>(sycl::range<1>(size_t(rows)*(k/64)),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL{
    const int i=it[0],r=i/(k/64),chunk=i%(k/64);
    auto a=e::block_load<bf,64>(in+i*64);
    auto *p=packed+(r/64)*(64*k)+chunk*4096+r%64*16;
#pragma unroll
    for(int j=0;j<4;j++)e::block_store<bf,16>(p+j*1024,a.select<16,1>(j*16));
 });
}
template<int M,int N,int W,bool Wide,int U,bool XY>class Tile;
template<int M,int N,int W,bool Wide,int U,bool XY>
sycl::event run(sycl::queue&q,int m,int n,int k,const bf*a,const bf*b,float*out,int ld){
 static_assert((M==16||M==32)&&(N==8||N==16||N==32)&&(M*N<=512));
 constexpr int L=64/M,WG=L*W,RM=M/8,RN=N/8,GC=N*W,AN=Wide?64:128;
 static_assert(W%2==0 && GC%16==0 && WG>=4);
 if((k!=2048&&k!=8192)||m<1||m%64||n<16||n%16||ld<n||ld%16)throw std::runtime_error("S787 shape");
 const int gm=m/64,gn=(n+GC-1)/GC,splits=k/2048;
 return q.parallel_for<Tile<M,N,W,Wide,U,XY>>(sycl::nd_range<1>(size_t(gm*gn*splits)*WG,WG),
   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
     const int g=it.get_group(0),li=it.get_local_linear_id(),tile=g%(gm*gn),s=g/(gm*gn);
     const int row=(XY?tile/gn:tile%gm)*64+(li/W)*M;
     const int col=(XY?tile%gn:tile/gm)*GC+(li%W)*N;
     // All lanes, including both partners in a paired tile, stay active for every DPAS.
     const bf*ap=a+(row/64)*64*k+(s*128)*1024+(row%64)*16+(Wide?(li&1)*64:0);
     const bf*bp[RN];
#pragma unroll
     for(int j=0;j<RN;j++){
        int c=col+j*8;c=c>=n?n-8:c;
        bp[j]=b+(c/16)*(k*16)+s*128*256+(c%16/8)*128;
     }
     e::simd<float,64> acc[RM*RN];
#pragma unroll
     for(int z=0;z<RM*RN;z++)acc[z]=0.f;
#pragma unroll U
     for(int i=0;i<128;i++){
       e::simd<bf,AN> aa[RM];
       e::simd<bf,128> bb[RN];
#pragma unroll
       for(int h=0;h<RM;h++)aa[h]=e::block_load<bf,AN>(ap+i*1024+h*128);
#pragma unroll
       for(int j=0;j<RN;j++)bb[j]=e::block_load<bf,128>(bp[j]+i*256);
#pragma unroll
       for(int j=0;j<RN;j++){
#pragma unroll
         for(int h=0;h<RM;h++){
           if constexpr(Wide)acc[j*RM+h]=mx::dpasw<8,8,float,bf,bf>(acc[j*RM+h],bb[j],aa[h]);
           else acc[j*RM+h]=mx::dpas<8,8,float,float,bf,bf>(acc[j*RM+h],bb[j],aa[h]);
         }
       }
     }
#pragma unroll
     for(int j=0;j<RN;j++){
       int c=col+j*8;
       if(c<n){
#pragma unroll
         for(int r=0;r<M;r++){
           e::simd<float,8> v=acc[j*RM+r/8].template select<8,1>((r%8)*8);
           e::block_store<float,8>(out+((s*m+row+r)*ld+c),v);
         }
       }
     }
   });
}
}
