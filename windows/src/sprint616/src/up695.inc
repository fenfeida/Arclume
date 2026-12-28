// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// HC up 256 -> 4 x 2048. Ordered 16-wide products and mandatory BF16 gate rounding.
// Each ESIMD item combines four streams for one group of 8 output columns.
namespace xenithium::kernels::up695 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
using bf=sycl::ext::oneapi::bfloat16;
class PackA695;
template<int M,bool Wide,int Store,int Unroll> class Tile695;
static sycl::event transform(sycl::queue&q,int m,const bf*in,bf*out) {
 return q.parallel_for<PackA695>(sycl::range<1>(size_t(m)*4),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL{
  const int i=it[0],r=i/4;
  auto a=e::block_load<bf,64>(in+i*64);
  bf *p=out+(r/8)*2048+(i%4)*512+(r%8)*16;
#pragma unroll
  for(int j=0;j<4;j++)e::block_store<bf,16>(p+j*128,a.select<16,1>(j*16));
 });
}
// Store=0 full fuse, Store=1 staged BF16 gates to reuse reference sigmoid.
template<int M,bool Wide,int Store,int Unroll>
sycl::event apply(sycl::queue&q,int m,const bf*A,const bf*B,const float*sc,const bf*X,bf*dst) {
 constexpr int R=M/8, Y=4, W=4, H=2048, K=256, N=H*4, AN=Wide?64:128;
 static_assert(M==8||M==16);
 if(m<1||m%(Y*M))throw std::invalid_argument("S695 rows");
 return q.parallel_for<Tile695<M,Wide,Store,Unroll>>(sycl::nd_range<1>(size_t(m/M)*(H/8),Y*W),
 [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
  const int g=it.get_group(0), li=it.get_local_id(0);
  const int r0=(g/(H/8/W)*Y+li/W)*M;
  const int col=(g%(H/8/W))*W+li%W;
  const bf *a=A+r0*K+(Wide?(li&1)*64:0);
  const bf *b=B+col*(4*8*K);
  e::simd<float,64> acc[4*R];
#pragma unroll
  for(int j=0;j<4*R;j++)acc[j]=0.f;
#pragma unroll Unroll
  for(int p=0;p<16;p++){
    e::simd<bf,AN> av[R];
    e::simd<bf,128> bv[4];
#pragma unroll
    for(int i=0;i<R;i++)av[i]=e::block_load<bf,AN>(a+i*2048+p*128);
#pragma unroll
    for(int j=0;j<4;j++)bv[j]=e::block_load<bf,128>(b+p*512+j*128);
#pragma unroll
    for(int j=0;j<4;j++){
#pragma unroll
     for(int i=0;i<R;i++) {
      if constexpr(Wide)acc[j*R+i]=mx::dpasw<8,8,float,bf,bf>(acc[j*R+i],bv[j],av[i]);
      else acc[j*R+i]=mx::dpas<8,8,float,float,bf,bf>(acc[j*R+i],bv[j],av[i]);
     }
    }
  }
  e::simd<float,8> scale[4];
#pragma unroll
  for(int j=0;j<4;j++)scale[j]=e::block_load<float,8>(sc+j*H+col*8);
#pragma unroll
  for(int r=0;r<M;r++){
    e::simd<float,8> s(0.f);
#pragma unroll
    for(int j=0;j<4;j++){
      const int off=(r0+r)*N+j*H+col*8;
      e::simd<bf,8> bfGate=acc[j*R+r/8].template select<8,1>(r%8*8)*scale[j];
      if constexpr(Store==1)e::block_store<bf,8>(dst+off,bfGate);
      else{
       const e::simd<float,8> gf=bfGate;
       const e::simd<float,8> v=e::block_load<bf,8>(X+off);
       const auto g=e::inv(e::simd<float,8>(1.f)+e::exp(-gf));
       s=g*v+s;
      }
    }
    if constexpr(Store==0)e::block_store<bf,8>(dst+(r0+r)*H+col*8,e::simd<bf,8>(s*.25f));
  }
 });
}
}
