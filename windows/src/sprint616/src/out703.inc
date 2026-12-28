// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// 8x2048 by 2048x2048, 16 independent partials, in-order FP32 reduction.
// Packed activation is a candidate direct epilogue address of the GDN producer.
namespace xenithium::kernels::b703 {
using bf=sycl::ext::oneapi::bfloat16;
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
template<int G,bool Pre,bool Pair,int L,bool Flip,bool Trans>class Part703;
template<int G,bool Pre,bool Pair,int L,bool Flip,bool Trans>
sycl::event out703(sycl::queue&q,const bf*x,const int8_t *b,const float*scale,float*y){
 static_assert((G==1||G==2||G==4)&&(!Pair||G>1)&&(L==1||L==2||L==4));
 return q.parallel_for<Part703<G,Pre,Pair,L,Flip,Trans>>(sycl::nd_range<1>(4096,G*16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
   e::slm_init<4096*G>();
   const int lid=it.get_local_id(0),p=lid/G,t=lid%G;
   const int col=(Flip?t*(256/G)+it.get_group(0):it.get_group(0)*G+t);
   const int odd=Pair?t%2:0;
   const int8_t *wp=b+col*16384+p*1024;
   const auto sc=e::block_load<float,8>(scale+col*8);
   constexpr int R=Pair?4:8,Size=R*16;
   e::simd<float,64> acc(0.f);
#pragma unroll
   for(int a=0;a<8;a+=L){
     e::simd<int8_t,128*L> bytes=e::block_load<int8_t,128*L>(wp+a*128);
     e::simd<bf,Size*L> av;
     if constexpr(!Pre){
#pragma unroll
       for(int r=0;r<R;r++) {
         auto v=e::block_load<bf,16*L>(x+(r+odd*R)*2048+p*128+a*16);
#pragma unroll
         for(int j=0;j<L;j++)
           av.template select<16,1>(j*Size+r*16)=v.template select<16,1>(j*16);
       }
     }else{
       if constexpr(!Pair)av=e::block_load<bf,128*L>(x+p*1024+a*128);
       else{
#pragma unroll
         for(int j=0;j<L;j++)av.template select<64,1>(j*64)=e::block_load<bf,64>(x+p*1024+(a+j)*128+odd*64);
       }
     }
#pragma unroll
     for(int j=0;j<L;j++){
       e::simd<int8_t,128> raw=bytes.template select<128,1>(j*128);
       e::simd<float,128> fp=raw;
       e::simd<uint16_t,128> hi=fp.bit_cast_view<uint16_t>().select<128,2>(1);
       e::simd<bf,128> bv=hi.bit_cast_view<bf>();
       e::simd<bf,Size> act=av.template select<Size,1>(j*Size);
       if((a+j)%4==0){
#pragma unroll
         for(int h=0;h<2;h++){
           e::simd<float,32> z=acc.select<32,1>(h*32);
           e::simd<bf,64> sr;
           if constexpr(!Pair)sr=act.template select<64,1>(h*64);
           else if constexpr(Pre)sr=e::block_load<bf,64>(x+p*1024+(a+j)*128+h*64);
           else{
#pragma unroll
             for(int r=0;r<4;r++)sr.select<16,1>(r*16)=e::block_load<bf,16>(x+(h*4+r)*2048+p*128+(a+j)*16);
           }
           acc.select<32,1>(h*32)=mx::dpas<8,4,float,float,bf,bf>(z,bv,sr);
         }
       }else if constexpr(Pair)acc=mx::dpasw<8,8,float,bf,bf>(acc,bv,act);
       else acc=mx::dpas<8,8,float,float,bf,bf>(acc,bv,act);
     }
   }
   constexpr int n=2048;
   unsigned base=t*4096u;
   if constexpr(Trans){
#pragma unroll
     for(int j=0;j<8;j++)
       e::slm_block_store<float,8>(base+j*512u+p*32u,acc.select<8,1>(j*8).read());
   }else e::slm_block_store<float,64>(base+p*256u,acc);
   e::barrier();
   if(p<8){
     e::simd<float,8> s(0.f);
#pragma unroll
     for(int k=0;k<16;k++)s+=e::slm_block_load<float,8>(base+(Trans?p*512u+k*32u:k*256u+p*32u));
     e::block_store<float,8>(y+p*n+col*8,e::simd<float,8>(s*sc));
   }
 });
}
}
