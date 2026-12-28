// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// One quantization result per real row. Canonical q and scale remain available.
// In-order kernel output also fills the exact native K-major tiles of dense714.
namespace xenithium::kernels::dg2pf {
using bf16=sycl::ext::oneapi::bfloat16;
template<int K,bool Contiguous>class Quant717;
template<int K,bool Contiguous>
static sycl::event quant717(sycl::queue &q,int rows,int padded,const bf16 *a,int lda,int8_t *canonical,float *scl,int8_t *panel,float *pads) {
 static_assert(K==512||K==2048);
 constexpr int C=K/512, D=32*C;
 return q.parallel_for<Quant717<K,Contiguous>>(sycl::nd_range<1>(size_t(padded)*16,16),
 [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
   es::slm_init<64>();
   const int i=int(it.get_local_id(0)), r=int(it.get_group(0)), read=r<rows?r:rows-1;
   const auto *x=a+size_t(read)*lda;
   es::simd<float,D> v;
   if constexpr(Contiguous){
      v=es::block_load<bf16,D>(x+i*D);
   }else{
#pragma unroll
      for(int j=0;j<C;j++)v.template select<32,1>(j*32)=es::block_load<bf16,32>(x+(i+16*j)*32);
   }
   es::slm_scalar_store<float>(i*4u,es::hmax<float>(es::abs(v)));
   es::barrier();
   float amax=es::hmax<float>(es::slm_block_load<float,16>(0));
   es::simd<int8_t,D> w(0);
   if(amax>0.f){
     const float inv=es::div_ieee(127.f,amax);
     auto t=es::rnde<float,D>(v*inv);
     w=es::simd<int8_t,D>(es::max(es::min(t,127.f),-127.f));
   }
   if constexpr(Contiguous){
      if(r<rows)es::block_store<int8_t,D>(canonical+r*K+i*D,w);
   }
   int8_t *dst=panel+(r/64)*(64*K)+(r%64)*32;
#pragma unroll
   for(int j=0;j<C;j++){
     const int chunk=Contiguous?i*C+j:i+16*j;
     auto part=w.template select<32,1>(j*32);
     if constexpr(!Contiguous)if(r<rows)es::block_store<int8_t,32>(canonical+r*K+chunk*32,part);
     es::block_store<int8_t,32>(dst+chunk*2048,part);
   }
   if(i==0){
     const float s=amax>0.f?es::div_ieee(amax,127.f):0.f;
     if(r<rows)scl[r]=s;
     if(padded!=rows)pads[r]=s;
   }
 });
}
template<int K,int M,int N,bool Strip,bool Tail>
static sycl::event run717(sycl::queue &q,int m,int n,const bf16 *a,int lda,int8_t *ai,float *sc,const int8_t*b,const float*cs,int8_t*scratch,float*dst){
 constexpr int L=M*4;
 const int padded=((m+L-1)/L)*L;
 if(m<1||m>2560||n>10240||(!Tail&&m!=padded)||lda<K)throw std::invalid_argument("run717 shape");
 float *tmp=reinterpret_cast<float*>(scratch+size_t(padded)*K);
 quant717<K,true>(q,m,padded,a,lda,ai,sc,scratch,tmp);
 return dense714<K,M,N,true,1,Strip,Tail>(q,m,padded,n,K,scratch,b,Tail?tmp:sc,cs,dst);
}
template<int K,int M,int N,bool Strip>
static sycl::event auto717(sycl::queue &q,int m,int n,const bf16 *a,int lda,bool ready,int8_t *ai,float*sc,const int8_t*b,const float*cs,int8_t*scratch,float*dst){
 if(ready)return auto714<K,M,N,Strip>(q,m,n,ai,b,sc,cs,scratch,dst);
 if(m%(M*4))return run717<K,M,N,Strip,true>(q,m,n,a,lda,ai,sc,b,cs,scratch,dst);
 return run717<K,M,N,Strip,false>(q,m,n,a,lda,ai,sc,b,cs,scratch,dst);
}
}
