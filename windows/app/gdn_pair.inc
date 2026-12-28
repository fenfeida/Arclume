// Eight activation rows. Two adjacent instructions act on different
// weight tiles with identical split-K. W uses DG2 pair sharing. The other
// variants control for the workgroup and input layout changes.
namespace gp842 {
namespace e=sycl::ext::intel::esimd;
namespace mx=e::xmx;
template<int G,int Strip,int U,int W,int L,int Perm>class In842;
template<int G,int Strip,int U,int W,int L,int Perm>
sycl::event input(sycl::queue& q,const bf16*x,const DenseWeights&w,float*out,const int8_t* b){
 constexpr int K=2048,N=6144,KS=4,B=32,J=128,S=128;
 static_assert(G>=2&&G<=16&&G%2==0&&N%(G*8)==0);
 static_assert(Strip==1||Strip==2||Strip==4);
 static_assert(W>=0&&W<=3&&L>=0&&L<=3);
 static_assert(Perm>=0&&Perm<=2);
 if(w.n!=N || w.k!=K || !w.scale || !b || !x || !out || !q.is_in_order())
    throw std::invalid_argument("GDN paired projection shape");
 const float* sc=w.scale;
 return q.parallel_for<In842<G,Strip,U,W,L,Perm>>(sycl::nd_range<1>(size_t(N/8)*KS,KS*G),
   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
   e::slm_init<KS*256*G>();
   const int lid=it.get_local_id(0),group=it.get_group(0),side=lid&1;
   const int col=Perm==0?lid/(2*KS)*2+side:Perm==1?lid%G:(lid/KS)%G;
   static_assert(Perm!=2||W==0,"paired threads must agree on split K");
   const int part=Perm==0?lid/2%KS:Perm==1?lid/G:lid%KS;
   const int tile=group*G+col,base=tile/B*B*(8*K)+(tile%B*KS+part)*J;
   const unsigned off=col*KS*256u;
   e::simd<float,64> acc(0.f);
   #pragma unroll U
   for(int at=0;at<K/(16*KS);at+=Strip){
     e::simd<int8_t,S*Strip> words;
     #pragma unroll
     for(int h=0;h<Strip;h++){
       const int8_t* src=b+base+(at+h)*B*KS*J;
       if constexpr(L==0)words.template select<S,1>(S*h)=e::block_load<int8_t,S>(src);
       else {
         constexpr auto l1=L==2?e::cache_hint::streaming:e::cache_hint::uncached;
         constexpr auto l2=L==3?e::cache_hint::cached:e::cache_hint::uncached;
         constexpr auto mode=e::properties{e::cache_hint_L1<l1>,e::cache_hint_L2<l2>,e::alignment<64>};
         words.template select<S,1>(S*h)=e::block_load<int8_t,S>(src,mode);
       }
     }
     e::simd<bf16,16*Strip*(W==0?8:4)> a;
     #pragma unroll
     for(int r=0;r<(W==0?8:4);r++){
       int row=W==2?(r/2*4+side*2+r%2):W?side*4+r:r;
       a.template select<16*Strip,1>(r*16*Strip)=
          e::block_load<bf16,16*Strip>(x+row*K+part*(K/KS)+at*16);
     }
     #pragma unroll
     for(int h=0;h<Strip;h++){
       const e::simd<int8_t,128> i8=words.template select<128,1>(S*h);
       e::simd<float,128> f=i8;
       e::simd<uint16_t,128> top=f.bit_cast_view<uint16_t>().select<128,2>(1);
       e::simd<bf16,128> wt=top.bit_cast_view<bf16>();
       e::simd<bf16,16*(W==0?8:4)> av;
       #pragma unroll
       for(int r=0;r<(W==0?8:4);r++)
          av.template select<16,1>(16*r)=a.template select<16,1>(16*Strip*r+16*h);
       if constexpr(W==2){
         #pragma unroll
         for(int m=0;m<2;m++){
           e::simd<float,32> partial=acc.select<32,1>(m*32);
           e::simd<bf16,32> activation=av.template select<32,1>(m*32);
           acc.select<32,1>(m*32)=mx::dpasw<8,4,float,bf16,bf16>(partial,wt,activation);
         }
       }else if constexpr(W==1)acc=mx::dpasw<8,8,float,bf16,bf16>(acc,wt,av);
       else if constexpr(W==3){
         // Every first dot follows the same 2 x 4-row shape as the reference.
         if(h==0){
           #pragma unroll
           for(int m=0;m<2;++m){
             e::simd<float,32> partial=acc.select<32,1>(m*32);
             e::simd<bf16,64> activation;
             #pragma unroll
             for(int r=0;r<4;++r)
                activation.select<16,1>(16*r)=e::block_load<bf16,16>(x+(4*m+r)*K+part*(K/KS)+at*16);
             acc.select<32,1>(m*32)=mx::dpas<8,4,float,float,bf16,bf16>(partial,wt,activation);
           }
         }else acc=mx::dpasw<8,8,float,bf16,bf16>(acc,wt,av);
       }else{
         if(h==0){
           #pragma unroll
           for(int m=0;m<2;++m){
             e::simd<float,32> partial=acc.select<32,1>(m*32);
             e::simd<bf16,64> activation=av.template select<64,1>(64*m);
             acc.select<32,1>(m*32)=mx::dpas<8,4,float,float,bf16,bf16>(partial,wt,activation);
           }
         }else acc=mx::dpas<8,8,float,float,bf16,bf16>(acc,wt,av);
       }
     }
   }
   e::slm_block_store<float,64>(off+part*256u,acc);
   e::barrier();
   auto scale=e::block_load<float,8>(sc+tile*8);
   #pragma unroll
   for(int rr=part;rr<8;rr+=KS){
     e::simd<float,8> sum(0.f);
     #pragma unroll
     for(int p=0;p<KS;p++)sum+=e::slm_block_load<float,8>(off+p*256u+rr*32u);
     sum*=scale;
     e::block_store<float,8>(out+rr*N+tile*8,sum);
   }
 });
}
}
