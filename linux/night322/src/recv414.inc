// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Isolated, already-published host records. Keep the same 256 independent
// epoch entries, escape handling, time limit and exact BF16 intermediate.
struct Args414 {
  const float *a;
  const bf16 *buf;
  bf16 *block;
  uint32_t *rx,*epoch,*error;
  uint64_t limit;
  bf16 *res;
  const float *inj;
  int ld;
  const bf16 *norm;
  float eps;
  bf16 *xn;
};
template<bool FLOAT>
inline esimd::simd<bf16,64> load414(const Args414 &a,int i) SYCL_ESIMD_FUNCTION {
  const uint32_t t=a.epoch[i];
  const int at=i*64;
  const auto got=v179::take<32>(a.rx+(t&1u)*v179::S+at,(t&2u)<<30,a.error,a.limit);
  esimd::simd<bf16,64> w;
  if constexpr(FLOAT)w=esimd::block_load<float,64>(a.a+at);
  else w=esimd::block_load<bf16,64>(a.buf+at);
  const auto other=mail::unpack_bf16<64>(got);
  const esimd::simd<bf16,64> v=esimd::simd<float,64>(w)+other;
  esimd::block_store<bf16,64>(a.block+at,v);
  a.epoch[i]=t+1;
  return v;
}
template<bool FLOAT,int MODE>class Rx414;
template<bool FLOAT,int MODE>
static sycl::event run414(sycl::queue&q,Args414 a){
  constexpr int H=2048,R=8,S=4,PER=256, G=MODE==3?16:32;
  return q.parallel_for<Rx414<FLOAT,MODE>>(sycl::nd_range<2>({R,G},{1,G}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
    esimd::slm_init<H*2+128>();
    const int r=it.get_group(0),lid=it.get_local_id(1);
#pragma unroll
    for(int j=0;j<32/G;j++){
      const int l=lid+G*j;
      auto z=load414<FLOAT>(a,r*32+l);
      esimd::slm_block_store<bf16,64>(l*128u,z);
    }
    esimd::barrier();
#pragma unroll
    for(int j=0;j<32/G;j++){
      const int l=lid+G*j, st=(MODE==2)?l%4:l/8, p=(MODE==2)?l/4:l%8;
      const size_t base=(size_t(r)*S+st)*H+p*PER;
      const float m=combine_scale(a.inj+size_t(r)*a.ld,256,st,S);
      auto fn=[&](int c) SYCL_ESIMD_FUNCTION{
        return esimd::simd<float,64>(esimd::slm_block_load<bf16,64>((p*PER+c*64)*2u));
      };
      norm_part<true,PER>(a.res,base,fn,m,a.norm+st*H,4096u+st*32u,p,H,a.eps,a.xn);
    }
  });
}
