// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// The packet has already been fully produced. Each workgroup owns one row
// and shares its combined block across four residual streams in local memory.
template<bool ADD,int WIDTH,bool DIRECT>class Fuse409;
struct Inputs {
  int rows;
  const float* part;
  const int8_t* packet;
  bf16* dst;
  const float* extra;
  const float* extra_scale;
  bf16* res;
  const float* inj;
  int ld;
  const bf16* norm;
  float eps;
  bf16* xn;
};
template<bool ADD,int WIDTH,bool DIRECT=false>
static sycl::event fuse(sycl::queue&q,Inputs a){
  constexpr int H=2048,S=4, R=H/WIDTH,K=WIDTH/64,SL=H*2,SS=SL+128;
  static_assert(WIDTH==256 || WIDTH==128 || WIDTH==64);
  static_assert(!DIRECT || WIDTH==256);
  constexpr auto uc=esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,esimd::cache_hint_L2<esimd::cache_hint::uncached>,esimd::alignment<16>};
  return q.parallel_for<Fuse409<ADD,WIDTH,DIRECT>>(sycl::nd_range<2>({size_t(a.rows),32},{1,32}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
    esimd::slm_init<SS+128>();
    const int row=it.get_group(0),lid=it.get_local_id(1);
    const int st=lid/8,p=lid%8;
    const int off=row*H+lid*WIDTH;
    const auto *scale=reinterpret_cast<const float*>(a.packet+size_t(a.rows)*H)+row*32;
    esimd::simd<int8_t,WIDTH> codes;
    if(lid<R)codes=split::peer_load<true,int8_t,WIDTH>(a.packet+off);
    if constexpr(!DIRECT){
      if(lid==0)esimd::slm_block_store<float,32>(SL,esimd::block_load<float,32>(scale,uc));
      esimd::barrier();
    }
    if(lid<R){
      esimd::simd<float,K> sc;
      if constexpr(DIRECT)sc=esimd::block_load<float,4>(scale+lid*4,uc);
      else if constexpr(K==4)sc=esimd::slm_block_load<float,K>(SL+lid*K*4u);
      else sc=esimd::slm_block_load<float,K>(SL+lid*K*4u,esimd::properties{esimd::alignment<4>});
      esimd::simd<float,64> item[K];
#pragma unroll
      for(int j=0;j<K;j++)item[j]=esimd::block_load<float,64>(a.part+off+j*64);
#pragma unroll
      for(int j=0;j<K;j++){
        const int pos=off+j*64;
        const esimd::simd<bf16,64> mine=item[j];
        const esimd::simd<int8_t,64> qi=codes.template select<64,1>(j*64);
        const esimd::simd<bf16,64> peer=esimd::simd<float,64>(qi)*float(sc[j]);
        esimd::simd<float,64> v=esimd::simd<float,64>(mine)+esimd::simd<float,64>(peer);
        if constexpr(ADD)v=esimd::block_load<float,64>(a.extra+pos)*a.extra_scale[row]+v;
        const esimd::simd<bf16,64> value=v;
        esimd::slm_block_store<bf16,64>((lid*WIDTH+j*64)*2u,value);
        esimd::block_store<bf16,64>(a.dst+pos,value);
      }
    }
    esimd::barrier();
    const size_t base=(size_t(row)*S+st)*H+p*256;
    const float m=combine_scale(a.inj+size_t(row)*a.ld,256,st,S);
    auto chunk=[&](int j) SYCL_ESIMD_FUNCTION {
      return esimd::simd<float,64>(esimd::slm_block_load<bf16,64>((p*256+j*64)*2u));
    };
    norm_part<true,256>(a.res,base,chunk,m,a.norm+st*H,SS+st*32u,p,H,a.eps,a.xn);
  });
}
