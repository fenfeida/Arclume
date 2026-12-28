// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S342 separate post-scale pass for the i8 GEMM. Input layout is the same as
// in S240. The exact expression is float(sum) * (column_scale * row_scale).
template<bool B16,int T,int M,int Policy>class Scale342;
template<bool B16,int T,int M,int Policy=0>
static sycl::event us342(sycl::queue &q,int m,int n,const int32_t *z,const float *row,const float*col,const PfOut &o) {
  float *f=o.f32;bf16 *b=o.b16;
  const int ld=o.ld?o.ld:n;
  if(n%T || m<=0 || ld<n || (B16?!b:!f))throw std::invalid_argument("S342 shape");
  return q.parallel_for<Scale342<B16,T,M,Policy>>(sycl::range<2>(size_t((m+M-1)/M),size_t(n/T)),[=](sycl::id<2> it) SYCL_ESIMD_KERNEL{
    const uint32_t r0=it[0]*M,c=it[1]*T;
    const auto w=es::block_load<float,T>(col+c);
    constexpr auto st=es::properties{es::cache_hint_L1<es::cache_hint::streaming>,es::cache_hint_L2<es::cache_hint::cached>,es::alignment<4>};
    constexpr auto wt=es::properties{es::cache_hint_L1<es::cache_hint::streaming>,es::cache_hint_L2<es::cache_hint::write_back>,es::alignment<4>};
#pragma unroll
    for(int k=0;k<M;k++){
      const uint32_t r=r0+k;
      if constexpr(M>1)if(r>=m)continue;
      es::simd<int32_t,T> acc;
      if constexpr(Policy&1)acc=es::block_load<int32_t,T>(z+r*n+c,st);
      else acc=es::block_load<int32_t,T>(z+r*n+c);
      const es::simd<float,T> scale=w*row[r];
      es::simd<float,T> val=es::simd<float,T>(acc)*scale;
      if constexpr(B16) {
        if constexpr(Policy&2) es::block_store<bf16,T>(b+r*ld+c,es::simd<bf16,T>(val),wt);
        else es::block_store<bf16,T>(b+r*ld+c,es::simd<bf16,T>(val));
      }else{
        if constexpr(Policy&2) es::block_store<float,T>(f+r*ld+c,val,wt);
        else es::block_store<float,T>(f+r*ld+c,val);
      }
    }
  });
}
