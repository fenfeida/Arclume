// The token offsets within the fixed 4096-element chunk fit in 12 bits.
// The maximum legal high word is 0xff80 (+inf after BF16 rounding).
// The all-ones sentinel dominates every finite input's converted key.
template<int WG,int V,int SG,bool Flat> class PickLocal842;
template<int WG,int V,int SG,bool Flat>
sycl::event pick_local842(sycl::queue&q,const float *logits,int ld,int rows,int n,
                          int col_base,uint64_t *keys){
  static_assert(kPickChunk==4096 && WG%SG==0 && kPickChunk%(WG*V)==0);
  const int chunks=(n+kPickChunk-1)/kPickChunk;
  if(n%V || ld<n || rows<=0 || n<=0 || col_base<0)
      throw std::logic_error("S842 target selection shape");
  return q.parallel_for<PickLocal842<WG,V,SG,Flat>>(
      sycl::nd_range<1>(size_t(rows)*chunks*WG,WG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]]{
    const int i=int(it.get_group(0)),lane=int(it.get_local_id(0));
    const int r=i/chunks,c0=(i%chunks)*kPickChunk;
    const float *p=logits+size_t(r)*ld+c0;
    const int live=sycl::min(kPickChunk,n-c0);
    uint32_t best=0;
    for(int j=lane*V;j<live;j+=WG*V){
#pragma unroll
      for(int v=0;v<V;v++){
        const float x=p[j+v];
        const auto bits=sycl::bit_cast<uint32_t>(x);
        const bool invalid=(bits&0x7fffffffu)>=0x7f800000u;
        auto b=sycl::bit_cast<uint16_t>(head_bf16(x));
        uint32_t score;
        if constexpr(Flat){
          // NaN and infinity *inputs* are handled before selecting the winner.
          const uint32_t normal=(b&0x7fffu)?uint32_t(b):0u;
          score=normal^((normal&0x8000u)?0xffffu:0x8000u);
        }else score=ordered_bf16(b);
        const uint32_t code=invalid?0xffffffffu:(score<<16)|(0xffffu-uint32_t(j+v));
        best=sycl::max(best,code);
      }
    }
    best=sycl::reduce_over_group(it.get_group(),best,sycl::maximum<uint32_t>());
    if(!lane){
      const uint32_t id=uint32_t(col_base+c0)+(0xffffu-(best&0xffffu));
      keys[i]=(best==0xffffffffu)?0x1000000000001ull:
        (uint64_t(best>>16)<<32)|(0xfffffffeu-id);
    }
  });
}
