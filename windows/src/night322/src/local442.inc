// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Only the card's local FP32 partial. No communication, host storage or barriers.
// The original insertion sort is stable. Appending the original index to the
// key also preserves ties, even when the same expert appears twice.
template<int STEP,int STRIDE>
inline esimd::simd<int,8> swap442(esimd::simd<int,8> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t,8> lane(0,1);
  esimd::simd<uint16_t,8> oth=lane^uint16_t(STRIDE);
  auto peer=v.iselect(oth);
  auto choose=((lane&STEP)==0)^((lane&STRIDE)==0);
  v.merge(peer,(peer<v)^choose);
  return v;
}
template<int WHICH>
inline esimd::simd<uint16_t,8> order442(esimd::simd<int,8> keys) SYCL_ESIMD_FUNCTION {
  using I=esimd::simd<int,8>;using V=esimd::simd<uint16_t,8>;
  I orig(0,1);
  keys=keys*8+orig;
  if constexpr(WHICH==0){
    keys=swap442<2,1>(keys);
    keys=swap442<4,2>(keys);keys=swap442<4,1>(keys);
    keys=swap442<8,4>(keys);keys=swap442<8,2>(keys);keys=swap442<8,1>(keys);
    V pos=keys&7;
    return pos;
  }else if constexpr(WHICH==1){
    I rank(0);
#pragma unroll
    for(int i=0;i<8;i++){
      I delta(0);delta.merge(I(1),keys>int(keys[i]));
      rank+=delta;
    }
    V pos(0);
#pragma unroll
    for(int i=0;i<8;i++)pos.merge(V(uint16_t(i)),orig==int(rank[i]));
    return pos;
  }else{
    int z[8];
#pragma unroll
    for(int i=0;i<8;i++)z[i]=keys[i];
    {int lo=z[0],hi=z[2]; bool lt=lo<hi; z[0]=lt?lo:hi;z[2]=lt?hi:lo;}
    {int lo=z[1],hi=z[3]; bool lt=lo<hi; z[1]=lt?lo:hi;z[3]=lt?hi:lo;}
    {int lo=z[4],hi=z[6]; bool lt=lo<hi; z[4]=lt?lo:hi;z[6]=lt?hi:lo;}
    {int lo=z[5],hi=z[7]; bool lt=lo<hi; z[5]=lt?lo:hi;z[7]=lt?hi:lo;}
    {int lo=z[0],hi=z[4]; bool lt=lo<hi; z[0]=lt?lo:hi;z[4]=lt?hi:lo;}
    {int lo=z[1],hi=z[5]; bool lt=lo<hi; z[1]=lt?lo:hi;z[5]=lt?hi:lo;}
    {int lo=z[2],hi=z[6]; bool lt=lo<hi; z[2]=lt?lo:hi;z[6]=lt?hi:lo;}
    {int lo=z[3],hi=z[7]; bool lt=lo<hi; z[3]=lt?lo:hi;z[7]=lt?hi:lo;}
    {int lo=z[0],hi=z[1]; bool lt=lo<hi; z[0]=lt?lo:hi;z[1]=lt?hi:lo;}
    {int lo=z[2],hi=z[3]; bool lt=lo<hi; z[2]=lt?lo:hi;z[3]=lt?hi:lo;}
    {int lo=z[4],hi=z[5]; bool lt=lo<hi; z[4]=lt?lo:hi;z[5]=lt?hi:lo;}
    {int lo=z[6],hi=z[7]; bool lt=lo<hi; z[6]=lt?lo:hi;z[7]=lt?hi:lo;}
    {int lo=z[2],hi=z[4]; bool lt=lo<hi; z[2]=lt?lo:hi;z[4]=lt?hi:lo;}
    {int lo=z[3],hi=z[5]; bool lt=lo<hi; z[3]=lt?lo:hi;z[5]=lt?hi:lo;}
    {int lo=z[1],hi=z[4]; bool lt=lo<hi; z[1]=lt?lo:hi;z[4]=lt?hi:lo;}
    {int lo=z[3],hi=z[6]; bool lt=lo<hi; z[3]=lt?lo:hi;z[6]=lt?hi:lo;}
    {int lo=z[1],hi=z[2]; bool lt=lo<hi; z[1]=lt?lo:hi;z[2]=lt?hi:lo;}
    {int lo=z[3],hi=z[4]; bool lt=lo<hi; z[3]=lt?lo:hi;z[4]=lt?hi:lo;}
    {int lo=z[5],hi=z[6]; bool lt=lo<hi; z[5]=lt?lo:hi;z[6]=lt?hi:lo;}
    V pos;
#pragma unroll
    for(int i=0;i<8;i++)pos[i]=uint16_t(z[i]&7);
    return pos;
  }
}
template<int WIDTH,int WG,int ORDER,int GROUP> class Local442;
template<int WIDTH,int WG,int ORDER,int GROUP>
sycl::event local442(sycl::queue&q,int base,int rows,const MoeRowsScratch&sc,float seed){
  constexpr int H=2048, chunks=H/WIDTH;
  static_assert(H%WIDTH==0 && chunks%WG==0 && 8%GROUP==0);
  auto*ids=sc.ids; auto*slot=sc.slot;auto*topw=sc.topw;
  const bf16 *y=sc.y;float*part=sc.part;
  return q.parallel_for<Local442<WIDTH,WG,ORDER,GROUP>>(sycl::nd_range<1>(size_t(rows)*chunks,WG),
  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    const int id=int(it.get_global_id(0)),r=base+id/chunks,col=(id%chunks)*WIDTH;
    const auto keys=esimd::block_load<int,8>(ids+r*8);
    auto locs=esimd::block_load<int,8>(slot+r*8);
    auto weights=esimd::block_load<float,8>(topw+r*8);
    const auto p=order442<ORDER>(keys);
    auto offset=locs.iselect(p);
    auto fac=weights.iselect(p);
    esimd::simd<float,WIDTH> sum(seed);
#pragma unroll
    for(int j=0;j<8;j+=GROUP){
      esimd::simd<bf16,WIDTH> v[GROUP];
#pragma unroll
      for(int l=0;l<GROUP;l++)
        v[l]=esimd::block_load<bf16,WIDTH>(y+size_t(int(offset[j+l]))*H+col);
#pragma unroll
      for(int l=0;l<GROUP;l++){
        const esimd::simd<float,WIDTH> f=v[l];
        sum=f*float(fac[j+l])+sum;
      }
    }
    sum.copy_to(part+size_t(r)*H+col);
  });
}
