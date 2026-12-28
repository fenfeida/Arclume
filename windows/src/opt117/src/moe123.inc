// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
class RefGate123;
sycl::event arc_gate8(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const auto rt=sc.route;
  bf16 *h=sc.h;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_gu.w);
  const auto ss=w.shared_gu.scale;
  return q.parallel_for<RefGate123>(sycl::nd_range<2>({65,256},{1,16}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<8192>();
    const int u=slot_of_group(int(it.get_group(0)),64);
    const int j=it.get_group(1),lid=it.get_local_id(1),proj=lid/8,part=lid%8;
    const bool shared=u==64;
    const int tile=j+(shared?rt->shared_lo:0);
    const uint32_t mask=shared?255:rt->mask[u];
    if(!shared && u>=rt->count)return;
    if(!shared && __builtin_popcount(mask)<=2) {
      const auto pk=pack_rows<2>(mask);
      const uint8_t *ptr=rt->blob[u];
      if(!ptr || !pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
      esimd::simd<float,16> acc0(0.f),acc1(0.f);
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++){
        const uint8_t *src=ptr+layout.gu_codes+(g*32+ti)*1024;
        const auto bytes=wload_block(src);
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto a0=esimd::block_load<bf16,128>(x+int(pk.row[0])*2048+g*128);
        auto a1=esimd::block_load<bf16,128>(x+int(pk.row[1])*2048+g*128);
        esimd::simd<float,16> lo(0.f),hi(0.f);
#pragma unroll
        for(int t=0;t<8;t++){
          esimd::simd<bf16,32> av;
          av.select<16,1>(0)=a0.select<16,1>(t*16);
          av.select<16,1>(16)=a1.select<16,1>(t*16);
          auto wv=w4::s4_call_codes(bytes,t);
          esimd::simd<bf16,128> l,h;
#pragma unroll
          for(int i=0;i<8;i++){
            l.select<16,1>(i*16)=wv.select<16,1>(i*32);
            h.select<16,1>(i*16)=wv.select<16,1>(i*32+16);
          }
          lo=xmx::dpas<8,2,float,float,bf16,bf16>(lo,l,av);
          hi=xmx::dpas<8,2,float,float,bf16,bf16>(hi,h,av);
        }
#pragma unroll
        for(int r=0;r<2;r++){
          acc0.select<8,1>(r*8)+=lo.select<8,1>(r*8)*sc16.select<8,1>(0);
          acc1.select<8,1>(r*8)+=hi.select<8,1>(r*8)*sc16.select<8,1>(8);
        }
      }
      esimd::slm_block_store<float,16>(lid*128u,acc0);
      esimd::slm_block_store<float,16>(lid*128u+64u,acc1);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[lid/2]);
      const int off=(lid%2)*64+(lid/2)*32;
      esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
      for(int p=0;p<8;p++){
        g+=esimd::slm_block_load<float,8>(p*128u+off);
        v+=esimd::slm_block_load<float,8>((8+p)*128u+off);
      }
      const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
      const esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
      esimd::block_store<bf16,8>(h+(u*8+rv)*512+tile*16+8*(lid%2),hv);
      return;
    }
    esimd::simd<float,128> sum(0.f);
    if(shared) {
      sum=i8_dot<8,2>(sw,64,tile+proj*32,x,2048,part*16,(part+1)*16);
    } else {
      const uint8_t *ptr=rt->blob[u];
      if(!ptr)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++) {
        const uint8_t* src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        esimd::simd<float,128> z(0.f);
#pragma unroll 1
        for(int half=0;half<2;half++){
          auto bytes=wload<512>(src+half*512);
          esimd::simd<bf16,512> act;
#pragma unroll
          for(int r=0;r<8;r++)
            act.select<64,1>(r*64)=esimd::block_load<bf16,64>(x+r*2048+g*128+half*64);
#pragma unroll
          for(int t=0;t<4;t++){
            esimd::simd<bf16,128> a;
#pragma unroll
            for(int r=0;r<8;r++) a.select<16,1>(r*16)=act.select<16,1>(r*64+t*16);
            const esimd::simd<uint8_t,128> b=bytes.select<128,1>(t*128);
            const auto wv=w4::widen_call<false,w4::CodeOrder::s4>(b);
            z=::arc_dg2::dpas<8,8,float,float,bf16,bf16>(z,wv,a);
          }
        }
        w4::apply_scale<8>(sum,z,sc16);
      }
    }
    esimd::slm_block_store<float,128>(lid*512u,sum);
    esimd::barrier();
    const int r=lid/2,b=(lid%2)*8;
    if((mask&(1u<<r))==0)return;
    esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
    for(int p=0;p<8;p++){
      g+=esimd::slm_block_load<float,8>(p*512u+lid*32u);
      v+=esimd::slm_block_load<float,8>(4096u+p*512u+lid*32u);
    }
    if (shared) {
      g*=esimd::block_load<float,8>(ss+tile*16+b);
      v*=esimd::block_load<float,8>(ss+512+tile*16+b);
    }
    const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
    esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
    esimd::block_store<bf16,8>(h+((u*8+r)*512+tile*16+b),hv);
  });
}

class NewGate123;
sycl::event new_gate(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const auto rt=sc.route;
  bf16 *h=sc.h;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_gu.w);
  const auto ss=w.shared_gu.scale;
  return q.parallel_for<NewGate123>(sycl::nd_range<2>({65,256},{1,16}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<8192>();
    const int u=slot_of_group(int(it.get_group(0)),64);
    const int j=it.get_group(1),lid=it.get_local_id(1),proj=lid/8,part=lid%8;
    const bool shared=u==64;
    const int tile=j+(shared?rt->shared_lo:0);
    const uint32_t mask=shared?255:rt->mask[u];
    if(!shared && u>=rt->count)return;
    if(!shared && __builtin_popcount(mask)<=2) {
      const auto pk=pack_rows<2>(mask);
      const uint8_t *ptr=rt->blob[u];
      if(!ptr || !pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
      esimd::simd<float,16> acc0(0.f),acc1(0.f);
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++){
        const uint8_t *src=ptr+layout.gu_codes+(g*32+ti)*1024;
        const auto bytes=wload_block(src);
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto a0=esimd::block_load<bf16,128>(x+int(pk.row[0])*2048+g*128);
        auto a1=esimd::block_load<bf16,128>(x+int(pk.row[1])*2048+g*128);
        esimd::simd<float,16> lo(0.f),hi(0.f);
#pragma unroll
        for(int t=0;t<8;t++){
          esimd::simd<bf16,32> av;
          av.select<16,1>(0)=a0.select<16,1>(t*16);
          av.select<16,1>(16)=a1.select<16,1>(t*16);
          auto wv=w4::s4_call_codes(bytes,t);
          esimd::simd<bf16,128> l,h;
#pragma unroll
          for(int i=0;i<8;i++){
            l.select<16,1>(i*16)=wv.select<16,1>(i*32);
            h.select<16,1>(i*16)=wv.select<16,1>(i*32+16);
          }
          lo=xmx::dpas<8,2,float,float,bf16,bf16>(lo,l,av);
          hi=xmx::dpas<8,2,float,float,bf16,bf16>(hi,h,av);
        }
#pragma unroll
        for(int r=0;r<2;r++){
          acc0.select<8,1>(r*8)+=lo.select<8,1>(r*8)*sc16.select<8,1>(0);
          acc1.select<8,1>(r*8)+=hi.select<8,1>(r*8)*sc16.select<8,1>(8);
        }
      }
      esimd::slm_block_store<float,16>(lid*128u,acc0);
      esimd::slm_block_store<float,16>(lid*128u+64u,acc1);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[lid/2]);
      const int off=(lid%2)*64+(lid/2)*32;
      esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
      for(int p=0;p<8;p++){
        g+=esimd::slm_block_load<float,8>(p*128u+off);
        v+=esimd::slm_block_load<float,8>((8+p)*128u+off);
      }
      const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
      const esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
      esimd::block_store<bf16,8>(h+(u*8+rv)*512+tile*16+8*(lid%2),hv);
      return;
    }
    if(!shared && __builtin_popcount(mask)<=4) {
      const auto pk=pack_rows<4>(mask);
      const uint8_t *ptr=rt->blob[u];
      if(!ptr||!pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
      esimd::simd<float,32> acc0(0.f),acc1(0.f);
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++){
        const uint8_t* src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        esimd::simd<float,32> lo(0.f),hi(0.f);
#pragma unroll 1
        for(int half=0;half<2;half++){
          auto bytes=wload<512>(src+half*512);
          esimd::simd<bf16,256> act;
#pragma unroll
          for(int r=0;r<4;r++) act.select<64,1>(r*64)=esimd::block_load<bf16,64>(x+int(pk.row[r])*2048+g*128+half*64);
#pragma unroll
          for(int t=0;t<4;t++){
            esimd::simd<bf16,64> av;
#pragma unroll
            for(int r=0;r<4;r++)av.select<16,1>(r*16)=act.select<16,1>(r*64+t*16);
            const esimd::simd<uint8_t,128> b=bytes.select<128,1>(t*128);
            auto wv=w4::widen_call<false,w4::CodeOrder::s4>(b);
            esimd::simd<bf16,128> l,h;
#pragma unroll
            for(int i=0;i<8;i++){
              l.select<16,1>(i*16)=wv.select<16,1>(i*32);
              h.select<16,1>(i*16)=wv.select<16,1>(i*32+16);
            }
            lo=xmx::dpas<8,4,float,float,bf16,bf16>(lo,l,av);
            hi=xmx::dpas<8,4,float,float,bf16,bf16>(hi,h,av);
          }
        }
#pragma unroll
        for(int r=0;r<4;r++){
          acc0.select<8,1>(r*8)+=lo.select<8,1>(r*8)*sc16.select<8,1>(0);
          acc1.select<8,1>(r*8)+=hi.select<8,1>(r*8)*sc16.select<8,1>(8);
        }
      }
      esimd::slm_block_store<float,32>(lid*256u,acc0);
      esimd::slm_block_store<float,32>(lid*256u+128u,acc1);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[lid/2]);
      const int off=(lid%2)*128+(lid/2)*32;
      esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
      for(int p=0;p<8;p++){
        g+=esimd::slm_block_load<float,8>(p*256u+off);
        v+=esimd::slm_block_load<float,8>((8+p)*256u+off);
      }
      const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
      const esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
      esimd::block_store<bf16,8>(h+(u*8+rv)*512+tile*16+8*(lid%2),hv);
      return;
    }
    esimd::simd<float,128> sum(0.f);
    if(shared) {
      sum=i8_dot<8,2>(sw,64,tile+proj*32,x,2048,part*16,(part+1)*16);
    } else {
      const uint8_t *ptr=rt->blob[u];
      if(!ptr)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++) {
        const uint8_t* src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        esimd::simd<float,128> z(0.f);
#pragma unroll 1
        for(int half=0;half<2;half++){
          auto bytes=wload<512>(src+half*512);
          esimd::simd<bf16,512> act;
#pragma unroll
          for(int r=0;r<8;r++)
            act.select<64,1>(r*64)=esimd::block_load<bf16,64>(x+r*2048+g*128+half*64);
#pragma unroll
          for(int t=0;t<4;t++){
            esimd::simd<bf16,128> a;
#pragma unroll
            for(int r=0;r<8;r++) a.select<16,1>(r*16)=act.select<16,1>(r*64+t*16);
            const esimd::simd<uint8_t,128> b=bytes.select<128,1>(t*128);
            const auto wv=w4::widen_call<false,w4::CodeOrder::s4>(b);
            z=::arc_dg2::dpas<8,8,float,float,bf16,bf16>(z,wv,a);
          }
        }
        w4::apply_scale<8>(sum,z,sc16);
      }
    }
    esimd::slm_block_store<float,128>(lid*512u,sum);
    esimd::barrier();
    const int r=lid/2,b=(lid%2)*8;
    if((mask&(1u<<r))==0)return;
    esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
    for(int p=0;p<8;p++){
      g+=esimd::slm_block_load<float,8>(p*512u+lid*32u);
      v+=esimd::slm_block_load<float,8>(4096u+p*512u+lid*32u);
    }
    if (shared) {
      g*=esimd::block_load<float,8>(ss+tile*16+b);
      v*=esimd::block_load<float,8>(ss+512+tile*16+b);
    }
    const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
    esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
    esimd::block_store<bf16,8>(h+((u*8+r)*512+tile*16+b),hv);
  });
}

class RefDown123;
template<int M>
inline esimd::simd<float,M*16> quarter64(esimd::simd<uint8_t,512> raw, esimd::simd<bf16,M*64> a) SYCL_ESIMD_FUNCTION {
  // Load packed pairs in their original nibble order. The widened FP32
  // integer codes have zero low words. Use the exact BF16 high words.
  esimd::simd<float,M*8> lo(0.f),hi(0.f);
#pragma unroll
  for(int t=0;t<4;t++){
    esimd::simd<bf16,M*16> av;
#pragma unroll
    for(int i=0;i<M;i++)av.template select<16,1>(i*16)=a.template select<16,1>(i*64+t*16);
    const esimd::simd<uint8_t,128> b=raw.select<128,1>(t*128);
    auto wv=w4::widen_call<false>(b);
    esimd::simd<bf16,128> l,h;
#pragma unroll
    for(int i=0;i<8;i++){
      l.select<16,1>(i*16)=wv.select<16,1>(i*32);
      h.select<16,1>(i*16)=wv.select<16,1>(i*32+16);
    }
    lo=xmx::dpas<8,M,float,float,bf16,bf16>(lo,l,av);
    hi=xmx::dpas<8,M,float,float,bf16,bf16>(hi,h,av);
  }
  esimd::simd<float,M*16> z;
#pragma unroll
  for(int i=0;i<M;i++){
    z.template select<8,1>(i*16)=lo.template select<8,1>(i*8);
    z.template select<8,1>(i*16+8)=hi.template select<8,1>(i*8);
  }
  return z;
}
sycl::event arc_down8(sycl::queue &q, const MoeWeights &w, const MoeScratch &sc,bool round_y) {
  const auto rt=sc.route;
  const bf16 *h=sc.h;
  float *part=sc.partial;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_down.w);
  const auto ss=w.shared_down.scale;
  return q.parallel_for<RefDown123>(sycl::nd_range<2>({65,128},{1,8}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
    const int u=slot_of_group(int(it.get_group(0)),64),t=it.get_global_id(1);
    const bool shared=u==64;
    if(!shared && u>=rt->count)return;
    const bf16 *hp=h+u*4096;
    float *out=part+u*16384+t*16;
    if(shared){
      const int start=rt->shared_lo;
      auto a=i8_dot<8,2>(sw,128,t,hp,512,start,start+8);
      a+=i8_dot<8,2>(sw,128,t,hp,512,start+8,start+16);
      const auto scale=esimd::block_load<float,16>(ss+t*16);
#pragma unroll
      for(int r=0;r<8;r++) {
        esimd::simd<float,16> v=a.select<16,1>(r*16)*scale;
        esimd::block_store<float,16>(out+r*2048,v);
      }
      return;
    }
    const uint8_t *ptr=rt->blob[u];
    uint32_t mask=rt->mask[u];
    if(!ptr || !mask)return;
    const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.dn_scales);
    auto body=[&]<int M>() SYCL_ESIMD_FUNCTION {
      auto pk=pack_rows<M>(mask);
      esimd::simd<float,16*M> acc(0.f);
#pragma unroll 1
      for(int p=0;p<2;p++){
        const esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
        esimd::simd<float,M*16> z(0.f);
#pragma unroll 1
        for(int g=p*2;g<(p+1)*2;g++){
          auto raw=wload<512>(ptr+layout.dn_codes+(g*128+t)*512);
          auto a=a_piece<M,64>(hp,512,g*64,pk);
          w4::apply_scale<M>(z,quarter64<M>(raw,a),scale);
        }
        acc+=z;
      }
      if(round_y)acc=esimd::simd<bf16,M*16>(acc);
#pragma unroll
      for(int r=0;r<M;r++){
        if(r>=pk.n)continue;
        esimd::simd<float,16> val=acc.template select<16,1>(r*16);
        esimd::block_store<float,16>(out+int(pk.row[r])*2048,val);
      }
    };
    if(__builtin_popcount(mask)<=2)body.template operator()<2>();
    else {
      body.template operator()<4>();
      // At most four more rows, all with the same scales and summation order.
      if (__builtin_popcount(mask)>4) {
#pragma unroll
        for(int i=0;i<4;i++) mask&=mask-1;
        body.template operator()<4>();
      }
    }
  });
}
class NewDown123;
template<int M>
inline esimd::simd<float,M*16> nquarter64(esimd::simd<uint8_t,512> raw, esimd::simd<bf16,M*64> a) SYCL_ESIMD_FUNCTION {
  // Load packed pairs in their original nibble order. The widened FP32
  // integer codes have zero low words. Use the exact BF16 high words.
  esimd::simd<float,M*8> lo(0.f),hi(0.f);
#pragma unroll
  for(int t=0;t<4;t++){
    esimd::simd<bf16,M*16> av;
#pragma unroll
    for(int i=0;i<M;i++)av.template select<16,1>(i*16)=a.template select<16,1>(i*64+t*16);
    const esimd::simd<uint8_t,128> b=raw.select<128,1>(t*128);
    auto wv=w4::widen_call<false>(b);
    esimd::simd<bf16,128> l,h;
#pragma unroll
    for(int i=0;i<8;i++){
      l.select<16,1>(i*16)=wv.select<16,1>(i*32);
      h.select<16,1>(i*16)=wv.select<16,1>(i*32+16);
    }
    lo=xmx::dpas<8,M,float,float,bf16,bf16>(lo,l,av);
    hi=xmx::dpas<8,M,float,float,bf16,bf16>(hi,h,av);
  }
  esimd::simd<float,M*16> z;
#pragma unroll
  for(int i=0;i<M;i++){
    z.template select<8,1>(i*16)=lo.template select<8,1>(i*8);
    z.template select<8,1>(i*16+8)=hi.template select<8,1>(i*8);
  }
  return z;
}
sycl::event new_down(sycl::queue &q, const MoeWeights &w, const MoeScratch &sc,bool round_y) {
  const auto rt=sc.route;
  const bf16 *h=sc.h;
  float *part=sc.partial;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_down.w);
  const auto ss=w.shared_down.scale;
  return q.parallel_for<NewDown123>(sycl::nd_range<2>({65,128},{1,8}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
    const int u=slot_of_group(int(it.get_group(0)),64),t=it.get_global_id(1);
    const bool shared=u==64;
    if(!shared && u>=rt->count)return;
    const bf16 *hp=h+u*4096;
    float *out=part+u*16384+t*16;
    if(shared){
      const int start=rt->shared_lo;
      auto a=i8_dot<8,2>(sw,128,t,hp,512,start,start+8);
      a+=i8_dot<8,2>(sw,128,t,hp,512,start+8,start+16);
      const auto scale=esimd::block_load<float,16>(ss+t*16);
#pragma unroll
      for(int r=0;r<8;r++) {
        esimd::simd<float,16> v=a.select<16,1>(r*16)*scale;
        esimd::block_store<float,16>(out+r*2048,v);
      }
      return;
    }
    const uint8_t *ptr=rt->blob[u];
    uint32_t mask=rt->mask[u];
    if(!ptr || !mask)return;
    const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.dn_scales);
    auto body=[&]<int M>() SYCL_ESIMD_FUNCTION {
      auto pk=pack_rows<M>(mask);
      esimd::simd<float,16*M> acc(0.f);
#pragma unroll 1
      for(int p=0;p<2;p++){
        const esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
        esimd::simd<float,M*16> z(0.f);
#pragma unroll 1
        for(int g=p*2;g<(p+1)*2;g++){
          auto raw=wload<512>(ptr+layout.dn_codes+(g*128+t)*512);
          auto a=a_piece<M,64>(hp,512,g*64,pk);
          w4::apply_scale<M>(z,nquarter64<M>(raw,a),scale);
        }
        acc+=z;
      }
      if(round_y)acc=esimd::simd<bf16,M*16>(acc);
#pragma unroll
      for(int r=0;r<M;r++){
        if(r>=pk.n)continue;
        esimd::simd<float,16> val=acc.template select<16,1>(r*16);
        esimd::block_store<float,16>(out+int(pk.row[r])*2048,val);
      }
    };
    if(__builtin_popcount(mask)<=2)body.template operator()<2>();
    else if(__builtin_popcount(mask)<=4)body.template operator()<4>();
    else body.template operator()<8>();
  });
}

} // anonymous namespace
extern "C" void bench_gate(sycl::queue&q,const bf16*x,const MoeWeights&w,const MoeScratch&sc,int alt){ if(alt)new_gate(q,x,w,sc);else arc_gate8(q,x,w,sc); }
extern "C" void bench_down(sycl::queue&q,const bf16*x,const MoeWeights&w,const MoeScratch&sc,int alt){ if(alt)new_down(q,w,sc,false);else arc_down8(q,w,sc,false); }
}
