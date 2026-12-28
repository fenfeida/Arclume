// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <dlfcn.h>
// S4 groups of four bytes per column. Use the packed word directly, once
// for each adjacent pair of bytes. No signed arithmetic or half conversion.
inline esimd::simd<bf16,256> widen124(esimd::simd<uint8_t,128> bytes) SYCL_ESIMD_FUNCTION {
  using esimd::bfn_t;
  using V=esimd::simd<uint32_t,16>;
  constexpr auto F=((bfn_t::x^bfn_t::z)&bfn_t::y)|(bfn_t::z&~bfn_t::y);
  auto word=bytes.bit_cast_view<uint32_t>();
  esimd::simd<uint32_t,128> r;
#pragma unroll
  for(int h=0;h<2;h++){
    const V block=word.select<16,1>(h*16);
#pragma unroll
    for(int i=0;i<2;i++){
      const V u=block>>(16*i);
#pragma unroll
      for(int j=0;j<2;j++){
        V lb=esimd::bfn<F>(u,V(0x0fu<<(j*8)),V(0x4b000000u|(0x08u<<(j*8))));
        V hb=esimd::bfn<F>(u,V(0xf0u<<(j*8)),V(0x4b000000u|(0x80u<<(j*8))));
        esimd::simd<float,16> lo=lb.bit_cast_view<float>()*(j==0?1.f:1.f/256.f)-(j==0?8388616.f:32776.f);
        esimd::simd<float,16> hi=hb.bit_cast_view<float>()*(j==0?1.f/16.f:1.f/4096.f)-(j==0?524296.f:2056.f);
        const V lo16=lo.bit_cast_view<uint32_t>()>>16;
        r.select<16,1>((h*4+i*2+j)*16)=esimd::bfn<(bfn_t::x & bfn_t::z)|bfn_t::y>(hi.bit_cast_view<uint32_t>().read(),lo16,V(0xffff0000u));
      }
    }
  }
  return r.bit_cast_view<bf16>();
}
inline esimd::simd<bf16,256> widen196(esimd::simd<uint8_t,128> bytes) SYCL_ESIMD_FUNCTION {
  using esimd::bfn_t;
  using V=esimd::simd<uint32_t,16>;
  constexpr auto F=((bfn_t::x^bfn_t::z)&bfn_t::y)|(bfn_t::z&~bfn_t::y);
  auto word=bytes.bit_cast_view<uint32_t>();
  esimd::simd<uint32_t,128> r;
#pragma unroll
  for(int h=0;h<2;h++){
    const V block=word.select<16,1>(h*16);
#pragma unroll
    for(int i=0;i<2;i++){
      const V u=block>>(16*i);
#pragma unroll
      for(int j=0;j<2;j++){
        V lb=esimd::bfn<F>(u,V(0x0fu<<(j*8)),V(0x4b000000u|(0x08u<<(j*8))));
        V hb=esimd::bfn<F>(u,V(0xf0u<<(j*8)),V(0x4b000000u|(0x80u<<(j*8))));
        esimd::simd<float,16> lo=lb.bit_cast_view<float>()*(j==0?1.f:1.f/256.f)-(j==0?8388616.f:32776.f);
        esimd::simd<float,16> hi=hb.bit_cast_view<float>()*(j==0?1.f/16.f:1.f/4096.f)-(j==0?524296.f:2056.f);
        V pair=hi.bit_cast_view<uint32_t>();
        pair.bit_cast_view<uint16_t>().select<16,2>(0)=lo.bit_cast_view<uint16_t>().select<16,2>(1);
        r.select<16,1>((h*4+i*2+j)*16)=pair;
      }
    }
  }
  return r.bit_cast_view<bf16>();
}
inline esimd::simd<bf16,256> down196(esimd::simd<uint8_t,128> bytes) SYCL_ESIMD_FUNCTION {
  using esimd::bfn_t;
  using V=esimd::simd<uint32_t,16>;
  constexpr auto F=((bfn_t::x^bfn_t::z)&bfn_t::y)|(bfn_t::z&~bfn_t::y);
  esimd::simd<uint32_t,128> r;
#pragma unroll
  for(int ix=0;ix<8;ix++){
        const V u=bytes.select<16,1>(ix*16);
        constexpr int j=0;
        V lb=esimd::bfn<F>(u,V(0x0fu<<(j*8)),V(0x4b000000u));
        V hb=esimd::bfn<F>(u,V(0xf0u<<(j*8)),V(0x4b000000u));
        esimd::simd<float,16> lo=lb.bit_cast_view<float>()*(j==0?1.f:1.f/256.f)-(j==0?8388616.f:32776.f);
        esimd::simd<float,16> hi=hb.bit_cast_view<float>()*(j==0?1.f/16.f:1.f/4096.f)-(j==0?524296.f:2056.f);
        V pair=hi.bit_cast_view<uint32_t>();
        pair.bit_cast_view<uint16_t>().select<16,2>(0)=lo.bit_cast_view<uint16_t>().select<16,2>(1);
        r.select<16,1>(ix*16)=pair;
  }
  return r.bit_cast_view<bf16>();
}
class NewGate124;
sycl::event arc_gate8(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const auto rt=sc.route;
  bf16 *h=sc.h;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_gu.w);
  const auto ss=w.shared_gu.scale;
  return q.parallel_for<NewGate124>(sycl::nd_range<2>({65,256},{1,16}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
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
        auto bytes=wload_block(src);
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto a0=esimd::block_load<bf16,128>(x+int(pk.row[0])*2048+g*128);
        auto a1=esimd::block_load<bf16,128>(x+int(pk.row[1])*2048+g*128);
        esimd::simd<float,16> lo(0.f),hi(0.f);
#pragma unroll
        for(int t=0;t<8;t++){
          esimd::simd<bf16,32> av;
          av.select<16,1>(0)=a0.select<16,1>(t*16);
          av.select<16,1>(16)=a1.select<16,1>(t*16);
          auto wv=widen196(bytes.select<128,1>(t*128));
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
            auto wv=widen196(b);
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
            const auto wv=widen196(b);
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

class NewDown124;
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
  return q.parallel_for<NewDown124>(sycl::nd_range<2>({65,128},{1,8}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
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
        esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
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
    else if(__builtin_popcount(mask)<=4)body.template operator()<4>();
    else {
      // Keep only 32 input columns and 256 bytes of weights live.
      // Row-valid masked stores, and no gather of a dynamic row permutation.
      esimd::simd<float,128> acc(0.f);
#pragma unroll 1
      for(int p=0;p<2;p++){
        esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
        esimd::simd<float,128> z(0.f);
#pragma unroll 1
        for(int g=p*2;g<(p+1)*2;g++){
          esimd::simd<float,64> a0(0.f),a1(0.f);
#pragma unroll 1
          for(int hh=0;hh<2;hh++){
            auto raw=wload<256>(ptr+layout.dn_codes+(g*128+t)*512+hh*256);
            esimd::simd<bf16,256> act;
#pragma unroll
            for(int r=0;r<8;r++){
              const int ar=(mask&(1u<<r))?r:__builtin_ctz(mask);
              act.select<32,1>(r*32)=esimd::block_load<bf16,32>(hp+ar*512+g*64+hh*32);
            }
#pragma unroll
            for(int j=0;j<2;j++){
              esimd::simd<bf16,128> av,l,h;
              const auto wv0=w4::widen_call<false>(raw.select<128,1>(j*128));
              auto wv=wv0;
#pragma unroll
              for(int r=0;r<8;r++){
                av.select<16,1>(r*16)=act.select<16,1>(r*32+j*16);
                l.select<16,1>(r*16)=wv.select<16,1>(r*32);
                h.select<16,1>(r*16)=wv.select<16,1>(r*32+16);
              }
              if(j==0){
#pragma unroll
                for(int k=0;k<2;k++){
                  esimd::simd<float,32> lo=a0.select<32,1>(k*32),hi=a1.select<32,1>(k*32);
                  esimd::simd<bf16,64> v=av.select<64,1>(k*64);
                  a0.select<32,1>(k*32)=xmx::dpas<8,4,float,float,bf16,bf16>(lo,l,v);
                  a1.select<32,1>(k*32)=xmx::dpas<8,4,float,float,bf16,bf16>(hi,h,v);
                }
              }else{
                a0=xmx::dpas<8,8,float,float,bf16,bf16>(a0,l,av);
                a1=xmx::dpas<8,8,float,float,bf16,bf16>(a1,h,av);
              }
            }
          }
#pragma unroll
          for(int r=0;r<8;r++){
            z.select<8,1>(r*16)+=a0.select<8,1>(r*8)*scale.select<8,1>(0);
            z.select<8,1>(r*16+8)+=a1.select<8,1>(r*8)*scale.select<8,1>(8);
          }
        }
        acc+=z;
      }
      if(round_y)acc=esimd::simd<bf16,128>(acc);
#pragma unroll
      for(int r=0;r<8;r++)if(mask&(1u<<r)){
        esimd::simd<float,16> val=acc.select<16,1>(r*16);
        esimd::block_store<float,16>(out+r*2048,val);
      }
    }
  });
}
class DgGate277;
sycl::event new_gate(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const auto rt=sc.route;
  bf16 *h=sc.h;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_gu.w);
  const auto ss=w.shared_gu.scale;
  return q.parallel_for<DgGate277>(sycl::nd_range<2>({65,256},{1,16}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<8192>();
    const int u=slot_of_group(int(it.get_group(0)),64);
    const int j=it.get_group(1),lid=it.get_local_id(1),proj=lid/8,part=lid%8;
    const bool shared=u==64;
    const int tile=j+(shared?rt->shared_lo:0);
    const uint32_t mask=shared?255:rt->mask[u];
    if(!shared && u>=rt->count)return;
    if(!shared && __builtin_popcount(mask)==1) {
      const auto pk=pack_rows<1>(mask);
      const uint8_t *ptr=rt->blob[u];
      if(!ptr || !pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      const int ti=proj*16+j;
      esimd::simd<float,8> acc0(0.f),acc1(0.f);
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++){
        const uint8_t *src=ptr+layout.gu_codes+(g*32+ti)*1024;
        auto bytes=wload_block(src);
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto a0=esimd::block_load<bf16,128>(x+int(pk.row[0])*2048+g*128);
        esimd::simd<float,8> lo(0.f),hi(0.f);
#pragma unroll
        for(int t=0;t<8;t++){
          esimd::simd<bf16,16> av=a0.select<16,1>(t*16);
          auto wv=widen196(bytes.select<128,1>(t*128));
          esimd::simd<bf16,128> l,h;
#pragma unroll
          for(int i=0;i<8;i++){
            l.select<16,1>(i*16)=wv.select<16,1>(i*32);
            h.select<16,1>(i*16)=wv.select<16,1>(i*32+16);
          }
          lo=xmx::dpas<8,1,float,float,bf16,bf16>(lo,l,av);
          hi=xmx::dpas<8,1,float,float,bf16,bf16>(hi,h,av);
        }
#pragma unroll
        for(int r=0;r<1;r++){
          acc0.select<8,1>(r*8)+=lo.select<8,1>(r*8)*sc16.select<8,1>(0);
          acc1.select<8,1>(r*8)+=hi.select<8,1>(r*8)*sc16.select<8,1>(8);
        }
      }
      esimd::slm_block_store<float,8>(lid*128u,acc0);
      esimd::slm_block_store<float,8>(lid*128u+64u,acc1);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[0]);
      const int off=lid*64;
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
        auto bytes=wload_block(src);
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto a0=esimd::block_load<bf16,128>(x+int(pk.row[0])*2048+g*128);
        auto a1=esimd::block_load<bf16,128>(x+int(pk.row[1])*2048+g*128);
        esimd::simd<float,16> lo(0.f),hi(0.f);
#pragma unroll
        for(int t=0;t<8;t++){
          esimd::simd<bf16,32> av;
          av.select<16,1>(0)=a0.select<16,1>(t*16);
          av.select<16,1>(16)=a1.select<16,1>(t*16);
          auto wv=widen196(bytes.select<128,1>(t*128));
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
            auto wv=widen196(b);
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
            const auto wv=widen196(b);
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

class DgDown277;
template<int M>
inline esimd::simd<float,M*16> qtr277(esimd::simd<uint8_t,512> raw, esimd::simd<bf16,M*64> a) SYCL_ESIMD_FUNCTION {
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
  return q.parallel_for<DgDown277>(sycl::nd_range<2>({65,128},{1,8}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL{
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
        esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
        esimd::simd<float,M*16> z(0.f);
#pragma unroll 1
        for(int g=p*2;g<(p+1)*2;g++){
          auto raw=wload<512>(ptr+layout.dn_codes+(g*128+t)*512);
          auto a=a_piece<M,64>(hp,512,g*64,pk);
          w4::apply_scale<M>(z,qtr277<M>(raw,a),scale);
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
    if(__builtin_popcount(mask)==1)body.template operator()<1>();
    else if(__builtin_popcount(mask)==2)body.template operator()<2>();
    else if(__builtin_popcount(mask)<=4)body.template operator()<4>();
    else {
      // Keep only 32 input columns and 256 bytes of weights live.
      // Row-valid masked stores, and no gather of a dynamic row permutation.
      esimd::simd<float,128> acc(0.f);
#pragma unroll 1
      for(int p=0;p<2;p++){
        esimd::simd<float,16> scale=esimd::block_load<sycl::half,16>(scales+p*2048+t*16);
        esimd::simd<float,128> z(0.f);
#pragma unroll 1
        for(int g=p*2;g<(p+1)*2;g++){
          esimd::simd<float,64> a0(0.f),a1(0.f);
#pragma unroll 1
          for(int hh=0;hh<2;hh++){
            auto raw=wload<256>(ptr+layout.dn_codes+(g*128+t)*512+hh*256);
            esimd::simd<bf16,256> act;
#pragma unroll
            for(int r=0;r<8;r++){
              const int ar=(mask&(1u<<r))?r:__builtin_ctz(mask);
              act.select<32,1>(r*32)=esimd::block_load<bf16,32>(hp+ar*512+g*64+hh*32);
            }
#pragma unroll
            for(int j=0;j<2;j++){
              esimd::simd<bf16,128> av,l,h;
              const auto wv0=w4::widen_call<false>(raw.select<128,1>(j*128));
              auto wv=wv0;
#pragma unroll
              for(int r=0;r<8;r++){
                av.select<16,1>(r*16)=act.select<16,1>(r*32+j*16);
                l.select<16,1>(r*16)=wv.select<16,1>(r*32);
                h.select<16,1>(r*16)=wv.select<16,1>(r*32+16);
              }
              if(j==0){
#pragma unroll
                for(int k=0;k<2;k++){
                  esimd::simd<float,32> lo=a0.select<32,1>(k*32),hi=a1.select<32,1>(k*32);
                  esimd::simd<bf16,64> v=av.select<64,1>(k*64);
                  a0.select<32,1>(k*32)=xmx::dpas<8,4,float,float,bf16,bf16>(lo,l,v);
                  a1.select<32,1>(k*32)=xmx::dpas<8,4,float,float,bf16,bf16>(hi,h,v);
                }
              }else{
                a0=xmx::dpas<8,8,float,float,bf16,bf16>(a0,l,av);
                a1=xmx::dpas<8,8,float,float,bf16,bf16>(a1,h,av);
              }
            }
          }
#pragma unroll
          for(int r=0;r<8;r++){
            z.select<8,1>(r*16)+=a0.select<8,1>(r*8)*scale.select<8,1>(0);
            z.select<8,1>(r*16+8)+=a1.select<8,1>(r*8)*scale.select<8,1>(8);
          }
        }
        acc+=z;
      }
      if(round_y)acc=esimd::simd<bf16,128>(acc);
#pragma unroll
      for(int r=0;r<8;r++)if(mask&(1u<<r)){
        esimd::simd<float,16> val=acc.select<16,1>(r*16);
        esimd::block_store<float,16>(out+r*2048,val);
      }
    }
  });
}
} // anonymous namespace
extern "C" void bench_gate(sycl::queue&q,const bf16*x,const MoeWeights&w,const MoeScratch&sc,int alt){ if(alt)new_gate(q,x,w,sc);else arc_gate8(q,x,w,sc); }
extern "C" void bench_down(sycl::queue&q,const bf16*x,const MoeWeights&w,const MoeScratch&sc,int alt){ if(alt)new_down(q,w,sc,false);else arc_down8(q,w,sc,false); }
}
