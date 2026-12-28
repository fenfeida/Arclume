// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Upper bound only: A is losslessly expressed as two signed int8 planes
// multiplied by 2^-14. Weights are the existing signed XMX S4 panel.
template<int M> inline esimd::simd<float,16*M> direct141(const uint8_t *b,const uint8_t *a, uint32_t mask) SYCL_ESIMD_FUNCTION {
  const auto pk=pack_rows<M>(mask);
  esimd::simd<int32_t,16*M> c0(0),c1(0);
#pragma unroll
  for(int j=0;j<4;j++){
    const auto raw=wload<256>(b+j*256);
    esimd::simd<uint8_t,32*M> lo,hi;
#pragma unroll
    for(int r=0;r<M;r++){
      const int offset=int(M==8?r:pk.row[r])*2048+j*32;
      lo.template select<32,1>(r*32)=esimd::block_load<uint8_t,32>(a+offset);
      hi.template select<32,1>(r*32)=esimd::block_load<uint8_t,32>(a+16384+offset);
    }
    c0=::arc_dg2::dpas<8,M,int32_t,int32_t,uint8_t,uint8_t,xmx::dpas_argument_type::s4,xmx::dpas_argument_type::s8,16*M,256,32*M>(c0,raw,lo);
    c1=::arc_dg2::dpas<8,M,int32_t,int32_t,uint8_t,uint8_t,xmx::dpas_argument_type::s4,xmx::dpas_argument_type::s8,16*M,256,32*M>(c1,raw,hi);
  }
  esimd::simd<int32_t,16*M> codes=(c1*256)+c0;
  return esimd::simd<float,16*M>(codes)*(1.f/16384.f);
}
class RefGate141;
sycl::event arc_gate8(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const auto rt=sc.route;
  bf16 *h=sc.h;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_gu.w);
  const auto ss=w.shared_gu.scale;
  return q.parallel_for<RefGate141>(sycl::nd_range<2>({65,256},{1,16}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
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

class NewGate141;
sycl::event new_gate(sycl::queue &q, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const auto rt=sc.route;
  bf16 *h=sc.h;
  const auto layout=w.blob;
  const auto sw=static_cast<const int8_t*>(w.shared_gu.w);
  const auto ss=w.shared_gu.scale;
  return q.parallel_for<NewGate141>(sycl::nd_range<2>({65,256},{1,16}),[=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<8192>();
    const int u=slot_of_group(int(it.get_group(0)),64);
    const int j=it.get_group(1),lid=it.get_local_id(1),proj=lid/8,part=lid%8;
    const bool shared=u==64;
    const int tile=j+(shared?rt->shared_lo:0);
    const uint32_t mask=shared?255:rt->mask[u];
    if(!shared && u>=rt->count)return;
    const auto *packed=reinterpret_cast<const uint8_t*>(x+16384);
    if(!shared && __builtin_popcount(mask)<=2) {
      constexpr int M=2,interval=64*M;
      const auto pk=pack_rows<M>(mask);
      const auto *ptr=rt->blob[u];
      if(!ptr || !pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      int ti=proj*16+j;
      esimd::simd<float,16*M> sum(0.f);
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++){
        const auto *src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto z=direct141<M>(src,packed+g*128,mask);
        w4::apply_scale<M>(sum,z,sc16);
      }
      esimd::slm_block_store<float,M*16>(lid*interval,sum);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[lid/2]);
      esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
      for(int i=0;i<8;i++){
        g+=esimd::slm_block_load<float,8>(i*interval+lid*32);
        v+=esimd::slm_block_load<float,8>((8+i)*interval+lid*32);
      }
      const esimd::simd<float,8> gb=esimd::simd<bf16,8>(g),ub=esimd::simd<bf16,8>(v);
      const esimd::simd<bf16,8> hv=gb*sigmoid_v<8>(gb)*ub;
      esimd::block_store<bf16,8>(h+(u*8+rv)*512+tile*16+8*(lid%2),hv);
      return;
    }
    if(!shared && __builtin_popcount(mask)<=4) {
      constexpr int M=4,interval=64*M;
      const auto pk=pack_rows<M>(mask);
      const auto *ptr=rt->blob[u];
      if(!ptr || !pk.n)return;
      const auto *scales=reinterpret_cast<const sycl::half*>(ptr+layout.gu_scales);
      int ti=proj*16+j;
      esimd::simd<float,16*M> sum(0.f);
#pragma unroll 1
      for(int g=part*2;g<(part+1)*2;g++){
        const auto *src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto z=direct141<M>(src,packed+g*128,mask);
        w4::apply_scale<M>(sum,z,sc16);
      }
      esimd::slm_block_store<float,M*16>(lid*interval,sum);
      esimd::barrier();
      if(lid>=pk.n*2)return;
      int rv=int(pk.row[lid/2]);
      esimd::simd<float,8> g(0.f),v(0.f);
#pragma unroll
      for(int i=0;i<8;i++){
        g+=esimd::slm_block_load<float,8>(i*interval+lid*32);
        v+=esimd::slm_block_load<float,8>((8+i)*interval+lid*32);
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
      for(int g=part*2;g<(part+1)*2;g++){
        const uint8_t *src=ptr+layout.gu_codes+(g*32+ti)*1024;
        esimd::simd<float,16> sc16=esimd::block_load<sycl::half,16>(scales+(g*32+ti)*16);
        auto z=direct141<8>(src,packed+g*128,mask);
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


} // anonymous namespace
extern "C" void bench_gate(sycl::queue&q,const bf16*x,const MoeWeights&w,const MoeScratch&sc,int alt){ if(alt)new_gate(q,x,w,sc);else arc_gate8(q,x,w,sc); }
}
