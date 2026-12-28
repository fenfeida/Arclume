// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<int K> class Fuse806;

template<int K>
sycl::event duplex806(sycl::queue&q,const float* x,bf16*o,U*tx,U*rx,U*epochs,U*error,uint64_t limit){
 constexpr int D=K/2,T=S/K;
 // Every word carries its generation. Slots are used in order A0, B0, A1, B1.
 // Before sending A1 the peer must have already sent B0, after its A0 receive.
 return q.parallel_for<Fuse806<K>>(sycl::range<1>(T),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL{
    const U i=U(id[0]),t=epochs[i],pos=i*K;
    const auto value=e::block_load<float,K>(x+pos);
    auto words=mail::pack_bf16<K>(e::simd<bf16,K>(value));
    words.merge(e::simd<U,D>(mail::kNanPairWord),words==kPairMailEmpty);
    put<D>(tx+(t&1u)*S+pos,words,(t&2u)<<30);

    e::fence<e::memory_kind::global,e::fence_flush_op::none,e::fence_scope::system>();
    const auto other=take<D>(rx+(t&1u)*S+pos,(t&2u)<<30,error,limit);
    const e::simd<float,K> mine=e::simd<bf16,K>(value);
    const e::simd<float,K> theirs=mail::unpack_bf16<K>(other);
    e::block_store<bf16,K>(o+pos,e::simd<bf16,K>(mine+theirs));
    epochs[i]=t+1;
 });
}