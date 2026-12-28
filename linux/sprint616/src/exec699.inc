// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
class GateProof699;
bool gate699(sycl::queue &q,int m,const DenseWeights &w,const bf16 *a,bf16 *gates){
  if(arena_mib()<=128 || m<64 || m>2560 || !w.valid() || w.kind!=DenseKind::i8 ||
      w.k!=256 || w.n!=8192 || !w.scale || !a || !gates || !q.is_in_order() ||
      q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)return false;
  std::lock_guard<std::mutex> l(lock);
  auto &d=device(q);
  auto &p=d.g699.try_emplace(m,d.e,m).first->second;
  if(!p.ready)return false;
  auto *weight=wide(d,w);if(!weight)return false;
  auto mk=[&](const Md &md,const void *data){
    return dnnl::sycl_interop::make_memory(md,d.e,dnnl::sycl_interop::memory_kind::usm,const_cast<void*>(data));
  };
  std::unordered_map<int,dnnl::memory> args{
    {DNNL_ARG_SRC,mk(p.src,a)},{DNNL_ARG_WEIGHTS,mk(p.wei,weight)},
    {DNNL_ARG_ATTR_SCALES|DNNL_ARG_WEIGHTS,mk(p.col,w.scale)},{DNNL_ARG_DST,mk(p.out,gates)}};
  attach631(d,p,args);
  dnnl::sycl_interop::execute(p.mm,d.st,args);
  ++d.bcalls;++d.calls699;d.values699+=size_t(m)*8192;
  static bool proof=std::getenv("Q4_SUM207")!=nullptr;
  if(proof){
    constexpr int k=256,n=8192;
    static_assert(size_t(2560)*8192*4<=Dev::scratch);
    if(!d.bad699){
      d.bad699=sycl::malloc_device<unsigned>(1,q);
      if(!d.bad699)throw std::runtime_error("S699 proof allocation");
      q.memset(d.bad699,0,sizeof(unsigned));
    }
    auto *ref=reinterpret_cast<float*>(d.mem);
    BKey key{m,n,k,k,n,1};
    auto &old=d.bp.try_emplace(key,d.e,m,n,k,k,n,1).first->second;
    std::unordered_map<int,dnnl::memory> prev{
      {DNNL_ARG_SRC,mk(old.src,a)},{DNNL_ARG_WEIGHTS,mk(old.wei,weight)},{DNNL_ARG_DST,mk(old.dst,ref)}};
    attach631(d,old,prev);dnnl::sycl_interop::execute(old.mm,d.st,prev);
    auto *bad=d.bad699;auto *scale=w.scale;
    q.parallel_for<GateProof699>(sycl::range<1>(size_t(m)*n),[=](sycl::id<1> j){
      int i=j[0];
      bf16 gold=bf16(ref[i]*scale[i%n]);
      if(!sycl::isfinite(float(gates[i]))||sycl::bit_cast<uint16_t>(gates[i])!=sycl::bit_cast<uint16_t>(gold)){
        sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
          sycl::access::address_space::global_space> a(*bad);
        a.fetch_or(1u);
      }
    });
  }
  return true;
}
