// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

// S293. The synchronous host controls a pair of in-order queues.
// The flag is scoped to each qsa_rows call by the host-side caller.
namespace {
thread_local int phase293=0;
class Pack293;
class Unpack293;
sycl::event pack293(sycl::queue&q,const QsaRowsScratch&rs,int lo,int hi) {
  auto src=rs.sel;
  auto dst=reinterpret_cast<uint16_t*>(rs.part);
  const int begin=lo*4;
  const int n=(hi-lo)*4;
  if(n<=0)throw std::runtime_error("S293 no producer rows");
  return q.parallel_for<Pack293>(sycl::nd_range<1>(size_t((n+15)&~15),16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    int i=it.get_global_id(0);
    if(i>=n)return;
    auto a=esimd::block_load<int32_t,128>(src+(i+begin)*128);
    esimd::simd<uint16_t,128> b=a;
    esimd::block_store<uint16_t,128>(dst+(i+begin)*128,b);
  });
}
sycl::event unpack293(sycl::queue&q,const QsaRowsScratch&rs,int lo,int hi) {
  auto dst=rs.sel;
  auto sn=rs.sel_n;
  auto src=reinterpret_cast<const uint16_t*>(rs.part);
  const int begin=lo*4;
  const int n=(hi-lo)*4;
  if(n<=0)throw std::runtime_error("S293 no consumer rows");
  return q.parallel_for<Unpack293>(sycl::nd_range<1>(size_t((n+15)&~15),16),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL{
    int i=it.get_global_id(0);
    if(i>=n)return;
    auto a=esimd::block_load<uint16_t,128>(src+(i+begin)*128);
    esimd::simd<int32_t,128> b=a;
    esimd::block_store<int32_t,128>(dst+(i+begin)*128,b);
    if(!(i&3))sn[(i+begin)/4]=512;
  });
}
}
extern "C" int q4_switch293(int phase) {
  if(phase<0||phase>2||((phase==0)==(phase293==0)))return -1;
  phase293=phase;return 0;
}
