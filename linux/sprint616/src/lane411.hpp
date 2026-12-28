// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include "xenithium/kernels/residual/hc.hpp"
namespace xenithium::kernels::n411 {
struct Packet {
  const float *part{};
  const int8_t *packet{};
  hc_bf16 *dst{};
  const float *extra{};
  const float *scale{};
  int lo{},hi{};
  sycl::queue *queue{};
};
struct Call {
  Packet p[2]{};
  bool ready{};
};
using Prepare=bool(*)(Call&,sycl::queue *const[],sycl::queue *const[],int,int,
  const float *const[],hc_bf16 *const[],const PairSplit[],uint32_t,const PairSplitAdd*);
using Run=HcEvents(*)(const Packet&,sycl::queue &, const HcShape &, int, int,
  const HcState &, const hc_bf16 *,const HcWeights &,const HcRowsScratch &,hc_bf16 *);
}
