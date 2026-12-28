// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// DG2 does not implement the vISA IEEE sqrtm instruction.
// All callers pass a positive FP32 sum of squares plus epsilon.
// Repair the hardware sqrt using a single fused residual and correction.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
namespace arc_dg2 {
namespace ee = sycl::ext::intel::esimd;
namespace ex = sycl::ext::intel::experimental::esimd;
template<int N>
ESIMD_INLINE ee::simd<float,N> sqrt_norm(ee::simd<float,N> v) SYCL_ESIMD_FUNCTION {
    ee::simd<float,N> x=ee::sqrt(v);
    ee::simd<float,N> e=ex::fma(-x,x,v);
    ee::simd<float,N> y=ee::rsqrt(v)*0.5f;
    return ex::fma(e,y,x);
}
}
