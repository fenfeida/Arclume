// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include "xenithium/kernels/gemm/pf_dense.hpp"
namespace xenithium::kernels::dg2pf {
using BFloat = sycl::ext::oneapi::bfloat16;
bool candidate(sycl::queue &, int, const DenseWeights &, const PfA8 *);
bool run(sycl::queue &,int,const DenseWeights &,const BFloat *,int,const PfOut &,const PfA8 *,sycl::event &);
bool brun(sycl::queue &,int,const DenseWeights &,const BFloat *,int,const PfOut &,int,const PfA8 *,sycl::event &);
bool up_dot(sycl::queue &,int,const DenseWeights &,const BFloat *,float *);
bool model_active();
void release_native();
bool native8_run(sycl::queue &,int,const BFloat *,const DenseWeights &,float *,int,sycl::event &);
void begin_model();
void reset();
}

