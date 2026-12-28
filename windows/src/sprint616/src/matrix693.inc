// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Standalone DG2 W8A8 tests. Always compare with deterministic S32 matmul + exact S345 order.
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include <algorithm>
#include <cassert>
#include <unordered_map>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>
namespace xenithium::kernels::dg2pf {
using bf16=sycl::ext::oneapi::bfloat16;
namespace es=sycl::ext::intel::esimd;
using dt=dnnl::memory::data_type;
using Tag=dnnl::memory::format_tag;
using Md=dnnl::memory::desc;
#include "us342.inc"
using clock_t693=std::chrono::steady_clock;
struct Mat693{
 sycl::queue &q;
 dnnl::engine e;
 dnnl::stream st;
 int m,n,k;
 Md A,B,Y,Z,U,V;
 dnnl::primitive_attr base;
 dnnl::matmul ref;
 std::vector<void*> memory;
 std::vector<int8_t> x,w;
 std::vector<float> rows,cols,saved,trial;
 int8_t *a,*b;
 int32_t *z;
 float *row,*col,*y;
 void *scratch;
 size_t space=32u<<20;
 std::unordered_map<int,dnnl::memory> args0,args1;
 template<class T> T* alloc(size_t n){
   T*p=sycl::aligned_alloc_device<T>(256,n,q);if(!p)throw std::bad_alloc();
   memory.push_back(p);return p;
 }
 template<class T> T* upload(const std::vector<T>&r){
  auto p=alloc<T>(r.size());q.memcpy(p,r.data(),r.size()*sizeof(T));return p;
 }
 auto mk(const Md&md,void*ptr){
   return dnnl::sycl_interop::make_memory(md,e,dnnl::sycl_interop::memory_kind::usm,ptr);
 }
 void wire(std::unordered_map<int,dnnl::memory>&a0,dnnl::matmul::primitive_desc pd,bool joint){
  a0.emplace(DNNL_ARG_SRC,mk(A,a));a0.emplace(DNNL_ARG_WEIGHTS,mk(B,b));
  a0.emplace(DNNL_ARG_DST,joint?mk(Y,y):mk(Z,z));
  if(joint){
   a0.emplace(DNNL_ARG_ATTR_SCALES|DNNL_ARG_SRC,mk(U,row));
   a0.emplace(DNNL_ARG_ATTR_SCALES|DNNL_ARG_WEIGHTS,mk(V,col));
  }
  size_t bytes=pd.scratchpad_desc().get_size();
  if(bytes>space)throw std::runtime_error("unexpected 32MiB+ scratch size");
  if(bytes>0)a0.emplace(DNNL_ARG_SCRATCHPAD,mk(pd.scratchpad_desc(),scratch));
  printf("S693 %dx%dx%d joint=%d %s scratch=%zu\n",m,n,k,int(joint),pd.impl_info_str(),bytes);fflush(stdout);
 }
 Mat693(sycl::queue&q,int m,int n,int k):q(q),e(dnnl::sycl_interop::make_engine(q.get_device(),q.get_context())),
 st(dnnl::sycl_interop::make_stream(e,q)),m(m),n(n),k(k),A({m,k},dt::s8,Tag::ab),B({k,n},dt::s8,Tag::ba),
 Y({m,n},dt::f32,Tag::ab),Z({m,n},dt::s32,Tag::ab),U({m},dt::f32,Tag::a),V({n},dt::f32,Tag::a),
 x(m*k),w(k*n),rows(m),cols(n),saved(m*n),trial(m*n){
  std::mt19937 gen(m*41+n*677+k);
  for(auto &v:x)v=int(gen()%255)-127;
  for(auto &v:w)v=int(gen()%256)-128;
  for(auto &v:rows)v=(1+gen()%100003u)*1.117e-6f;
  for(auto &v:cols)v=(1+gen()%100019u)*1.089e-7f;
  rows[0]=.5f;cols[0]=.125f;
  a=upload(x);b=upload(w);row=upload(rows);col=upload(cols);
  z=alloc<int32_t>(m*n);y=alloc<float>(m*n);scratch=alloc<uint8_t>(space);
  q.wait_and_throw();
  base.set_deterministic(true);
  base.set_scratchpad_mode(dnnl::scratchpad_mode::user);
  auto pd=dnnl::matmul::primitive_desc(e,A,B,Z,base);
  wire(args0,pd,false);
  ref=dnnl::matmul(pd);
  run0();
  q.memcpy(saved.data(),y,4*saved.size()).wait_and_throw();
  for(int i=0;i<401;i++){
   int h=gen()%m,j=gen()%n,dp=0;
   for(int a=0;a<k;a++)dp+=int(x[h*k+a])*int(w[j*k+a]);
   float val=float(dp)*(rows[h]*cols[j]);
   if(std::memcmp(&val,&saved[h*n+j],4)) throw std::runtime_error("host reference mismatch");
  }
 }
 void run0(){
  dnnl::sycl_interop::execute(ref,st,args0);
  us342<false,64,1,3>(q,m,n,z,row,col,PfOut{y,nullptr,n});
 }
 bool verify(int mode){
  q.memcpy(trial.data(),y,trial.size()*4).wait_and_throw();
  size_t errs=0,nf=0,first=0;float maxv=0;
  for(size_t i=0;i<saved.size();i++){
   float r=saved[i],s=trial[i];
   if(!std::isfinite(s)||!std::isfinite(r))nf++;
   if(std::memcmp(&s,&r,4)){
    if(!errs)first=i;errs++;maxv=std::max(maxv,std::abs(r-s));
   }
  }
  printf("CHECK %d mode=%d n=%zu diff=%zu nonfinite=%zu first=%zu gold=%.9g test=%.9g max=%.9g\n",m,mode,saved.size(),errs,nf,first,saved[first],trial[first],maxv);fflush(stdout);
  return !errs&&!nf;
 }
 template<class Fn>void bench(int mode,Fn&&other){
  for(int it=0;it<2;it++){
   q.memset(y,0xff,saved.size()*4);other();
   if(!verify(mode))return;
  }
  std::vector<double> tt[3];
  for(int trial=0;trial<12;trial++)for(int r=0;r<3;r++){
   int i=(r+trial)%3;
   auto start=clock_t693::now();
   for(int rep=0;rep<5;rep++){
    if(i==0)run0();
    else if(i==1)dnnl::sycl_interop::execute(ref,st,args0);
    else other();
   }
   q.wait_and_throw();
   auto stop=clock_t693::now();
   if(trial>=2)tt[i].push_back(std::chrono::duration<double,std::micro>(stop-start).count()/5.);
  }
  for(auto &v:tt)std::sort(v.begin(),v.end());
  printf("TIMING %d %d %d mode=%d normal=%.2f gemm=%.2f other=%.2f us change=%+.2f%%\n",m,n,k,mode,tt[0][5],tt[1][5],tt[2][5],100*(tt[2][5]/tt[0][5]-1.));fflush(stdout);
 }
 void joint(){
  try{
   dnnl::primitive_attr att;
   att.set_deterministic(true);att.set_scratchpad_mode(dnnl::scratchpad_mode::user);
   att.set_scales_mask(DNNL_ARG_SRC,1);
   att.set_scales_mask(DNNL_ARG_WEIGHTS,2);
   auto pd=dnnl::matmul::primitive_desc(e,A,B,Y,att,true);
   if(!pd){puts("SKIP unsupported scale combination");return;}
   wire(args1,pd,true);
   if(std::string(pd.impl_info_str()).find("ref")!=std::string::npos){puts("SKIP reference impl");return;}
   auto fused=dnnl::matmul(pd);
   bench(693,[&](){dnnl::sycl_interop::execute(fused,st,args1);});
  }catch(const dnnl::error &ex){
   printf("ERROR dnnl %d %s\n",int(ex.status),ex.what());
   if(ex.status!=dnnl_unimplemented)throw;
  }
 }
 ~Mat693(){q.wait();for(auto p:memory)sycl::free(p,q);}
};
}
