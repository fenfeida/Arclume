// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// CPU-only subset used by the two GDN loop tests below. No GPU API or model linkage.
// The CPU math functions are an internal common reference for indexing and data flow.
// They do not model Intel hardware rounding of transcendental or reduction instructions.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>
#include <stdexcept>
#include <utility>
#define SYCL_ESIMD_FUNCTION
#define SYCL_ESIMD_KERNEL
struct BF {
  uint16_t bits;
  BF()=default;
  BF(float x){auto v=std::bit_cast<uint32_t>(x);bits=uint16_t((v+0x7fffu+((v>>16)&1u))>>16);}
  operator float() const{return std::bit_cast<float>(uint32_t(bits)<<16);}
};
static_assert(sizeof(BF)==2);
namespace sycl {
template<int>struct id {size_t x;size_t operator[](int)const{return x;}};
template<int>struct range {size_t n;explicit range(size_t n):n(n){}};
template<int>struct nd_range {size_t n,g;nd_range(size_t n,size_t g):n(n),g(g){assert(g>0&&n%g==0);}};
template<int>struct nd_item {size_t i,g;size_t get_local_id(int)const{return i%g;}size_t get_group(int)const{return i/g;}size_t get_global_id(int)const{return i;}};
struct event {void wait_and_throw(){}};
struct queue {
  bool reverse=false;
  template<class K,class F>event parallel_for(range<1> r,F f){
    for(size_t i=0;i<r.n;i++)f(id<1>{reverse?r.n-1-i:i});
    reverse=!reverse;
    return {};
  }
  template<class K,class F>event parallel_for(nd_range<1> r,F f){
    for(size_t i=0;i<r.n;i++)f(nd_item<1>{reverse?r.n-1-i:i,r.g});
    reverse=!reverse;
    return {};
  }
  event memcpy(void* dst,const void*src,size_t n){std::memcpy(dst,src,n);return {};}
  event memset(void* dst,int c,size_t n){std::memset(dst,c,n);return {};}
};
namespace ext::intel::esimd {
template<typename T,int N>struct simd {
  T x[N];
  simd()=default;
  simd(T a){std::fill_n(x,N,a);}
  template<class U>simd(const simd<U,N>&s){for(int i=0;i<N;++i)x[i]=T(s[i]);}
  T operator[](int i)const{assert(i>=0&&i<N);return x[i];}
  T&operator[](int i){assert(i>=0&&i<N);return x[i];}
  template<int W,int S>struct piece {
    T*p;
    operator simd<T,W>()const{simd<T,W>v;for(int i=0;i<W;++i)v[i]=p[i*S];return v;}
    piece&operator=(const simd<T,W>&v){for(int i=0;i<W;++i)p[i*S]=v[i];return *this;}
    simd<float,W>operator*(const simd<float,W>&v)const{
      simd<float,W>a;for(int i=0;i<W;++i)a[i]=float(p[i*S])*v[i];return a;
    }
  };
  template<int W,int S>piece<W,S> select(int i){assert(i>=0&&i+(W-1)*S<N);return {x+i};}
  void merge(const simd&v,const simd<bool,N>&m){for(int i=0;i<N;++i)if(m[i])x[i]=v[i];}
  simd<bool,N>operator>(float rhs)const{simd<bool,N>b;for(int i=0;i<N;++i)b[i]=x[i]>rhs;return b;}
  simd operator-()const{simd t;for(int i=0;i<N;++i)t[i]=-x[i];return t;}
  simd operator+(const simd&v)const{simd t;for(int i=0;i<N;++i)t[i]=x[i]+v[i];return t;}
  simd operator*(const simd&v)const{simd t;for(int i=0;i<N;++i)t[i]=x[i]*v[i];return t;}
  simd&operator*=(T v){for(int i=0;i<N;++i)x[i]*=v;return *this;}
};
template<class T,int N>simd<T,N>block_load(const T*p){simd<T,N>t;std::copy_n(p,N,t.x);return t;}
template<class T,int N>void block_store(T*p,simd<T,N> v){std::copy_n(v.x,N,p);}
template<int N>simd<float,N>inv(simd<float,N>v){for(auto &x:v.x)x=1.f/x;return v;}
template<int N>simd<float,N>exp(simd<float,N>v){for(auto &x:v.x)x=std::exp(x);return v;}
template<int N>simd<float,N>log(simd<float,N>v){for(auto &x:v.x)x=std::log(x);return v;}
template<int N>simd<float,N>div_ieee(simd<float,N>x,simd<float,N>y){for(int i=0;i<N;++i)x[i]/=y[i];return x;}
template<class T,int N,class F>T reduce(simd<T,N>v,F combine){
  static_assert(N>0&&(N&(N-1))==0);
  for(int i=N/2;i>0;i/=2)for(int j=0;j<i;++j)v[j]=combine(v[j],v[j+i]);
  return v[0];
}
}
}
namespace arc_dg2 {
template<class V>V sqrt_norm(V v){for(auto &x:v.x)x=std::sqrt(x);return v;}
}
namespace xenithium::kernels {
using gdn_bf16=BF;
constexpr int kGdnAbHeads=4,kGdnAbManyRowsBlock=4,kGdnAbBigRowsBlock=8,kGdnAbBigHeads=4;
constexpr int kSegSlot=0,kSegParity=1,kSegPos=2;
struct DenseWeights {int n;};
struct W4Mat {};
struct GdnScanScratch{};
struct PfA8{};
struct GdnTrace{};
struct GdnState {
  float *S=nullptr,*y[2]{},*ab[2]{};
  BF *win[2]{};
  size_t slot_S=0,slot_win=0,slot_y=0,slot_ab=0;
};
