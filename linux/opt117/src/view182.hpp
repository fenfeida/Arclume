// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include <algorithm>
#include <atomic>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
namespace q4view182 {
struct Region {
 int fd=-1;
 const uint8_t* base=nullptr;
 struct stat st{};
 size_t size=0;
 bool same()const{
  struct stat z{};
  return !fstat(fd,&z)&&z.st_size==st.st_size&&z.st_mtim.tv_sec==st.st_mtim.tv_sec&&z.st_mtim.tv_nsec==st.st_mtim.tv_nsec;
 }
 bool open(int file){
   if(base)return true;
   fd=file;
   if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_size<=0)return false;
   size=size_t(st.st_size);
   void *p=::mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
   if(p==MAP_FAILED)return false;
   base=(const uint8_t*)p;
   (void)madvise(p,size,MADV_RANDOM);
   (void)madvise(p,size,MADV_DONTDUMP);
   return true;
 }
 ~Region(){if(base)munmap((void*)base,size);}
};
struct Set {
 std::map<int,Region> f;
 std::array<const uint8_t*,128> data{};
 int64_t span=0,rows=0;
 uint64_t calls=0,looked=0,checked=0;
 template<class Segs>
 bool init(const Segs&s,int64_t total){
    span=s.at(0).rows;rows=total;
    if(span<=0||span>50000000)return false;
    for(size_t i=0;i<s.size();i++){
      const auto &v=s[i];
      auto &r=f[v.fd];
      if(v.first!=int64_t(i)*span||v.rows<=0||v.rows>span||(i+1<s.size()&&v.rows!=span)||!r.open(v.fd))return false;
      if(v.offset>r.size||uint64_t(v.rows)>(r.size-v.offset)/132)return false;
      data[i]=r.base+v.offset;
    }
    return f.size()==8&&s.back().first+s.back().rows==rows;
 }
 template<size_t N>void use(const int64_t*ids,size_t n,uint8_t*dst){
    for(auto &[_,r]:f)if(!r.same())throw std::runtime_error("PLE weights changed while running");
    // Work on small chunks. Prefetch the next independent lines before copying.
    std::array<const uint8_t*,N> p;
    for(size_t i=0;i<n;i+=N){
      auto z=std::min(N,n-i);
      for(size_t j=0;j<z;j++){
        auto id=ids[i+j];if(id<0||id>=rows)throw std::runtime_error("Q4_182 invalid PLE id");
        size_t k=id/span;
        p[j]=data[k]+(id-k*span)*132;
        __builtin_prefetch(p[j]);__builtin_prefetch(p[j]+64);__builtin_prefetch(p[j]+128);
      }
      for(size_t j=0;j<z;j++)memcpy(dst+132*(i+j),p[j],132);
    }
    ++calls;looked+=n;
 }
 ~Set(){if(calls)std::fprintf(stderr,"Q4_VIEW182 gathers=%lu rows=%lu checked=%lu\n",calls,looked,checked);}
};
inline std::map<const void*,std::unique_ptr<Set>> views;
inline std::mutex mu;
template<class Segs>void init(const void*k,const Segs&seg,size_t width,int64_t rows){
 if(!getenv("Q4_VIEW182")||*getenv("Q4_VIEW182")!='1'||width!=132||seg.size()!=128)return;
 auto g=std::make_unique<Set>();
 if(!g->init(seg,rows)){std::fprintf(stderr,"Q4_VIEW182 using pread fallback\n");return;}
 std::lock_guard<std::mutex> lock(mu);views[k]=std::move(g);
 std::fprintf(stderr,"Q4_VIEW182 read-only maps ready\n");
}
inline void release(const void*k){std::lock_guard<std::mutex> lock(mu);views.erase(k);}
inline Set* get(const void*k){std::lock_guard<std::mutex> lock(mu);auto it=views.find(k);return it==views.end()?nullptr:it->second.get();}
}
