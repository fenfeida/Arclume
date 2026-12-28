// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
// Allocate separate queues for the candidate through the same two-device
// Level Zero context that owns the standard mailboxes. Keep the originals.
#include <dlfcn.h>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>
namespace {
using ArcMap179=void(*)(uint32_t*,uint32_t*,uint32_t*,int,int,sycl::queue*);
inline ArcMap179 getmap179(){
 return reinterpret_cast<ArcMap179>(dlsym(RTLD_DEFAULT,"q4_linkmap179"));
}
template<class Fab,class List>
void setup179(Fab& fab,size_t c,List&mem,uint32_t*key,int ch){
 const char *x=std::getenv("Q4_LINK179");
 if(!x || *x!='1')return;
 const auto fn=getmap179();
 if(!fn||!key||fab.size()!=2||!fab.host_staged()||!std::getenv("XEN_DG2_WIRE_GUARD")||*std::getenv("XEN_DG2_WIRE_GUARD")!='1')
    throw std::runtime_error("Q4_LINK179 requires guarded TP2 host transport");
 constexpr size_t n=2*8*2048*4+4096;
 auto*r=(uint32_t*)fab.alloc_mailbox(c,n);mem.push_back(r);
 auto*t=(uint32_t*)fab.alloc(c,4096);mem.push_back(t);
 if(!r||!t||uintptr_t(r)%128||uintptr_t(t)%4)throw std::runtime_error("Q4_LINK179 alignment");
 auto&q=fab.compute(c);
 q.memset(r,255,n);q.memset(t,0,4096).wait_and_throw();
 fn(key,r,t,int(c),ch,&q);
}
inline void stop179(uint32_t*key,sycl::queue&q) noexcept{
 if(const auto fn=getmap179();fn&&key)fn(key,nullptr,nullptr,-1,-1,&q);
}
}
