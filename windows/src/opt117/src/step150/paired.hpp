// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include <atomic>
#include <thread>
#include <exception>
#include <cstdlib>
// Only the serving thread owns this object. Both submissions complete on
// the host before it advances a graph parity or destroys a closure.
// The helper parks between calls, including during device execution.
namespace paired150 {
struct Worker {
  std::atomic<unsigned> phase{0};
  void (*run)(void*) = nullptr;
  void *arg = nullptr;
  std::exception_ptr failure;
  std::thread helper;
  void wait(unsigned from){
    for (int spin=0;spin<128;++spin) {
      if(phase.load(std::memory_order_acquire)!=from)return;
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
      __builtin_ia32_pause();
#endif
    }
    phase.wait(from,std::memory_order_acquire);
  }
  Worker():helper([this]{
    for(;;){
      wait(0);
      if(phase.load(std::memory_order_acquire)==2)return;
      try { run(arg); } catch(...){failure=std::current_exception();}
      phase.store(0,std::memory_order_release);phase.notify_one();
    }
  }) {}
  ~Worker(){phase.store(2,std::memory_order_release);phase.notify_one();helper.join();}
  template<class F> void both(F &f){
    failure=nullptr;
    arg=&f;
    run=[](void *p){(*static_cast<F*>(p))(1);};
    phase.store(1,std::memory_order_release);phase.notify_one();
    std::exception_ptr self;
    try{f(0);}catch(...){self=std::current_exception();}
    wait(1);
    if(self)std::rethrow_exception(self);
    if(failure)std::rethrow_exception(failure);
  }
};
inline Worker &worker(){static thread_local Worker w;return w;}
inline int mode(){
 static int m=[](){const char *p=std::getenv("Q4_PAIR150");return p?std::atoi(p):0;}();
 return m;
}
template<class F> void submit(int n,int flag,F f){
 if(n==2 && (mode() & flag)){worker().both(f);return;}
 for(int i=0;i<n;++i)f(i);
}
}
