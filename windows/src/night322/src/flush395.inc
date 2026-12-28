// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Submit the second in-order list concurrently. Both flushes finish before
// the first wait and all waits still complete before any consumer can run.
#include <atomic>
#include <exception>
#include <thread>
#include <memory>
#include <stdexcept>
class Submit395 {
  sycl::queue *peer;
  std::exception_ptr error;
  std::atomic<unsigned> state{0};
  std::thread worker;
  void run() noexcept {
    for(;;){
      state.wait(0,std::memory_order_acquire);
      if(state.load(std::memory_order_acquire)==2)return;
      try{peer->khr_flush();}
      catch(...){error=std::current_exception();}
      state.store(0,std::memory_order_release);
      state.notify_one();
    }
  }
public:
  Submit395(sycl::queue &q):peer(&q),worker([this](){run();}){}
  Submit395(const Submit395&)=delete;
  ~Submit395(){
    state.store(2,std::memory_order_release);
    state.notify_one();
    worker.join();
  }
  void flush(sycl::queue &first){
    if(state.load(std::memory_order_acquire)!=0||&first==peer)throw std::logic_error("S395 queue order");
    state.store(1,std::memory_order_release);
    state.notify_one();
    std::exception_ptr err;
    try{first.khr_flush();}
    catch(...){err=std::current_exception();}
    state.wait(1,std::memory_order_acquire);
    if(err)std::rethrow_exception(err);
    if(error)std::rethrow_exception(error);
  }
};
