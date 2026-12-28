// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include "copy201.hpp"
namespace q4copy {
constexpr auto lz=sycl::backend::ext_oneapi_level_zero;
struct Ticket {
 ze_event_handle_t ev{};
};
struct Tickets {
 ze_event_pool_handle_t pool{};
 std::vector<Ticket> v;
 Tickets(sycl::device d,sycl::context c,int n):v(n){
   auto dev=sycl::get_native<lz>(d);
   ze_event_pool_desc_t desc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
   desc.count=n;desc.flags=ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
   check(zeEventPoolCreate(sycl::get_native<lz>(c),&desc,1,&dev,&pool));
   for(int i=0;i<n;i++){
    ze_event_desc_t event{ZE_STRUCTURE_TYPE_EVENT_DESC};event.index=i;
    event.signal=ZE_EVENT_SCOPE_FLAG_DEVICE;event.wait=ZE_EVENT_SCOPE_FLAG_DEVICE;
    check(zeEventCreate(pool,&event,&v[i].ev));
   }
 }
 Tickets(const Tickets&)=delete;Tickets&operator=(const Tickets&)=delete;
 ~Tickets(){for(auto x:v)if(x.ev)zeEventDestroy(x.ev);if(pool)zeEventPoolDestroy(pool);}
};
inline sycl::event mark(sycl::queue&q,Ticket t){
 return q.submit([&](sycl::handler&h){
  h.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih){
#ifndef __SYCL_DEVICE_ONLY__
    auto list=std::get<ze_command_list_handle_t>(ih.get_native_queue<lz>());
    check(zeCommandListAppendBarrier(list,t.ev,0,nullptr));
#endif
  });
 });
}
inline sycl::event after(sycl::queue&bcs,Ticket t,void*dst,const void*src,size_t bytes,void*fd,const void*fs){
 return bcs.submit([&](sycl::handler&h){
  h.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih){
#ifndef __SYCL_DEVICE_ONLY__
    auto list=std::get<ze_command_list_handle_t>(ih.get_native_queue<lz>());
    auto native=t.ev;
    check(zeCommandListAppendMemoryCopy(list,dst,src,bytes,nullptr,1,&native));
    check(zeCommandListAppendBarrier(list,nullptr,0,nullptr));
    check(zeCommandListAppendMemoryCopy(list,fd,fs,16,nullptr,0,nullptr));
#endif
  });
 });
}
}
