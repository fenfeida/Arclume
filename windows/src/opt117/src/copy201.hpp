// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <stdexcept>
#include <vector>
#include <cstdio>
namespace q4copy {
inline void check(ze_result_t v){
 if(v!=ZE_RESULT_SUCCESS)throw std::runtime_error("BCS Level Zero error "+std::to_string(uint32_t(v)));
}
inline sycl::queue create(sycl::device d,sycl::context c) {
 constexpr auto L0=sycl::backend::ext_oneapi_level_zero;
 auto dev=sycl::get_native<L0>(d);
 auto ctx=sycl::get_native<L0>(c);
 uint32_t n=0;
 check(zeDeviceGetCommandQueueGroupProperties(dev,&n,nullptr));
 std::vector<ze_command_queue_group_properties_t> props(n,{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
 check(zeDeviceGetCommandQueueGroupProperties(dev,&n,props.data()));
 for(uint32_t ord=0;ord<n;ord++){
  auto f=props[ord].flags;
  if(!props[ord].numQueues||!(f&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY)||(f&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))continue;
  ze_command_queue_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
  desc.flags=ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  desc.mode=ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;desc.ordinal=ord;desc.index=0;
  ze_command_list_handle_t handle{};
  check(zeCommandListCreateImmediate(ctx,dev,&desc,&handle));
  using input_t=sycl::backend_input_t<L0,sycl::queue>;
  input_t args{handle,d,sycl::ext::oneapi::level_zero::ownership::transfer,sycl::property_list{sycl::property::queue::in_order{}}};
  sycl::queue out=sycl::make_queue<L0>(args,c);
  const auto id=sycl::get_native<L0>(out);
  if(!out.is_in_order()||!std::holds_alternative<ze_command_list_handle_t>(id)||std::get<ze_command_list_handle_t>(id)!=handle)
    throw std::runtime_error("BCS queue interop mismatch");
  std::fprintf(stderr,"Q4_BCS201 using dedicated L0 copy engine %u,0\n",ord);
  return out;
 }
 throw std::runtime_error("no dedicated copy engine");
}
}
