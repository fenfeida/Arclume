#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstring>
int main(int argc,char**argv){

  for(auto d:sycl::device::get_devices(sycl::info::device_type::gpu)){
    if(d.get_backend()!=sycl::backend::ext_oneapi_level_zero)continue;
    auto h=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(d);
    ze_device_properties_t p{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
    ze_pci_ext_properties_t pci{ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES};
    ze_device_luid_ext_properties_t id{ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES};
#ifdef _WIN32
    p.pNext=&id;
#endif
    auto r=zeDeviceGetProperties(h,&p);
    auto s=zeDevicePciGetPropertiesExt(h,&pci);
    if(pci.address.domain || pci.address.device || pci.address.function) s=ZE_RESULT_ERROR_INVALID_ARGUMENT;
    std::printf("vendor=%x device=%x api=%x pci=%x bus=%u LUID=",p.vendorId,p.deviceId,r,s,pci.address.bus);
    for(int i=7;i>=0;i--) std::printf("%02x",id.luid.id[i]);
    std::printf(" mem=%llu\n",(unsigned long long)d.get_info<sycl::info::device::global_mem_size>());
  }
  return 0;
}
