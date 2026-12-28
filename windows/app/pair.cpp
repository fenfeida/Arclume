#include <windows.h>
#include <dxgi1_4.h>
#include <thread>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <cstring>
#pragma comment(lib,"dxgi.lib")
// Arclume accepts 16 GB A770 boards from any vendor. The loader checks both PCI buses.
bool arc_is_16gb(const unsigned char* id){
 LUID luid{};
 std::memcpy(&luid,id,sizeof(luid));
 IDXGIFactory1 *fac=nullptr;
 if(FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))))return false;
 bool ok=false;
 for(UINT i=0;;++i){
  IDXGIAdapter1*ad=nullptr;
  if(FAILED(fac->EnumAdapters1(i,&ad)))break;
  DXGI_ADAPTER_DESC1 d{};auto hr=ad->GetDesc1(&d);
  ad->Release();
  if(FAILED(hr)||std::memcmp(&luid,&d.AdapterLuid,sizeof luid))continue;
  ok=d.VendorId==0x8086&&d.DeviceId==0x56a0&&d.DedicatedVideoMemory>=15ULL*1024*1024*1024;
  std::fprintf(stderr,"S842 adapter %08x:%08x subsystem=%08x VRAM=%.2f GiB accepted=%d\n",
    unsigned(luid.HighPart),unsigned(luid.LowPart),d.SubSysId,d.DedicatedVideoMemory/1073741824.,int(ok));
  break;
 }
 fac->Release();
 return ok;
}
namespace {
struct Events {
 HANDLE finish=nullptr,stop=nullptr;
 std::thread th;
 ~Events(){join();}
 void join(){
   if(th.joinable()){SetEvent(finish);th.join();}
   if(finish)CloseHandle(finish);
   if(stop)CloseHandle(stop);
   finish=stop=nullptr;
 }
} events;
}
// A launcher can request orderly shutdown without a console attached. The
// server's normal stop path drains requests and checks all six link rings.
void arc_watch_stop(void(*stop)(int)){
 auto name=L"Local\\S842_Stop_"+std::to_wstring(GetCurrentProcessId());
 events.stop=CreateEventW(nullptr,TRUE,FALSE,name.c_str());
 events.finish=CreateEventW(nullptr,TRUE,FALSE,nullptr);
 if(!events.stop||!events.finish)throw std::runtime_error("failed to create S842 stop event");
 events.th=std::thread([stop]{
  HANDLE hs[2]={events.finish,events.stop};
  if(WaitForMultipleObjects(2,hs,FALSE,INFINITE)==WAIT_OBJECT_0+1)stop(0);
 });
}
void arc_watch_done(){events.join();}