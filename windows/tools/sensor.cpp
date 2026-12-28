#include <windows.h>
#include "igcl_api.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
double readItem(ctl_oc_telemetry_item_t x){
 if(!x.bSupported)return -1;
 switch(x.type){
 case CTL_DATA_TYPE_DOUBLE:return x.value.datadouble;
 case CTL_DATA_TYPE_UINT64:return double(x.value.datau64);
 case CTL_DATA_TYPE_INT32:return x.value.data32;
 case CTL_DATA_TYPE_UINT32:return x.value.datau32;
 case CTL_DATA_TYPE_FLOAT:return x.value.datafloat;
 default:return -2;}
}
#ifdef S842_SENSOR_DETAIL
extern bool arc_is_16gb(const unsigned char*);
#endif
int main(int argc,char**argv){
#ifdef S842_SENSOR_DETAIL
 if(argc!=3 || !argv[1][0])return 1;
#endif
 auto lib=LoadLibraryExW(L"ControlLib.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
 if(!lib)return 2;
 #define API(n) auto n=(decltype(&::n))GetProcAddress(lib,#n);if(!n){fprintf(stderr,"missing " #n);return 3;}
 API(ctlInit) API(ctlEnumerateDevices) API(ctlGetDeviceProperties) API(ctlPowerTelemetryGet) API(ctlClose) API(ctlEnumTemperatureSensors) API(ctlTemperatureGetProperties) API(ctlTemperatureGetState) API(ctlEnumFans) API(ctlFanGetState)
#ifdef S842_SENSOR_DETAIL
 auto pciState=reinterpret_cast<decltype(&::ctlPciGetState)>(GetProcAddress(lib,"ctlPciGetState"));
 auto pciProp=reinterpret_cast<decltype(&::ctlPciGetProperties)>(GetProcAddress(lib,"ctlPciGetProperties"));
#endif
 ctl_init_args_t a={}; a.Size=sizeof(a);a.AppVersion=CTL_MAKE_VERSION(1,0);a.flags=CTL_INIT_FLAG_USE_LEVEL_ZERO;
 ctl_api_handle_t h=nullptr;auto rc=ctlInit(&a,&h);if(rc){fprintf(stderr,"init %x\n",rc);return 4;}
 uint32_t n=0;if(ctlEnumerateDevices(h,&n,nullptr))return 5;
 std::vector<ctl_device_adapter_handle_t> ds(n);if(ctlEnumerateDevices(h,&n,ds.data()))return 6;
 for(auto d:ds){
  LUID id={};ctl_device_adapter_properties_t p={};p.Size=sizeof(p);p.pDeviceID=&id;p.device_id_size=sizeof(id);
  if(ctlGetDeviceProperties(d,&p))continue;
  char s[32];sprintf_s(s,"%08x:%08x",id.HighPart,id.LowPart);
  if(p.pci_device_id!=0x56a0 || (argc>1 && strcmp(s,argv[1])))continue;
#ifdef S842_SENSOR_DETAIL
  if(!arc_is_16gb(reinterpret_cast<const unsigned char*>(&id)))return 8;
  ctl_pci_properties_t caps={};caps.Size=sizeof(caps);caps.maxSpeed.Size=sizeof(caps.maxSpeed);caps.address.Size=sizeof(caps.address);
  const bool haveCaps=pciProp && !pciProp(d,&caps);
  bool telemetryV1=true;
#endif
  uint32_t nt=0;ctlEnumTemperatureSensors(d,&nt,nullptr);
  std::vector<ctl_temp_handle_t> ts(nt);
  if(nt && ctlEnumTemperatureSensors(d,&nt,ts.data()))nt=0;
  uint32_t nf=0;ctlEnumFans(d,&nf,nullptr);
  std::vector<ctl_fan_handle_t> fs(nf);
  if(nf && ctlEnumFans(d,&nf,fs.data()))nf=0;
  int misses=0; for(int i=0;i<(argc>2?atoi(argv[2]):1);i++){
   ctl_power_telemetry_t t={};t.Size=sizeof(t);
#ifdef S842_SENSOR_DETAIL
   t.Version=telemetryV1?1:0;
#endif
   rc=ctlPowerTelemetryGet(d,&t);
#ifdef S842_SENSOR_DETAIL
   if(rc&&telemetryV1){
     telemetryV1=false;t={};t.Size=sizeof(t);rc=ctlPowerTelemetryGet(d,&t);
   }
#endif
   if(rc){fprintf(stderr,"telemetry %x\n",rc);return 7;}
   if(!i)fprintf(stderr,"%s units clock/temp/vram/fan/energy/time %d %d %d %d %d %d\n",s,t.gpuCurrentClockFrequency.units,t.gpuCurrentTemperature.units,t.vramCurrentTemperature.units,t.fanSpeed[0].units,t.gpuEnergyCounter.units,t.timeStamp.units);
   double core=readItem(t.gpuCurrentTemperature),mem=readItem(t.vramCurrentTemperature);
   for(unsigned k=0;k<nt;k++){
    ctl_temp_properties_t prop={};prop.Size=sizeof(prop);double temp=0;
    if(ctlTemperatureGetProperties(ts[k],&prop)||ctlTemperatureGetState(ts[k],&temp))continue;
    if(!i)fprintf(stderr,"sensor %d %.1f\n",prop.type,temp);
    if(prop.type==CTL_TEMP_SENSORS_GPU && temp>core)core=temp;
    if(prop.type==CTL_TEMP_SENSORS_MEMORY && temp>mem)mem=temp;
   }
   if(!(core>0 && mem>0) && ++misses<=16){Sleep(100);i--;continue;} misses=0; double rpm=-1;
   for(auto &x:t.fanSpeed)if(readItem(x)>rpm && readItem(x)<10000 && x.units==CTL_UNITS_ANGULAR_SPEED_RPM)rpm=readItem(x);
   for(unsigned k=0;k<nf;k++){int32_t v=-1;if(!ctlFanGetState(fs[k],CTL_FAN_SPEED_UNITS_RPM,&v)&&v<10000&&v>rpm)rpm=v;}
   printf("%s,%.6f,%.1f,%.1f,%.1f,%.0f,%.5f,%d,%d,%d",s,readItem(t.timeStamp),readItem(t.gpuCurrentClockFrequency)>3500?-1:readItem(t.gpuCurrentClockFrequency),core,mem,rpm,readItem(t.gpuEnergyCounter),t.gpuPowerLimited,t.gpuTemperatureLimited,t.gpuCurrentLimited);
#ifdef S842_SENSOR_DETAIL
   ctl_pci_state_t state={};state.Size=sizeof(state);state.speed.Size=sizeof(state.speed);
   const bool haveState=pciState && !pciState(d,&state);
   if(i==0)fprintf(stderr,"v1=%d pci=%d caps=%d VRAM clock/r/w global/render/effective units %d %d %d %d %d %d\n",
       int(telemetryV1),int(haveState),int(haveCaps),t.vramCurrentClockFrequency.units,t.vramReadBandwidthCounter.units,
       t.vramWriteBandwidthCounter.units,t.globalActivityCounter.units,t.renderComputeActivityCounter.units,t.gpuEffectiveClock.units);
   printf(",%d,%d,%d,%d,%d,%.3f,%.3f,%.6f,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%d",
      haveState?state.speed.gen:-1,haveState?state.speed.width:-1,
      haveCaps?caps.maxSpeed.gen:-1,haveCaps?caps.maxSpeed.width:-1,haveCaps?int(caps.resizable_bar_enabled):-1,
      readItem(t.vramCurrentClockFrequency),readItem(t.vramCurrentEffectiveFrequency),
      readItem(t.globalActivityCounter),readItem(t.renderComputeActivityCounter),readItem(t.gpuEffectiveClock),
      readItem(t.vramReadBandwidthCounter),readItem(t.vramWriteBandwidthCounter),readItem(t.vramReadBandwidth),readItem(t.vramWriteBandwidth),
      int(t.gpuUtilizationLimited),int(t.vramTemperatureLimited),int(t.vramPowerLimited),int(t.vramUtilizationLimited));
#endif
   printf("\n");
   fflush(stdout);Sleep(200);
  }
 }
 ctlClose(h);
}
