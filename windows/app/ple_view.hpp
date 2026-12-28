#pragma once
// File-backed PLE byte rows for Windows. Access only within the lifetime
// of a RowReader's file handles. No generated data or prompts are cached.
#include <windows.h>
#include <io.h>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <memory>
#include <new>
namespace arcple {
constexpr size_t rowbytes=132;
constexpr int fdlimit=8192;
inline int knob(const char*name,int def,int limit) noexcept{
  const auto*s=std::getenv(name);return s?std::clamp(std::atoi(s),0,limit):def;
}
inline int mode(){static const int val=knob("S842_PLE_MAP",0,6);return val;}
inline bool enabled(){return mode()!=0;}
inline bool verify(){static const bool val=knob("S842_PLE_VERIFY",0,1)!=0;return val;}
inline bool serial(size_t n){
  static const size_t cutoff=knob("S842_PLE_SERIAL",enabled()?128:0,4096);
  return n<=cutoff;
}
// Preserve the original retry path if the OS cannot page a mapped extent in.
__declspec(noinline) inline bool safe_read(uint8_t* dst,const uint8_t* p)noexcept{
  __try { std::memcpy(dst,p,rowbytes);return true; }
  __except(GetExceptionCode()==EXCEPTION_IN_PAGE_ERROR?EXCEPTION_EXECUTE_HANDLER:EXCEPTION_CONTINUE_SEARCH){ return false; }
}
struct Slot {
  std::atomic_flag busy=ATOMIC_FLAG_INIT;
  uint8_t cursor=0;
  uint8_t bytes[rowbytes];
  uint64_t key=UINT64_MAX;
};
struct View {
  int fd=-1;
  HANDLE stream=INVALID_HANDLE_VALUE;
  size_t length=0,count=0;
  unsigned ways=1;
  const uint8_t *data=nullptr;
  std::unique_ptr<Slot[]> slots;
  std::atomic<uint64_t> hits{0},mapped{0},fallback{0},checked{0};
  ~View(){
    if(data)UnmapViewOfFile(data);
    if(stream!=INVALID_HANDLE_VALUE)CloseHandle(stream);
  }
  // A set always starts on a multiple of ways. Only its first flag and
  // cursor are used. Misses never hold a spinlock while waiting on I/O.
  Slot* entry(uint64_t off)noexcept{
    return &slots[(((off/rowbytes)*11400714819323198485ull >> 32)%(count/ways))*ways];
  }
  bool hit(uint64_t off,uint8_t* dst)noexcept{
    if(!count)return false;
    Slot* head=entry(off);
    if(head->busy.test_and_set(std::memory_order_acquire))return false;
    for(unsigned i=0;i<ways;++i){
      if(head[i].key!=off)continue;
      std::memcpy(dst,head[i].bytes,rowbytes);
      head->busy.clear(std::memory_order_release);
      hits.fetch_add(1,std::memory_order_relaxed);
      return true;
    }
    head->busy.clear(std::memory_order_release);
    return false;
  }
  void remember(uint64_t off,const uint8_t* src)noexcept{
    if(!count)return;
    Slot* head=entry(off);
    if(head->busy.test_and_set(std::memory_order_acquire))return;
    // Concurrent misses for a repeated row must not evict other entries.
    for(unsigned i=0;i<ways;++i)if(head[i].key==off){
      head->busy.clear(std::memory_order_release);return;
    }
    auto& slot=head[head->cursor];
    std::memcpy(slot.bytes,src,rowbytes);slot.key=off;
    head->cursor=static_cast<uint8_t>((head->cursor+1)%ways);
    head->busy.clear(std::memory_order_release);
  }
  bool fetch(uint64_t off,uint8_t* dst) noexcept{
    if(data)return safe_read(dst,data+off);
    return ::arc_pread(fd,dst,rowbytes,static_cast<int64_t>(off))==rowbytes;
  }
  bool read(uint64_t off,uint8_t* dst) noexcept{
    if(off>length || length-off<rowbytes)return false;
    if(hit(off,dst))return true;
    if(!fetch(off,dst))return false;
    remember(off,dst);
    mapped.fetch_add(1,std::memory_order_relaxed);
    return true;
  }
};
// Construct views before starting workers. Join workers before releasing
// them. A descriptor belongs to exactly one reader while it is open.
inline std::unique_ptr<View> views[fdlimit];
inline void attach(int fd,size_t bytes){
  if(bytes!=rowbytes||!enabled()||fd<0||fd>=fdlimit)return;
  HANDLE file=(HANDLE)_get_osfhandle(fd);
  LARGE_INTEGER length{};
  if(!GetFileSizeEx(file,&length)||length.QuadPart<static_cast<long long>(rowbytes))return;
  std::unique_ptr<View> v(new(std::nothrow) View);
  if(!v)return;
  v->fd=fd;
  if(mode()==3||mode()==4){
    const DWORD flags=FILE_FLAG_OVERLAPPED|(mode()==3?FILE_FLAG_NO_BUFFERING:FILE_FLAG_RANDOM_ACCESS);
    v->stream=ReOpenFile(file,GENERIC_READ,FILE_SHARE_READ,flags);
    if(v->stream==INVALID_HANDLE_VALUE) {
      std::fprintf(stderr,"S842 PLE stream fallback fd=%d error=%lu\n",fd,GetLastError());
    }
  }
  if(mode()==1||mode()>=5){
    HANDLE mapping=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
    if(!mapping)return;
    v->data=static_cast<const uint8_t*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,0));
    CloseHandle(mapping);
    if(!v->data)return;
  }
  v->length=static_cast<size_t>(length.QuadPart);
  // The model has eight PLE shards. The cache budget is for all of them.
  size_t entries=(static_cast<size_t>(knob("S842_PLE_CACHE_MIB",0,512))<<20)/8/sizeof(Slot);
  v->ways=static_cast<unsigned>(std::max(1,knob("S842_PLE_WAYS",1,8)));
  entries-=entries%v->ways;
  if(entries){
    v->slots.reset(new(std::nothrow) Slot[entries]);
    if(v->slots)v->count=entries;
  }
  std::fprintf(stderr,"S842 PLE map fd=%d bytes=%zu slots=%zu mode=%d compare=%d ways=%u\n",fd,v->length,v->count,mode(),int(verify()),v->ways);
  views[fd]=std::move(v);
}
inline void release(int fd){
  if(fd<0||fd>=fdlimit||!views[fd])return;
  auto &v=*views[fd];
  std::fprintf(stderr,"S842 PLE exit fd=%d mapped=%llu hits=%llu fallback=%llu checked=%llu\n",
     fd,v.mapped.load(),v.hits.load(),v.fallback.load(),v.checked.load());
  views[fd].reset();
}
inline int read(int fd,size_t bytes,uint64_t off,uint8_t* dst){
  if(bytes!=rowbytes||fd<0||fd>=fdlimit||!views[fd])return 0;
  auto &v=*views[fd];
  if(!v.read(off,dst)){v.fallback.fetch_add(1,std::memory_order_relaxed);return 0;}
  if(verify()){
    uint8_t ref[rowbytes];
    if(::arc_pread(fd,ref,rowbytes,static_cast<int64_t>(off))!=rowbytes||std::memcmp(dst,ref,rowbytes)!=0)
       return -1;
    v.checked.fetch_add(1,std::memory_order_relaxed);
  }
  return 1;
}
} // namespace arcple
#include "ple_batch.hpp"
