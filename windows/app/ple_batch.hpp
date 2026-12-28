#pragma once
// Batch sparse PLE reads on Windows. Mode 3 issues independent, aligned
// unbuffered requests. Mode 4 uses the original buffered file objects.
// An unsuccessful batch always drains pending reads, then falls back to
// the model's regular checked gather.
#include <vector>
#include <stdexcept>
#include <array>
namespace arcple {
struct Pending {
  HANDLE event=nullptr;
  OVERLAPPED ov{};
  View* v=nullptr;
  uint64_t off=0;
  DWORD skip=0;
  uint8_t* dst=nullptr;
  Pending():event(CreateEventW(nullptr,TRUE,FALSE,nullptr)){}
  ~Pending(){if(event)CloseHandle(event);}
};
struct Batch {
  static constexpr size_t depth_max=128, page=4096;
  size_t depth;
  std::array<Pending,depth_max> slots{};
  uint8_t* buf=nullptr;
  Batch():depth(std::max(1,knob("S842_PLE_DEPTH",64,static_cast<int>(depth_max)))){
    for(size_t i=0;i<depth;++i)if(!slots[i].event)return;
    buf=static_cast<uint8_t*>(VirtualAlloc(nullptr,depth*page*2,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE));
  }
  ~Batch(){if(buf)VirtualFree(buf,0,MEM_RELEASE);}
  Batch(const Batch&)=delete;
  Batch& operator=(const Batch&)=delete;
  bool submit(size_t i,View& v,uint64_t off,uint8_t* dst)noexcept{
    auto& x=slots[i];
    x.v=&v;x.off=off;x.dst=dst;
    x.skip=mode()==3?static_cast<DWORD>(off%page):0;
    const DWORD count=mode()==3?static_cast<DWORD>(x.skip+rowbytes>page?2*page:page):static_cast<DWORD>(rowbytes);
    const uint64_t pos=off-x.skip;
    x.ov={};
    x.ov.Offset=static_cast<DWORD>(pos);x.ov.OffsetHigh=static_cast<DWORD>(pos>>32);
    x.ov.hEvent=x.event;
    if(!ResetEvent(x.event))return false;
    return ReadFile(v.stream,buf+i*2*page,count,nullptr,&x.ov)!=FALSE||GetLastError()==ERROR_IO_PENDING;
  }
  bool finish(size_t n)noexcept{
    bool ok=true;
    for(size_t i=0;i<n;++i){
      auto& x=slots[i];
      auto& v=*x.v;
      DWORD got=0;
      if(!GetOverlappedResult(v.stream,&x.ov,&got,TRUE)||got<x.skip+rowbytes){
        ++v.fallback;ok=false;continue;
      }
      auto* p=buf+i*2*page+x.skip;
      std::memcpy(x.dst,p,rowbytes);
      v.mapped.fetch_add(1,std::memory_order_relaxed);
      v.remember(x.off,p);
    }
    return ok;
  }
};
// Sparse, read-only file mappings. The prefetch is an OS hint. Check the
// range before issuing it and still guard the actual access against faults.
struct Sparse {
  struct Item { View* v; uint64_t off; uint8_t* dst; };
  struct Range { void* addr; SIZE_T len; };
  using Function=BOOL(WINAPI*)(HANDLE,ULONG_PTR,Range*,ULONG);
  const size_t depth=std::max(1,knob("S842_PLE_DEPTH",128,128));
  std::array<Item,128> rows{};
  std::array<Range,128> ranges{};
  size_t used=0;
  bool finish()noexcept{
    if(used==0)return true;
    if(mode()==6)std::sort(rows.begin(),rows.begin()+used,[](const Item&a,const Item&b){
        return a.v->fd==b.v->fd?a.off<b.off:a.v->fd<b.v->fd;});
    for(size_t i=0;i<used;i++){
      auto& r=rows[i];
      ranges[i]={const_cast<uint8_t*>(r.v->data+r.off),rowbytes};
    }
    static auto hint=reinterpret_cast<Function>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"),"PrefetchVirtualMemory"));
    if(hint && !hint(GetCurrentProcess(),used,ranges.data(),0)){
      static std::atomic_flag warned=ATOMIC_FLAG_INIT;
      if(!warned.test_and_set(std::memory_order_relaxed))
        std::fprintf(stderr,"S842 PLE hint error=%lu, regular guarded read\n",GetLastError());
    }
    for(size_t i=0;i<used;i++){
      auto& r=rows[i];
      if(!safe_read(r.dst,r.v->data+r.off)){++r.v->fallback;return false;}
      ++r.v->mapped;r.v->remember(r.off,r.dst);
    }
    used=0;
    return true;
  }
};
template<class Segs>
inline bool sparse(const Segs& segs,int64_t rows,const int64_t* ids,size_t n,uint8_t* out){
  thread_local Sparse pf;
  pf.used=0;
  for(size_t i=0;i<n;i++){
    const int64_t id=ids[i];
    if(id<0||id>=rows)return false;
    size_t k=segs.size()-1;
    while(k>0 && id<segs[k].first)--k;
    const auto& s=segs[k];
    if(s.fd<0||s.fd>=fdlimit||!views[s.fd]||!views[s.fd]->data||id<s.first)return false;
    auto& v=*views[s.fd];
    uint64_t off=s.offset+static_cast<uint64_t>(id-s.first)*rowbytes;
    if(off>v.length||v.length-off<rowbytes)return false;
    auto* dst=out+i*rowbytes;
    if(!v.hit(off,dst))pf.rows[pf.used++]={&v,off,dst};
    if(pf.used==pf.depth&&!pf.finish())return false;
  }
  if(!pf.finish())return false;
  if(verify()){
    for(size_t i=0;i<n;i++) {
      size_t k=segs.size()-1;
      while(k>0 && ids[i]<segs[k].first)--k;
      const auto& s=segs[k];
      const auto off=s.offset+static_cast<uint64_t>(ids[i]-s.first)*rowbytes;
      uint8_t ref[rowbytes];
      if(::arc_pread(s.fd,ref,rowbytes,static_cast<int64_t>(off))!=rowbytes ||
         std::memcmp(ref,out+i*rowbytes,rowbytes)!=0)
        throw std::runtime_error("S842 PLE sparse verification failed at row "+std::to_string(ids[i]));
      ++views[s.fd]->checked;
    }
  }
  return true;
}
template<class Segs>
inline bool batch(const Segs& segs,size_t bytes,int64_t rows,const int64_t* ids,size_t n,uint8_t* out){
  if(mode()<3||bytes!=rowbytes||segs.empty())return false;
  static const size_t lim=knob("S842_PLE_BATCH_LIMIT",0,65536);
  if(lim && n>lim)return false;
  if(mode()>=5)return sparse(segs,rows,ids,n,out);
  for(const auto& s:segs)
    if(s.fd<0||s.fd>=fdlimit||!views[s.fd]||views[s.fd]->stream==INVALID_HANDLE_VALUE)return false;
  thread_local Batch io;
  if(!io.buf)return false;
  const auto seg=[&](int64_t id)->const auto&{
    size_t k=segs.size()-1;
    while(k>0 && id<segs[k].first)--k;
    return segs[k];
  };
  size_t used=0;
  bool good=true;
  for(size_t i=0;i<n;++i) {
    const int64_t id=ids[i];
    if(id<0||id>=rows){good=false;break;}
    const auto& s=seg(id);
    const uint64_t off=s.offset+static_cast<uint64_t>(id-s.first)*bytes;
    auto& v=*views[s.fd];
    if(off>v.length || v.length-off<bytes){good=false;break;}
    auto* dst=out+i*bytes;
    if(v.hit(off,dst))continue;
    if(!io.submit(used,v,off,dst)){++v.fallback;good=false;break;}
    if(++used==io.depth){
      good=io.finish(used);used=0;
      if(!good)break;
    }
  }
  if(used&&!io.finish(used))good=false;
  if(!good)return false;
  if(verify()){
    for(size_t i=0;i<n;++i) {
      const auto& s=seg(ids[i]);
      const auto off=s.offset+static_cast<uint64_t>(ids[i]-s.first)*bytes;
      uint8_t ref[rowbytes];
      if(::arc_pread(s.fd,ref,rowbytes,static_cast<int64_t>(off))!=rowbytes ||
         std::memcmp(ref,out+i*bytes,bytes)!=0)
        throw std::runtime_error("S842 PLE batch verification failed at row "+std::to_string(ids[i]));
      views[s.fd]->checked.fetch_add(1,std::memory_order_relaxed);
    }
  }
  return true;
}
} // namespace arcple
