#include "win_io.hpp"
#include <windows.h>
#include <psapi.h>
#include "win_retry.hpp"
#include <filesystem>
#include <string>
#include <algorithm>
#include <cstring>
#include <cstdio>
namespace fs=std::filesystem;
namespace {
std::wstring wide(const char *s){
 if(!s||!*s)return {};
 int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s,-1,nullptr,0);
 if(n<1)return {};
 std::wstring w(n,0);MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s,-1,w.data(),n);
 w.pop_back();return w;
}
HANDLE native(int fd){return (HANDLE)_get_osfhandle(fd);}
struct IoEvent{ HANDLE h=CreateEventW(nullptr,TRUE,FALSE,nullptr);~IoEvent(){if(h)CloseHandle(h);} };
ssize_t at(int fd,void* data,size_t size,int64_t off,bool write){
 if(!size)return 0;
 if(off<0){errno=EINVAL;return -1;}
 thread_local IoEvent signal;
 auto h=native(fd);
 if(h==INVALID_HANDLE_VALUE || !signal.h){errno=EBADF;return -1;}
 const DWORD count=static_cast<DWORD>(std::min<size_t>(size,64u<<20));
 if(uint64_t(off)>uint64_t(INT64_MAX)-uint64_t(count-1)){errno=EINVAL;return -1;}
 const auto op=[&](DWORD at,DWORD ask,DWORD& n)->DWORD{
    OVERLAPPED ov{};
    const uint64_t pos=uint64_t(off)+at;
    ov.Offset=static_cast<DWORD>(pos);ov.OffsetHigh=static_cast<DWORD>(pos>>32);ov.hEvent=signal.h;
    auto* dst=static_cast<unsigned char*>(data)+at;
    auto ok=write?WriteFile(h,dst,ask,&n,&ov):ReadFile(h,dst,ask,&n,&ov);
    if(ok)return ERROR_SUCCESS;
    const DWORD e=GetLastError();
    if(e!=ERROR_IO_PENDING)return e?e:ERROR_GEN_FAILURE;
    // Do not reuse the OVERLAPPED, event or destination until completion.
    if(GetOverlappedResult(h,&ov,&n,TRUE))return ERROR_SUCCESS;
    const DWORD done=GetLastError();
    return done?done:ERROR_GEN_FAILURE;
 };
 auto r=s842_io::transfer(count,write,op,[](DWORD ms){Sleep(ms);});
 if(r.first)std::fprintf(stderr,
     "S842 IO op=%s offset=%lld count=%lu got=%lu first_win32=%lu retries=%lu final_win32=%lu\n",
     write?"write":"read",static_cast<long long>(off),count,r.bytes,r.first,r.retries,r.error);
 if(r.error){
    errno=r.error==ERROR_DISK_FULL?ENOSPC:(s842_io::resource(r.error)?ENOMEM:EIO);
    SetLastError(r.error);
    return -1;
 }
 return r.bytes;
}
}
int arc_open(const char* file,int flags,int mode){
 bool wr=flags&(_O_WRONLY|_O_RDWR),dir=flags&O_DIRECTORY;
 DWORD access=(flags&_O_WRONLY)?GENERIC_WRITE:GENERIC_READ|(wr?GENERIC_WRITE:0);
 DWORD how=flags&_O_CREAT?((flags&_O_TRUNC)?CREATE_ALWAYS:OPEN_ALWAYS):OPEN_EXISTING;
 DWORD attr=dir?FILE_FLAG_BACKUP_SEMANTICS:FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS;
 auto h=CreateFileW(wide(file).c_str(),access,FILE_SHARE_READ|(wr?FILE_SHARE_DELETE:0),nullptr,how,attr,nullptr);
 if(h==INVALID_HANDLE_VALUE){errno=GetLastError()==ERROR_ACCESS_DENIED?EACCES:ENOENT;return -1;}
 int fd=_open_osfhandle((intptr_t)h,_O_BINARY|_O_NOINHERIT|(flags&(_O_WRONLY|_O_RDWR)));
 if(fd<0)CloseHandle(h);
 return fd;
}
int arc_close(int fd){return _close(fd);}
ssize_t arc_pread(int fd,void* dst,size_t n,int64_t off){return at(fd,dst,n,off,false);}
ssize_t arc_pwrite(int fd,const void* src,size_t n,int64_t off){return at(fd,const_cast<void*>(src),n,off,true);}
ssize_t arc_read(int fd,void* dst,size_t n){
 int64_t pos=_telli64(fd);auto r=arc_pread(fd,dst,n,pos);
 if(r>0)_lseeki64(fd,pos+r,SEEK_SET);
 return r;
}
ssize_t arc_write(int fd,const void* src,size_t n){
 if(fd<=2)return _write(fd,src,(unsigned)n);
 int64_t pos=_telli64(fd);auto r=arc_pwrite(fd,src,n,pos);
 if(r>0)_lseeki64(fd,pos+r,SEEK_SET);
 return r;
}
int arc_fsync(int fd){return _commit(fd);}
int arc_stat(const char* p,struct _stat64*st){return _wstat64(wide(p).c_str(),st);}
int arc_fstat(int fd,struct _stat64*st){return _fstat64(fd,st);}
int arc_unlink(const char* p){return _wunlink(wide(p).c_str());}
int arc_rename(const char* a,const char* b){
 if(MoveFileExW(wide(a).c_str(),wide(b).c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))return 0;
 errno=EIO;return -1;
}
int arc_mkdir(const char*p,int){return _wmkdir(wide(p).c_str());}
char* arc_realpath(const char*p,char*buf){
 std::error_code ec;auto t=fs::canonical(fs::path(wide(p)),ec).generic_u8string();
 if(ec||t.size()>=PATH_MAX){errno=ENOENT;return nullptr;}
 std::memcpy(buf,t.c_str(),t.size()+1);return buf;
}
struct DIR{fs::directory_iterator it;dirent ent;};
DIR* arc_opendir(const char*p){
 std::error_code ec;fs::directory_iterator it(fs::path(wide(p)),ec);
 if(ec){errno=ENOENT;return nullptr;}return new DIR{it,{}};
}
dirent* arc_readdir(DIR* d){
 if(d->it==fs::directory_iterator())return nullptr;
 auto n=d->it->path().filename().u8string();++d->it;
 if(n.size()>=sizeof d->ent.d_name){errno=ENAMETOOLONG;return nullptr;}
 std::memcpy(d->ent.d_name,n.c_str(),n.size()+1);return &d->ent;
}
int arc_closedir(DIR* d){delete d;return 0;}
int arc_uname(utsname* u){std::strcpy(u->release,"Windows-x64");return 0;}
int arc_setenv(const char*n,const char*v,int replace){
 if(!replace && std::getenv(n))return 0;
 if(!SetEnvironmentVariableA(n,v))return -1;
 return _putenv_s(n,v);
}
void* arc_mmap(void*,size_t n,int,int,int,int64_t){
 void *p=VirtualAlloc(nullptr,n,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
 if(!p){errno=ENOMEM;return MAP_FAILED;}return p;
}
int arc_munmap(void*p,size_t){return VirtualFree(p,0,MEM_RELEASE)?0:-1;}
int arc_mlock(const void*p,size_t n){if(VirtualLock(const_cast<void*>(p),n))return 0;errno=ENOMEM;return -1;}
int arc_munlock(const void*p,size_t n){return VirtualUnlock(const_cast<void*>(p),n)?0:-1;}
int arc_madvise(void*,size_t,int){return 0;}
int arc_posix_fadvise(int,int64_t,int64_t,int){return 0;}
int arc_getrlimit(int,rlimit*r){
 SIZE_T lo,hi;if(!GetProcessWorkingSetSize(GetCurrentProcess(),&lo,&hi))return -1;
 r->rlim_cur=lo;r->rlim_max=hi;return 0;
}
void arc_affinity(int n){if(n>=0&&n<64)SetThreadAffinityMask(GetCurrentThread(),DWORD_PTR(1)<<n);}
bool arc_phys(uint64_t &total,uint64_t &free){
 MEMORYSTATUSEX m{};m.dwLength=sizeof m;if(!GlobalMemoryStatusEx(&m))return false;
 total=m.ullTotalPhys;free=std::min(m.ullAvailPhys,m.ullAvailPageFile);return true;
}
uint64_t arc_rss(){PROCESS_MEMORY_COUNTERS m{};return GetProcessMemoryInfo(GetCurrentProcess(),&m,sizeof m)?m.WorkingSetSize:0;}
unsigned arc_threads(){return GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);}
int arc_backtrace(void**f,int n){return CaptureStackBackTrace(1,n,f,nullptr);}
void arc_backtrace_print(void**f,int n,int){for(int i=0;i<n;++i)std::fprintf(stderr," %p\n",f[i]);}
extern "C" void* s842_find(const char* n){return reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(nullptr),n));}
namespace xenithium {const char* build_rev(){return "S842-win64-q4";}}

#if !defined(S842_PLE_TEST)
#pragma comment(linker, "/EXPORT:q4_execute411")
#pragma comment(linker, "/EXPORT:q4_key359")
#pragma comment(linker, "/EXPORT:q4_linkmap179")
#pragma comment(linker, "/EXPORT:q4_prepare411")
#pragma comment(linker, "/EXPORT:q4_send842")
#pragma comment(linker, "/EXPORT:q4_shadow170")
#pragma comment(linker, "/EXPORT:q4_switch236")
#pragma comment(linker, "/EXPORT:q4_switch293")
#endif