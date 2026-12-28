#pragma once
// Host-only Win32 shims shared by checkpoint, prefill and model unit readers.
#include <cstdint>
#include <cstddef>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#include <malloc.h>
#include <direct.h>

using ssize_t=std::ptrdiff_t;
#ifndef O_CLOEXEC
#define O_CLOEXEC _O_NOINHERIT
#endif
// Windows uses buffered I/O and a separate OVERLAPPED per thread. Shard offsets
// are always 64-bit, including at offsets beyond the 2 GiB CRT boundary.
#define O_DIRECT 0x01000000
#define O_DIRECTORY 0x02000000
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_DONTNEED 2
#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_PRIVATE 1
#define MAP_ANONYMOUS 2
#define MAP_FAILED reinterpret_cast<void*>(intptr_t(-1))
#define MADV_HUGEPAGE 14
#define S_ISDIR(m) (((m)&_S_IFMT)==_S_IFDIR)
#define S_ISREG(m) (((m)&_S_IFMT)==_S_IFREG)
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
struct utsname {char release[128];};
struct rlimit {uint64_t rlim_cur,rlim_max;};
#define RLIMIT_MEMLOCK 8
#define RLIM_INFINITY UINT64_MAX
struct dirent{char d_name[1024];};
struct DIR;
int arc_open(const char*,int,int=0600);
int arc_close(int);
ssize_t arc_pread(int,void*,size_t,int64_t);
ssize_t arc_pwrite(int,const void*,size_t,int64_t);
ssize_t arc_read(int,void*,size_t);
ssize_t arc_write(int,const void*,size_t);
int arc_fsync(int);
int arc_stat(const char*,struct _stat64*);
int arc_fstat(int,struct _stat64*);
int arc_unlink(const char*);
int arc_rename(const char*,const char*);
int arc_mkdir(const char*,int);
char *arc_realpath(const char*,char*);
DIR* arc_opendir(const char*);
dirent* arc_readdir(DIR*);
int arc_closedir(DIR*);
int arc_uname(utsname*);
int arc_setenv(const char*,const char*,int);
int arc_getrlimit(int,rlimit*);
void *arc_mmap(void*,size_t,int,int,int,int64_t);
int arc_munmap(void*,size_t);
int arc_mlock(const void*,size_t);
int arc_munlock(const void*,size_t);
int arc_madvise(void*,size_t,int);
int arc_posix_fadvise(int,int64_t,int64_t,int);
void arc_affinity(int);
bool arc_phys(uint64_t&,uint64_t&);
uint64_t arc_rss();
unsigned arc_threads();
int arc_backtrace(void**,int);
void arc_backtrace_print(void**,int,int);
