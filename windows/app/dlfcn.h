#pragma once
// Windows build: all RTLD_NEXT links have compile-time bridges in prepare.py.
// Only the optional C entry points in this executable are queried.
#define RTLD_DEFAULT nullptr
extern "C" void *s842_find(const char *);
static inline void* dlsym(void*, const char *name){ return s842_find(name); }
