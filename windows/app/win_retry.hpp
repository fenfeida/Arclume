#pragma once
#include <windows.h>
#include <algorithm>
#include <cstdint>

// Only the resource-pressure errors of completed reads qualify. No disk,
// permission, data, cancellation or write failure is retried. The caller
// remains responsible for checking EOF against its logical tensor size.
namespace s842_io {
struct Result {
    DWORD bytes=0,error=ERROR_SUCCESS,first=ERROR_SUCCESS,retries=0;
};
inline bool resource(DWORD e) {
    switch(e){
    case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY:
    case ERROR_NOT_ENOUGH_QUOTA: case ERROR_NO_SYSTEM_RESOURCES:
    case ERROR_NONPAGED_SYSTEM_RESOURCES: case ERROR_PAGED_SYSTEM_RESOURCES:
    case ERROR_WORKING_SET_QUOTA: case ERROR_PAGEFILE_QUOTA:
    case ERROR_COMMITMENT_LIMIT: case ERROR_INVALID_USER_BUFFER:
        return true;
    default:
        return false;
    }
}

template<class Transfer,class Pause>
inline Result transfer(DWORD want,bool write,Transfer once,Pause pause){
    Result r;
    // One OS operation on the normal path, same 64 MiB limit as arc_pread.
    // If a large read failed, shrink only this read, finish all its pieces,
    // and keep a single retry budget for the entire original request.
    const DWORD limit=want>=256u*1024?4u:2u;
    DWORD cap=want;
    while(r.bytes<want){
        const DWORD ask=std::min(cap,want-r.bytes);
        DWORD n=0;
        const DWORD e=once(r.bytes,ask,n);
        if(!e){
            if(n>ask){r.error=ERROR_INVALID_DATA;return r;}
            r.bytes+=n;
            if(n<ask||write)return r;
            continue;
        }
        if(!write && e==ERROR_HANDLE_EOF)return r;
        if(!r.first)r.first=e;
        if(write||!resource(e)||r.retries>=limit){r.error=e;return r;}
        const DWORD delay=1u<<(r.retries*2);
        const DWORD smaller=r.retries==0?(1u<<20):(r.retries==1?(1u<<18):(1u<<16));
        cap=std::min(cap,smaller);
        ++r.retries;
        pause(delay);
    }
    return r;
}
}
