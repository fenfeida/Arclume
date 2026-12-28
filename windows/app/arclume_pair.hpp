#pragma once
#include <cstdlib>
#include <cstdio>
// Require the launcher's explicit PCI selection, even when Level Zero enumerates other GPUs.
inline bool arclume_bus(unsigned bus) {
    unsigned a=0,b=0; char extra=0;
    const char* cfg=std::getenv("ARCLUME_PAIR");
    return cfg && std::sscanf(cfg,"%u,%u%c",&a,&b,&extra)==2 && a<256 && b<256 &&
        a!=b && (bus==a || bus==b);
}
