// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>
struct Ring306{
  uint32_t *plane[10]{};
};
using Overlay306=void(*)(sycl::queue*,Ring306,const uint32_t*,uint32_t*,const int32_t*,int,int,int,int,int,bool);
