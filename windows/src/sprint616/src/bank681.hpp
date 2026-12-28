// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <deque>
#include <stdexcept>
#include <utility>
#include <vector>
namespace arc646 {
inline bool enabled(){static const bool v=[](){const char *x=std::getenv("Q4_HIST646");return x&&x[0]=='1'&&x[1]==0;}();return v;}
constexpr int64_t max_tokens=22528;
constexpr size_t slots=3,keep=7,per_card=112u<<20;
// Model::snap_prepin owns the complete allocation. The snapshot and
// archived KV bytes occupy disjoint ranges. No second owner frees the tail.
constexpr size_t pools=slots+1;
constexpr size_t archived=8,live=7,total=archived+live+1;
static_assert(keep<=live && total==16 && slots<pools);
static_assert(pools<12);
inline size_t pad(size_t n) {return (std::max<size_t>(4096,n)+4095u)&~size_t(4095u);}
inline size_t host_bytes(size_t n,size_t i) {
  if(!enabled() || i>=pools)return std::max<size_t>(4096,n);
  if(n>128u*1024*1024)throw std::logic_error("S655 unexpected host snapshot size");
  return pad(n)+per_card;
}
struct Region {
  unsigned char *p=nullptr;
  size_t n=0;
  unsigned char *data() const{return p;}
  size_t size() const{return n;}
};
struct Image{
  struct Point{int64_t pos;int id;};
  int64_t n=0,upto=0;
  int tier=0;
  std::vector<int32_t> prefix;
  std::vector<Point> pts;
  int pool=-1;
  std::array<Region,2> bytes;
};
struct Store{
  const void *owner=nullptr;
  void *model=nullptr;
  bool (*transfer)(void*,Image&,int64_t,bool)=nullptr;
  std::deque<Image> prior;
  uint64_t writes=0,reads=0,recall=0,up=0,down=0;
};
extern thread_local Store store;
}
