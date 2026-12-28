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
constexpr size_t slots=3,keep=2,per_card=112u<<20;
struct Image{
  struct Point{int64_t pos;int id;};
  int64_t n=0,upto=0;
  int tier=0;
  std::vector<int32_t> prefix;
  std::vector<Point> pts;
  std::array<std::vector<unsigned char>,2> bytes;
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
