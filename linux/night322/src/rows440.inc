// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Host-only cache for immutable bundles of eight PLE rows. Call only after
// the reader checks all ids; no model state, token identity or draft path.
#include <array>
#include <memory>
#include <cstdint>
#include <cstring>
template<unsigned Bits>
struct Bundles440 {
  static_assert(Bits>=10 && Bits<=17);
  static constexpr unsigned count=1u<<Bits, width=8, bytes=132, stride=width*bytes;
  struct alignas(64) Line{
    uint32_t keys[width];
    uint8_t data[stride];
  };
  static_assert(sizeof(Line)==1088);
  std::unique_ptr<Line[]> lines{new Line[count]};
  std::array<uint8_t,count> valid{};
  uint64_t hits=0,misses=0;
  static constexpr uint32_t slot(int64_t id)noexcept{return (uint32_t(id)*2654435769u)>>(32-Bits);}
  template<class Read>
  void gather(const int64_t *ids,size_t n,uint8_t *out,Read read){
    if(n==0 || n>128 || n%width){read(ids,n,out);return;}
    // Identity is the full set of 8 uint32 row numbers, never the hash.
    std::array<int64_t,128> missing;
    std::array<uint32_t,16> miss_pos;
    std::array<uint8_t,128*bytes> result;
    uint32_t m=0;
    for(uint32_t at=0;at<n;at+=width){
      const uint32_t i=slot(ids[at]);
      bool same=valid[i];
      const auto& l=lines[i];
      if(same)for(unsigned j=0;j<width;j++)same &= l.keys[j]==ids[at+j];
      if(same){
        std::memcpy(out+at*bytes,l.data,stride);hits++;
      }else{
        miss_pos[m]=at;
        std::memcpy(missing.data()+m*width,ids+at,width*sizeof(int64_t));m++;
      }
    }
    if(!m)return;
    read(missing.data(),m*width,result.data());
    misses+=m;
    for(uint32_t q=0;q<m;q++){
      const uint32_t at=miss_pos[q],i=slot(ids[at]);
      auto& l=lines[i];
      std::memcpy(out+at*bytes,result.data()+q*stride,stride);
      std::memcpy(l.data,result.data()+q*stride,stride);
      for(unsigned j=0;j<width;j++)l.keys[j]=uint32_t(ids[at+j]);
      valid[i]=1;
    }
  }
};
