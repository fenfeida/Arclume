// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Fixed-size host cache for immutable model records. Owner lifetime equals
// the RowReader lifetime. No sequence state, decoded tokens or prefix KV here.
#include <memory>
#include <cstdint>
#include <cstdlib>
namespace {
struct Rows400 {
  using clock=std::chrono::steady_clock;
  static constexpr size_t B=132, slots=1u<<17;
  struct Tag {uint32_t row, pending;};
  std::vector<Tag> tags=std::vector<Tag>(slots,Tag{~0u,~0u});
  std::unique_ptr<uint8_t[]> records{new uint8_t[slots*B]};
  std::vector<uint32_t> where;
  std::vector<int64_t> need;
  std::vector<uint8_t> result, reference;
  uint64_t calls[2]{},rows[2]{},miss[2]{},repeat[2]{},checked[2]{};
  double ms[2]{},ms_base[2]{};
  bool audit=std::getenv("Q4_ROWS400_CHECK")!=nullptr;
  static size_t hash(uint32_t r) noexcept {return uint32_t(r*2654435769u)>>(32-17);}
  Rows400(){
    std::fprintf(stderr,"Q4_ROWS400 immutable slots=%zu bytes=%zu audit=%d\n",slots,slots*B,int(audit));
  }
  ~Rows400(){
    for(int i=0;i<2;i++)std::fprintf(stderr,"Q4_ROWS400 group=%d calls=%llu rows=%llu miss=%llu repeat=%llu ms=%.3f checked=%llu original=%.3f\n",
      i,(unsigned long long)calls[i],(unsigned long long)rows[i],(unsigned long long)miss[i],(unsigned long long)repeat[i],
      ms[i],(unsigned long long)checked[i],ms_base[i]);
  }
  template<class Fn> void run(const int64_t*ids,size_t n,uint8_t*out,Fn gather) {
    const auto start=clock::now();
    const unsigned group=n>128;
    uint64_t dups=0;
    where.resize(n);
    need.clear();
    need.reserve(n);
    for(size_t i=0;i<n;i++){
      const auto id=uint32_t(ids[i]);const auto bucket=hash(id);
      auto &t=tags[bucket];
      if(t.row==id){
        std::memcpy(out+i*B,records.get()+bucket*B,B);
        where[i]=~0u;
      }else{
        // A pending index is only a hint. Recheck the current request's
        // compacted ids on every hit, including after exceptions or collisions.
        if(t.pending>=need.size() || need[t.pending]!=ids[i]){
          t.pending=uint32_t(need.size());
          need.push_back(ids[i]);
        }else dups++;
        where[i]=t.pending;
      }
    }
    if(!need.empty()){
      result.resize(need.size()*B);
      gather(need.data(),need.size(),result.data());
      for(size_t i=0;i<need.size();i++){
        const auto id=uint32_t(need[i]);const auto bucket=hash(id);
        std::memcpy(records.get()+bucket*B,result.data()+i*B,B);
        tags[bucket].row=id;
      }
      for(size_t i=0;i<n;i++)if(where[i]!=~0u)std::memcpy(out+i*B,result.data()+size_t(where[i])*B,B);
    }
    calls[group]++;rows[group]+=n;miss[group]+=need.size();repeat[group]+=dups;
    const auto end=clock::now();
    ms[group]+=std::chrono::duration<double,std::milli>(end-start).count();
    if(audit){
      reference.resize(n*B);
      gather(ids,n,reference.data());
      ms_base[group]+=std::chrono::duration<double,std::milli>(clock::now()-end).count();
      if(std::memcmp(reference.data(),out,n*B)!=0)throw std::runtime_error("Q4_ROWS400 mismatch");
      checked[group]+=n;
    }
  }
};
// The base reader already requires non-overlapping gathers per instance.
// Lock only the registry so distinct readers can gather independently.
std::mutex reg400;
std::map<const void*,std::unique_ptr<Rows400>> owners400;
Rows400& get400(const void*p) {
  std::lock_guard<std::mutex> lock(reg400);
  auto &c=owners400[p];
  if(!c)c=std::make_unique<Rows400>();
  return *c;
}
void end400(const void*p) {
  std::lock_guard<std::mutex> lock(reg400);
  owners400.erase(p);
}
}
