// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include <cstdio>
#include <cstdio>
// Local DG2: tile fence on the single-tile GPU, uncached host mailboxes.
// Local DG2 port: bounded polling, including when device timestamps are paused.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/util/gumbel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>

#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {
namespace {
struct PinTarget270 {int32_t *device{}, *host{}; bool recorded{};};
thread_local PinTarget270 pin270;
}
extern "C" void enter_pick270(int32_t* device,int32_t* host){
   if(!device||!host||pin270.device)throw std::logic_error("S842 nested head capture");
   pin270={device,host,false};
}
extern "C" bool leave_pick270(){
   bool ok=pin270.recorded;
   pin270={};
   return ok;
}
extern "C" int readback270(){
   static const int value=[](){
       const char* raw=std::getenv("S842_RETURN");
       if(!raw||!*raw)return 0;
       if(raw[1]||raw[0]<'0'||raw[0]>'6'||raw[0]=='3')
           throw std::invalid_argument("S842_RETURN expects 0,1,2,4,5,6");
       int mode=raw[0]-'0';
       std::fprintf(stderr,"S842_RETURN=%d graph copy=1 merge mirror=2 direct candidates=4\n",mode);
       return mode;
   }();
   return value;
}
extern "C" bool check_readback270(){
   static const bool audit=[](){
        const char* v=std::getenv("S842_RETURN_AUDIT");
        return v && v[0]=='1' && !v[1];
   }();
   return audit;
}
namespace {

constexpr int kPickItems = 256;

// Order-preserving 16-bit image of a bf16 (bits b): -0 -> +0, NaN -> lowest.
inline uint32_t ordered_bf16(uint16_t b) {
  if ((b & 0x7fff) > 0x7f80) return 0;  // NaN never wins
  if (b == 0x8000) b = 0;  // -0 == +0
  return (b & 0x8000) ? static_cast<uint32_t>(~b & 0xffff) : static_cast<uint32_t>(b | 0x8000);
}

inline uint64_t make_key(float logit, uint32_t global_index) {
  const head_bf16 h(logit);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return (static_cast<uint64_t>(ordered_bf16(b)) << 32) | (0xFFFFFFFEu - global_index);
}

class EmbedGather;
class EmbedGatherExt;
// The token offsets within the fixed 4096-element chunk fit in 12 bits.
// The maximum legal high word is 0xff80 (+inf after BF16 rounding).
// The all-ones sentinel dominates every finite input's converted key.
template<int WG,int V,int SG,bool Flat> class PickLocal842;
template<int WG,int V,int SG,bool Flat>
sycl::event pick_local842(sycl::queue&q,const float *logits,int ld,int rows,int n,
                          int col_base,uint64_t *keys){
  static_assert(kPickChunk==4096 && WG%SG==0 && kPickChunk%(WG*V)==0);
  const int chunks=(n+kPickChunk-1)/kPickChunk;
  if(n%V || ld<n || rows<=0 || n<=0 || col_base<0)
      throw std::logic_error("S842 target selection shape");
  return q.parallel_for<PickLocal842<WG,V,SG,Flat>>(
      sycl::nd_range<1>(size_t(rows)*chunks*WG,WG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]]{
    const int i=int(it.get_group(0)),lane=int(it.get_local_id(0));
    const int r=i/chunks,c0=(i%chunks)*kPickChunk;
    const float *p=logits+size_t(r)*ld+c0;
    const int live=sycl::min(kPickChunk,n-c0);
    uint32_t best=0;
    for(int j=lane*V;j<live;j+=WG*V){
#pragma unroll
      for(int v=0;v<V;v++){
        const float x=p[j+v];
        const auto bits=sycl::bit_cast<uint32_t>(x);
        const bool invalid=(bits&0x7fffffffu)>=0x7f800000u;
        auto b=sycl::bit_cast<uint16_t>(head_bf16(x));
        uint32_t score;
        if constexpr(Flat){
          // NaN and infinity *inputs* are handled before selecting the winner.
          const uint32_t normal=(b&0x7fffu)?uint32_t(b):0u;
          score=normal^((normal&0x8000u)?0xffffu:0x8000u);
        }else score=ordered_bf16(b);
        const uint32_t code=invalid?0xffffffffu:(score<<16)|(0xffffu-uint32_t(j+v));
        best=sycl::max(best,code);
      }
    }
    best=sycl::reduce_over_group(it.get_group(),best,sycl::maximum<uint32_t>());
    if(!lane){
      const uint32_t id=uint32_t(col_base+c0)+(0xffffu-(best&0xffffu));
      keys[i]=(best==0xffffffffu)?0x1000000000001ull:
        (uint64_t(best>>16)<<32)|(0xfffffffeu-id);
    }
  });
}

class PickChunks;
template <bool WIRE>
class PickMerge;

// One ESIMD work-item per row (capped at 64 threads/work-group for Xe2 ESIMD; 128-row steps run 2 rows/thread).
// The wire words cross PCIe and the receiving card's caches are not coherent with peer writes (a cached load can return
// a stale key), so every mailbox access is an uncached L1/L3 load or store, with a fence inside the spin so the load
// is not hoisted.
template <bool WIRE>
sycl::event merge(sycl::queue &q, const uint64_t *keys, int rows, int chunks, PickWire w, int32_t *tokens) {
  namespace esimd = sycl::ext::intel::esimd;
  int32_t* mirror270=nullptr;
  if(pin270.device && pin270.device==tokens) {
      if(!WIRE || rows!=8 || pin270.recorded || !q.is_in_order())throw std::logic_error("S842 ambiguous mirror");
      mirror270=pin270.host;
      pin270.recorded=true;
  }
  constexpr int kMergeGroup = kStepRows64;
  return q.parallel_for<PickMerge<WIRE>>(sycl::nd_range<1>(kMergeGroup, kMergeGroup), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int lid = static_cast<int>(it.get_local_id(0));
    int parity = 0;
    if constexpr (WIRE) parity = w.step[0] & 1;
    for (int r = lid; r < rows; r += kMergeGroup) {
      uint64_t best = 0;
      for (int c0 = 0; c0 < chunks; c0 += 8) {
        uint64_t v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = keys[static_cast<size_t>(r) * chunks + (c0 + i < chunks ? c0 + i : chunks - 1)];
#pragma unroll
        for (int i = 0; i < 8; ++i) best = v[i] > best ? v[i] : best;
      }
      if constexpr (WIRE) {
        constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<8>};
        // one hop: store best into the peer's region, spin on this card's, keep the max; on four cards a second hop
        // with card ^ 2 (its own region). When w.hop1_inbox is set (hybrid intra-RC topo), hop 1 exchanges through
        // local VRAM with zero backoff while hop 2 stays in host-pinned w.inbox / w.peer2_inbox.
        auto hop = [&](uint32_t *own_in, uint32_t *peer, size_t region, uint32_t backoff) SYCL_ESIMD_FUNCTION {
          const size_t slot = region + (static_cast<size_t>(parity) * kPickMaxRows + r) * 2;
          esimd::simd<uint32_t, 2> mine;
          mine[0] = static_cast<uint32_t>(best >> 32);
          mine[1] = static_cast<uint32_t>(best);
          esimd::block_store<uint32_t, 2>(peer + slot, mine, uc);
          esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
          esimd::simd<uint32_t, 2> got = esimd::block_load<uint32_t, 2>(own_in + slot, uc);
          bool ok = got[0] != kMailEmpty && got[1] != kMailEmpty;
          if (!ok) {
            const uint64_t t0 = esimd::rdtsc();
            uint32_t dg2_polls = 0;
            uint32_t delay = 0;
            while (!ok) {
              mail::spin_pause(delay, backoff);
              esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
              got = esimd::block_load<uint32_t, 2>(own_in + slot, uc);
              ok = got[0] != kMailEmpty && got[1] != kMailEmpty;
              if (!ok && (++dg2_polls >= 32768u || esimd::rdtsc() - t0 > w.wait_cycles)) break;
            }
          }
          if (ok) {
            const uint64_t other = (static_cast<uint64_t>(static_cast<uint32_t>(got[0])) << 32) | static_cast<uint32_t>(got[1]);
            best = other > best ? other : best;
            esimd::block_store<uint32_t, 2>(own_in + slot, esimd::simd<uint32_t, 2>(kMailEmpty), uc);
          } else {
            w.error[0] = 1u;  // every writer stores the same value
          }
        };
        uint32_t *const h1_in = w.hop1_inbox ? w.hop1_inbox : w.inbox;
        hop(h1_in, w.peer_inbox, 0, w.hop1_inbox ? 0u : w.spin_backoff);
        if (w.peer2_inbox) hop(w.inbox, w.peer2_inbox, kPickWireWords, w.spin_backoff);
      }
      const int32_t pick270 = (best >> 48) ? -1 : static_cast<int32_t>(0xFFFFFFFEu - static_cast<uint32_t>(best));
      tokens[r]=pick270;
      if(mirror270)mirror270[r]=pick270;
    }
    if constexpr (WIRE) {
      esimd::barrier();
      if (lid == 0) w.step[0] = w.step[0] + 1;
    }
  });
}

}  // namespace

sycl::event embed_gather(sycl::queue &q, const head_bf16 *table, const int32_t *ids, int rows, int hidden, int streams, head_bf16 *res, int32_t vocab) {
  if (rows < 1 || hidden < 1 || streams < 1 || vocab < 1) throw std::invalid_argument("embed_gather: shape/vocab");
  return q.parallel_for<EmbedGather>(sycl::range<1>(static_cast<size_t>(rows) * hidden), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0]) / hidden, c = static_cast<int>(id[0]) % hidden;
    int32_t t = ids[r];
    if (t < 0 || t >= vocab) t = 0;
    const head_bf16 v = table[static_cast<size_t>(t) * hidden + c];
    for (int s = 0; s < streams; ++s) res[(static_cast<size_t>(r) * streams + s) * hidden + c] = v;
  });
}

sycl::event embed_gather_ext(sycl::queue &q, const head_bf16 *table, const int32_t *ids, int rows, int hidden, int streams, head_bf16 *res, const head_bf16 *extra,
                             int32_t base, int32_t vocab, int32_t extra_rows) {
  if (!extra) return embed_gather(q, table, ids, rows, hidden, streams, res, vocab);
  if (rows < 1 || hidden < 1 || streams < 1 || vocab < 1 || base < vocab || extra_rows < 1)
    throw std::invalid_argument("embed_gather_ext: shape/bounds");
  return q.parallel_for<EmbedGatherExt>(sycl::range<1>(static_cast<size_t>(rows) * hidden), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0]) / hidden, c = static_cast<int>(id[0]) % hidden;
    const int32_t t = ids[r];
    head_bf16 v;
    if (t >= base) {
      const int64_t off = static_cast<int64_t>(t) - static_cast<int64_t>(base);
      v = extra[static_cast<size_t>(off >= extra_rows ? 0 : off) * hidden + c];
    } else {
      const int32_t idx = (t < 0 || t >= vocab) ? 0 : t;
      v = table[static_cast<size_t>(idx) * hidden + c];
    }
    for (int s = 0; s < streams; ++s) res[(static_cast<size_t>(r) * streams + s) * hidden + c] = v;
  });
}

int pick_chunks(int n) { return (n + kPickChunk - 1) / kPickChunk; }
size_t pick_scratch_bytes(int n) { return static_cast<size_t>(kPickMaxRows) * pick_chunks(n) * sizeof(uint64_t); }

sycl::event greedy_pick(sycl::queue &q, const float *logits, int ld, int rows, int n, int col_base, void *scratch, const PickWire *wire,
                        int32_t *tokens, sycl::event *chunks_event) {
  if (rows < 1 || rows > kPickMaxRows || n < 1 || ld < n) throw std::invalid_argument("greedy_pick: shape");
  const int chunks = pick_chunks(n);
  // Only the target head asks for a chunks event during TP2 graph
  // verification. Do not change the unguarded picker's NaN/tie policy.
  const auto *guard = std::getenv("XEN_DG2_RETRY");
  const bool check_target = chunks_event != nullptr && guard && *guard=='1';
  auto *keys = static_cast<uint64_t *>(scratch);
  if(check_target && wire && rows==8 && n==124160 && ld==n && (col_base==0 || col_base==n)){
    static const int mode=[](){
      auto *s=std::getenv("S842_PICK");
      if(!s||!*s)return 0;
      char *end=nullptr;
      auto value=std::strtol(s,&end,10);
      if(*end||value<0||value>24)throw std::invalid_argument("S842_PICK selection");
      if(value)std::fprintf(stderr,"S842 checked pick mode=%d rows=8 chunks=31\n",int(value));
      return static_cast<int>(value);
    }();
    if(mode){
      switch(mode){
        case 5:*chunks_event=pick_local842<256,1,16,true>(q,logits,ld,rows,n,col_base,keys);break;
        default:throw std::invalid_argument("uncompiled selection mode");
      }
      return merge<true>(q,keys,rows,chunks,*wire,tokens);
    }
  }
  sycl::event ce = q.parallel_for<PickChunks>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks) * kPickItems}, {1, kPickItems}), [=](sycl::nd_item<2> it) {
    const int r = static_cast<int>(it.get_group(0)), ch = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));  // a (row, chunk) grid
    const int c0 = ch * kPickChunk, c1 = sycl::min(n, c0 + kPickChunk);
    uint64_t best = 0;
    for (int c = c0 + lid; c < c1; c += kPickItems) {
      // The raw target head has no masked entries. Check all FP32
      // logits before BF16 narrowing. Its order key normally has at most
      // 48 bits. Use bit 48 for an invalid row, with neither mailbox
      // half equal to kMailEmpty. The maximum propagates it across cards.
      const float x = logits[static_cast<size_t>(r) * ld + c];
      const bool invalid = (sycl::bit_cast<uint32_t>(x) & 0x7fffffffu) >= 0x7f800000u;
      const uint64_t k = (check_target && invalid) ? 0x1000000000001ull : make_key(x, static_cast<uint32_t>(col_base + c));
      best = k > best ? k : best;
    }
    best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
    if (lid == 0) keys[static_cast<size_t>(r) * chunks + ch] = best;
  });
  if (chunks_event) *chunks_event = ce;
  return wire ? merge<true>(q, keys, rows, chunks, *wire, tokens) : merge<false>(q, keys, rows, chunks, PickWire{}, tokens);
}

uint64_t pick_key(float logit, int64_t global_index) { return make_key(logit, static_cast<uint32_t>(global_index)); }

void draft_gumbel(sycl::queue &q, float *logits, int ld, int rows, int n, int col_base, int sub_k, int sub_s0, const int32_t *seg, int seg_stride,
                  int seg_rows, int slot_fixed, const DraftNoiseRec *noise, int pass) {
  if (rows < 1 || n < 1 || ld < n || (seg ? !seg_rows_ok(rows, seg_rows, seg_stride) || seg_rows == 0 : slot_fixed < 0)) throw std::invalid_argument("draft_gumbel: shape");
  constexpr int kItems = 256;
  const int per_row = (n + kItems - 1) / kItems;
  q.parallel_for<class DraftGumbel>(sycl::nd_range<1>(static_cast<size_t>(rows) * per_row * kItems, kItems), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), r = g / per_row;
    const int c = (g % per_row) * kItems + static_cast<int>(it.get_local_id(0));
    const int slot = seg ? seg_row(seg, seg_stride, seg_rows, r).slot : slot_fixed;  // any layout
    const DraftNoiseRec rec = noise[slot];
    if (!(rec.inv_t > 0.0f) || c >= n) return;
    const int cv = col_base + c;
    const int32_t tok = sub_k > 0 && cv >= sub_k ? cv - sub_k + sub_s0 : cv;
    float &x = logits[static_cast<size_t>(r) * ld + c];
    x = x * rec.inv_t + util::gumbel(rec.key, rec.pos + static_cast<uint64_t>(pass), tok);
  });
}

// ---- the two-stage lm_head's shortlist ----
namespace {

// Exact BF16 candidate tile selection on DG2. The low half is an
// inverted, absolute tile index. For the 124160-column shard, even
// the last valid NaN tile has a key greater than a padding lane.
template<int Strategy,int Fixed>
static inline int top_lane842(sycl::sub_group sg,uint32_t (&v)[16],int t) {
    const int T=Fixed?Fixed:t;
    const int ln=int(sg.get_local_linear_id());
    uint32_t prev=0xffffffffu;
    int chosen=65535;
    if constexpr(Strategy==2) {
        // Local descending bitonic sort. Pop one frontier maximum at a time.
#pragma unroll
        for(int k=2;k<=16;k*=2) {
#pragma unroll
            for(int d=k/2;d;d/=2) {
#pragma unroll
                for(int j=0;j<16;j++)if((j&d)==0){
                    const auto a=v[j],b=v[j|d];
                    const bool high=(j&k)==0;
                    v[j]=high?sycl::max(a,b):sycl::min(a,b);
                    v[j|d]=high?sycl::min(a,b):sycl::max(a,b);
                }
            }
        }
    }
#pragma unroll 1
    for(int k=0;k<T;k++){
        uint32_t winner=0;
        if constexpr(Strategy==2)winner=v[0];
        else {
#pragma unroll
            for(int i=0;i<16;i++){
                auto r=v[i];
                if constexpr(Strategy==1)r=r<prev?r:0u;
                winner=sycl::max(winner,r);
            }
        }
        prev=sycl::reduce_over_group(sg,winner,sycl::maximum<uint32_t>());
        if(ln==k)chosen=int(65535u-(prev&65535u));
        if constexpr(Strategy==2){
            const bool take=winner==prev;
#pragma unroll
            for(int i=0;i<15;i++)v[i]=take?v[i+1]:v[i];
            if(take)v[15]=0;
        }else if constexpr(Strategy==0) {
#pragma unroll
            for(int i=0;i<16;i++)if(v[i]==prev)v[i]=0;
        }
    }
    return chosen;
}
template<int Strategy,int Fixed,bool Exchange>class TargetTiles842;
template<int Strategy,int Fixed,bool Exchange>
static sycl::event select_local842(sycl::queue &q,int rows,int nt,int ns,int t,
                  const uint32_t *keys,const uint32_t *skeys,int32_t *out,int stride){
    if(nt!=7760||ns!=485||t<1||t>32||(Fixed&&t!=Fixed)||stride<t||rows!=8)
        throw std::logic_error("target candidates: shape");
    return q.parallel_for<TargetTiles842<Strategy,Fixed,Exchange>>(
        sycl::nd_range<1>(size_t(rows)*32,32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]]{
        const auto sg=it.get_sub_group();
        const int r=int(it.get_group(0)),lane=int(it.get_local_id(0));
        const int count=Fixed?Fixed:t;
        uint32_t v[16];
#pragma unroll
        for(int i=0;i<16;i++) {
            int id=i*32+lane;
            v[i]=(id<485)?((skeys[r*485+id]<<16)|(65535u-uint32_t(id))):0;
        }
        int position=top_lane842<Strategy,Fixed>(sg,v,count);
#pragma unroll
        for(int i=0;i<16;i++){
            int pick=2*i+lane/16;
            int best=sycl::select_from_group(sg,position,pick);
            int id=best*16+lane%16;
            v[i]=pick<count?((keys[r*7760+id]<<16)|(65535u-uint32_t(id))):0u;
        }
        int chosen=top_lane842<Strategy,Fixed>(sg,v,count),rank=0;
        if constexpr(Exchange){
#pragma unroll
            for(int i=0;i<32;i++)rank+=sycl::select_from_group(sg,chosen,i)<chosen;
        }else {
#pragma unroll 1
            for(int i=0;i<count;i++)rank+=sycl::select_from_group(sg,chosen,i)<chosen;
        }
        if(lane<count)out[r*stride+rank]=chosen;
    });
}

constexpr int kHsTile = 16, kHsSuper = 16, kHsNP = 32;  // columns per tile, tiles per super tile, keys per lane (<= 512 / 16)

inline uint32_t float_key(float v) {  // order-preserving image of an fp32 (NaN above +inf: a NaN tile is rescored)
  const uint32_t u = sycl::bit_cast<uint32_t>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact top-T of the 16 x kHsNP keys a sub-group holds (lane l, slot j = key j * 16 + l in index order; key 0 = none),
// ascending index into out[0..T): the T-th largest key by a 2-bit-per-step threshold search on packed 10-bit counts, then
// an ordered compaction (keys above it, then equal keys from the lowest index).
template <class Sg, class Id>
inline void sg_topk(const Sg &sg, const uint32_t (&kv)[kHsNP], int T, Id id, int32_t *out) {
  uint32_t mx = 0, mn = 0xFFFFFFFFu;
#pragma unroll
  for (int j = 0; j < kHsNP; ++j) mx = sycl::max(mx, kv[j]), mn = kv[j] ? sycl::min(mn, kv[j]) : mn;
  mx = sycl::reduce_over_group(sg, mx, sycl::maximum<uint32_t>());
  mn = sycl::reduce_over_group(sg, mn, sycl::minimum<uint32_t>());
  const uint32_t diff = mx ^ mn;
  int left = diff ? 32 - sycl::clz(diff) : 0;
  uint32_t base = left == 32 ? 0u : (mx >> left) << left;  // count(key >= base) >= T (base <= every valid key)
  while (left > 0) {
    const int w = left >= 2 ? 2 : 1, shift = left - w;
    uint32_t pk = 0;  // count(key >= base | d << shift) for d = 1..3, 10 bits each (16 x 32 keys <= 512)
#pragma unroll
    for (int d = 1; d < 4; ++d) {
      if (d >= (1 << w)) break;
      const uint32_t c = base | (static_cast<uint32_t>(d) << shift);
      uint32_t n = 0;
#pragma unroll
      for (int j = 0; j < kHsNP; ++j) n += kv[j] >= c;
      pk |= n << (10 * (d - 1));
    }
    pk = sycl::reduce_over_group(sg, pk, sycl::plus<uint32_t>());
    int best = 0;
    for (int d = (1 << w) - 1; d >= 1; --d)
      if (static_cast<int>((pk >> (10 * (d - 1))) & 0x3FFu) >= T) {
        best = d;
        break;
      }
    base |= static_cast<uint32_t>(best) << shift;
    left = shift;
  }
  const uint32_t th = base;  // the T-th largest key
  int gt = 0;
#pragma unroll
  for (int j = 0; j < kHsNP; ++j) gt += kv[j] > th;
  const int need = T - sycl::reduce_over_group(sg, gt, sycl::plus<int>());
  int o = 0, eq_seen = 0;
#pragma unroll
  for (int j = 0; j < kHsNP; ++j) {
    const bool isgt = kv[j] > th, iseq = kv[j] == th;
    const int eqb = sycl::exclusive_scan_over_group(sg, static_cast<int>(iseq), sycl::plus<int>());
    const bool take = isgt || (iseq && eq_seen + eqb < need);
    const int pos = sycl::exclusive_scan_over_group(sg, static_cast<int>(take), sycl::plus<int>());
    if (take) out[o + pos] = id(j);
    o += sycl::reduce_over_group(sg, static_cast<int>(take), sycl::plus<int>());
    eq_seen += sycl::reduce_over_group(sg, static_cast<int>(iseq), sycl::plus<int>());
  }
}

template <bool BF16>
class HeadTileMax;
template <bool BF16>
class HeadTopTiles;
class HeadCandGather;

// the key of a tile maximum for the sampling candidates (head_cand_tiles): the order-preserving
// image of the bf16 rounding (the host sampler compares the rounded values: bf16(max) == max of the rounded values, since
// rounding is monotone), -0 == +0, NaN never (key 0 = none). Ties then fall to the lowest tile = the lowest token ids,
// the host's tie rule.
inline uint32_t tile_key_bf16(float v) {
  const head_bf16 h(v);
  return ordered_bf16(sycl::bit_cast<uint16_t>(h));
}

// One part of a row: columns [0, n) of logits (stride ld), its top T tiles at tiles[r * ostr + i] as tile + tbase.
template <bool BF16>
sycl::event select_part(sycl::queue &q, const float *logits, int ld, int rows, int n, int T, void *scratch, int32_t *tiles, int ostr, int tbase,
                        sycl::event *max_event) {
  const int NT = n / kHsTile, NS = (NT + kHsSuper - 1) / kHsSuper;
  if (rows < 1 || rows > kPickMaxRows || n % kHsTile || ld < n || T < 1 || T > kHeadTilesMax || NS > kHsNP * 16 || NS < T)
    throw std::invalid_argument("head_select_tiles: shape");
  auto *keys = static_cast<uint32_t *>(scratch);  // [rows][NT]
  uint32_t *skeys = keys + static_cast<size_t>(kPickMaxRows) * NT;  // [rows][NS]
  const size_t ntp = static_cast<size_t>(NS) * kHsSuper, total = static_cast<size_t>(rows) * ntp, wg = 256;
  sycl::event me = q.parallel_for<HeadTileMax<BF16>>(sycl::nd_range<1>((total + wg - 1) / wg * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const size_t i = it.get_global_id(0);
    if (i >= total) return;  // whole sub-groups (total % 16 == 0)
    const size_t r = i / ntp, t = i % ntp;
    uint32_t key = 0;
    if (t < static_cast<size_t>(NT)) {
      const sycl::float4 *p = reinterpret_cast<const sycl::float4 *>(logits + r * ld + t * kHsTile);
      const sycl::float4 m = sycl::fmax(sycl::fmax(p[0], p[1]), sycl::fmax(p[2], p[3]));
      const float mx = sycl::fmax(sycl::fmax(m.x(), m.y()), sycl::fmax(m.z(), m.w()));
      if constexpr (BF16) key = tile_key_bf16(mx);
      else key = float_key(mx);
      keys[r * NT + t] = key;
    }
    const auto sg = it.get_sub_group();
    const uint32_t sk = sycl::reduce_over_group(sg, key, sycl::maximum<uint32_t>());
    if (sg.get_local_linear_id() == 0) skeys[r * NS + t / kHsSuper] = sk;
  });
  if (max_event) *max_event = me;
  if constexpr(BF16){
    if(rows==8 && n==124160 && ld==n && tbase==0){
      static const int mode=[](){
        auto *s=std::getenv("S842_CAND");
        if(!s||!*s)return 0;
        char *end=nullptr;
        long m=std::strtol(s,&end,10);
        if(*end||m<0||m>12)throw std::invalid_argument("S842_CAND mode");
        return int(m);
      }();
      if(mode && (mode<=6||T==20)){
        static bool shown=[](int m,int tiles){
          std::fprintf(stderr,"S842 candidates mode=%d first_T=%d rows=8\n",m,tiles);
          return true;
        }(mode,T);(void)shown;
        switch(mode){
          case 4:return select_local842<1,0,true>(q,rows,NT,NS,T,keys,skeys,tiles,ostr);
          case 10:return select_local842<1,20,true>(q,rows,NT,NS,T,keys,skeys,tiles,ostr);
          default:throw std::invalid_argument("uncompiled S842_CAND selection");
        }
      }
    }
  }
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> ss(sycl::range<1>(kHeadTilesMax), h);
    h.parallel_for<HeadTopTiles<BF16>>(sycl::nd_range<1>(static_cast<size_t>(rows) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = static_cast<int>(it.get_group(0)), ln = static_cast<int>(it.get_local_id(0));
      const auto sg = it.get_sub_group();
      uint32_t kv[kHsNP];
#pragma unroll
      for (int j = 0; j < kHsNP; ++j) {
        const int s = j * 16 + ln;
        kv[j] = s < NS ? skeys[static_cast<size_t>(r) * NS + s] : 0u;
      }
      sg_topk(sg, kv, T, [&](int j) { return j * 16 + ln; }, &ss[0]);
      sycl::group_barrier(it.get_group());
#pragma unroll
      for (int j = 0; j < kHsNP; ++j) {  // slot j < T: super tile ss[j]'s tile ln (ascending tiles in index order)
        const int t = j < T ? ss[j] * kHsSuper + ln : NT;
        kv[j] = t < NT ? keys[static_cast<size_t>(r) * NT + t] : 0u;
      }
      sg_topk(sg, kv, T, [&](int j) { return ss[j] * kHsSuper + ln + tbase; }, tiles + static_cast<size_t>(r) * ostr);
    });
  });
}

// A row wider than one sub-group's 512 super tiles (TP1's whole vocabulary: 970) in head_select_parts(n) equal parts, each
// its own top T: the row's list is the parts' lists one after the other (P x T tiles, ascending).
template <bool BF16>
sycl::event select_tiles(sycl::queue &q, const float *logits, int ld, int rows, int n, int T, void *scratch, int32_t *tiles,
                         sycl::event *max_event) {
  const int P = head_select_parts(n), w = n / P;
  sycl::event e;
  for (int p = 0; p < P; ++p)  // one scratch: the parts run in order on the queue
    e = select_part<BF16>(q, logits + static_cast<size_t>(p) * w, ld, rows, w, T, scratch, tiles + static_cast<size_t>(p) * T, P * T, p * (w / kHsTile),
                          p == 0 ? max_event : nullptr);
  return e;
}

}  // namespace

int head_select_parts(int n) {
  const int ns = (n / kHsTile + kHsSuper - 1) / kHsSuper, P = (ns + kHsNP * 16 - 1) / (kHsNP * 16);
  if (P < 1 || n % (P * kHsTile)) throw std::invalid_argument("head_select_parts: the row does not split into whole tiles per part");
  return P;
}

size_t head_select_scratch_bytes(int n) {
  const size_t nt = static_cast<size_t>(n / kHsTile), ns = (nt + kHsSuper - 1) / kHsSuper;
  return static_cast<size_t>(kPickMaxRows) * (nt + ns) * 4;
}

sycl::event head_select_tiles(sycl::queue &q, const float *logits, int ld, int rows, int n, int T, void *scratch, int32_t *tiles, sycl::event *max_event) {
  return select_tiles<false>(q, logits, ld, rows, n, T, scratch, tiles, max_event);
}

sycl::event head_cand_tiles(sycl::queue &q, const float *logits, int ld, int rows, int n, int T, void *scratch, int32_t *tiles, float *vals,
                            sycl::event *select_event) {
  const sycl::event se = select_tiles<true>(q, logits, ld, rows, n, T, scratch, tiles, nullptr);
  if (select_event) *select_event = se;
  const int PT = head_select_parts(n) * T;  // tiles per row
  const size_t total = static_cast<size_t>(rows) * PT * kHsTile;
  return q.parallel_for<HeadCandGather>(sycl::range<1>(total), [=](sycl::id<1> id) {
    const size_t i = id[0], rt = i / kHsTile, j = i % kHsTile, r = rt / static_cast<size_t>(PT);
    vals[i] = logits[r * ld + static_cast<size_t>(tiles[rt]) * kHsTile + j];
  });
}
class HeadCandReturn270;
sycl::event head_cand_return270(sycl::queue &q, const float *logits, int ld, int rows, int n, int T, void *scratch, int32_t *tiles, float *vals,
                            int32_t *host_tiles) {
  const sycl::event se = select_tiles<true>(q, logits, ld, rows, n, T, scratch, tiles, nullptr);
  if(!host_tiles || !vals || !q.is_in_order() || rows!=8 || n!=124160)
      throw std::logic_error("S842 host candidate layout");
  const int PT = head_select_parts(n) * T;  // tiles per row
  const size_t total = static_cast<size_t>(rows) * PT * kHsTile;
  return q.parallel_for<HeadCandReturn270>(sycl::range<1>(total), [=](sycl::id<1> id) {
    const size_t i = id[0], rt = i / kHsTile, j = i % kHsTile, r = rt / static_cast<size_t>(PT);
    if(!j)host_tiles[rt]=tiles[rt];
    vals[i] = logits[r * ld + static_cast<size_t>(tiles[rt]) * kHsTile + j];
  });
}

void head_select_ref(const float *row, int n, int T, int32_t *tiles) {
  const int P = head_select_parts(n), w = n / P, NT = w / kHsTile;
  for (int p = 0; p < P; ++p) {  // each part its own top T (head_select_parts), its tiles at p x T
    const float *pr = row + static_cast<size_t>(p) * w;
    std::vector<std::pair<uint32_t, int>> km(static_cast<size_t>(NT));
    for (int t = 0; t < NT; ++t) {
      float m = pr[t * kHsTile];
      for (int j = 1; j < kHsTile; ++j) m = std::fmax(m, pr[t * kHsTile + j]);
      uint32_t u;
      std::memcpy(&u, &m, 4);
      km[static_cast<size_t>(t)] = {(u & 0x80000000u) ? ~u : (u | 0x80000000u), t};
    }
    std::stable_sort(km.begin(), km.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<int32_t> v(static_cast<size_t>(T));
    for (int i = 0; i < T; ++i) v[static_cast<size_t>(i)] = km[static_cast<size_t>(i)].second + p * NT;
    std::sort(v.begin(), v.end());
    std::copy(v.begin(), v.end(), tiles + static_cast<size_t>(p) * T);
  }
}

void head_cand_ref(const float *row, int n, int T, int32_t *tiles) {
  const int P = head_select_parts(n), w = n / P, NT = w / kHsTile;
  for (int p = 0; p < P; ++p) {  // each part its own top T (head_select_parts), its tiles at p x T
    const float *pr = row + static_cast<size_t>(p) * w;
    std::vector<std::pair<uint32_t, int>> km(static_cast<size_t>(NT));
    for (int t = 0; t < NT; ++t) {
      float m = pr[t * kHsTile];
      for (int j = 1; j < kHsTile; ++j) m = std::fmax(m, pr[t * kHsTile + j]);
      const head_bf16 h(m);
      uint16_t b;
      std::memcpy(&b, &h, 2);
      km[static_cast<size_t>(t)] = {ordered_bf16(b), t};
    }
    std::stable_sort(km.begin(), km.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<int32_t> v(static_cast<size_t>(T));
    for (int i = 0; i < T; ++i) v[static_cast<size_t>(i)] = km[static_cast<size_t>(i)].second + p * NT;
    std::sort(v.begin(), v.end());
    std::copy(v.begin(), v.end(), tiles + static_cast<size_t>(p) * T);
  }
}

int64_t pick_ref(const float *row, int64_t n, int64_t col_base) {
  // Independent of the key: compare the bf16-rounded values as floats (-0 == +0 for free).
  int64_t best = -1;
  float bv = 0.f;
  for (int64_t i = 0; i < n; ++i) {
    const float v = static_cast<float>(head_bf16(row[i]));
    if (std::isnan(v)) continue;
    if (best < 0 || v > bv) {
      best = i;
      bv = v;
    }
  }
  return best < 0 ? col_base : col_base + best;
}

}  // namespace xenithium:kernels
