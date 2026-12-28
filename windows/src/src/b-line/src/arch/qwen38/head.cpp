// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/qwen38/head.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/util/env.hpp"

#include <cstdlib>
#include <cstdio>
#include <vector>
#include <cmath>
namespace xenithium::kernels::head243 {
sycl::event target842(sycl::queue&,const sycl::ext::oneapi::bfloat16*,const DenseWeights&,float*,void*,int);
}
namespace xenithium::arch::qwen38 {
static int target_pair842(){
    static const int code=[](){
        const char* v=std::getenv("S842_TARGET_PAIR");
        if(!v||!*v||!std::strcmp(v,"0"))return 0;
        if(!std::strcmp(v,"34"))return 34;
        if(!std::strcmp(v,"36"))return 36;
        throw std::invalid_argument("S842_TARGET_PAIR expects 0, 34 or 36");
    }();
    return code;
}
static bool head_shadow842(){
    static const bool enabled=[](){
        const char *s=std::getenv("S842_TARGET_CHECK");
        if(!s||!*s||!std::strcmp(s,"0"))return false;
        if(!target_pair842()||std::strcmp(s,"1"))throw std::invalid_argument("S842_TARGET_CHECK needs a paired head");
        return true;
    }();
    return enabled;
}
static size_t base842(int vpc) {
    const size_t bytes=std::max<size_t>(kernels::pick_scratch_bytes(vpc),8*2048*sizeof(sycl::ext::oneapi::bfloat16));
    return ((bytes+4095)/4096)*4096;
}
static float *reference842(void *scratch,int vpc) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(scratch)+base842(vpc));
}
// Only used in verification runs. Read both arrays back after the protected
// verification step, without submitting or changing any further picks.
void verify_paired_logits842(sycl::queue &q,int c,int rows,int vpc,const float *got,void*scratch){
    if(!head_shadow842()||rows!=8)return;
    if(!scratch||!got||vpc!=124160||c<0||c>=2)throw std::runtime_error("S842 target audit geometry");
    const size_t n=rows*size_t(vpc);
    std::vector<float> a(n),b(n);
    q.memcpy(a.data(),got,n*sizeof(float)).wait_and_throw();
    q.memcpy(b.data(),reference842(scratch,vpc),n*sizeof(float)).wait_and_throw();
    if(std::memcmp(a.data(),b.data(),n*sizeof(float)))throw std::runtime_error("S842 target logits differ");
    for(auto v:a)if(!std::isfinite(v))throw std::runtime_error("S842 target logits non-finite");
    std::fprintf(stderr,"S842 head audit card=%d n=%zu exact=1 finite=1\n",c,n);
}

namespace {
const std::string kP = "model.language_model.";
}

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int rows_cap) : fab_(fab), rows_(rows_cap) {
  if (rows_ < 1 || rows_ > kRows) throw std::invalid_argument("qwen38 head: rows_cap 1.." + std::to_string(kRows));
  hc_ = kernels::HcShape{cfg.hc, cfg.hidden, cfg.hc_lowrank, static_cast<float>(cfg.rms_eps)};
  const int C = static_cast<int>(fab.size());
  if (C != 1 && C != 2 && C != 4) throw std::runtime_error("qwen38 head: the pick wire runs on 1, 2 or 4 cards");  // 4 cards: two hops
  if (cfg.vocab % (16 * C)) throw std::runtime_error("qwen38 head: vocab does not split into 16-row tiles per card");
  vpc_ = static_cast<int>(cfg.vocab / C);
  vocab_ = static_cast<int32_t>(cfg.vocab);
  const int W = hc_.width(), R = hc_.lowrank, H = hc_.hidden;
  lora_ld_ = std::max(R, (R + hc_.streams + 15) / 16 * 16);  // room for a layer mixer's down|inject output
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    auto get = [&](const std::string &n) -> const load::DeviceTensor & { return dense.at(c, n); };
    embed_.push_back(reinterpret_cast<const bf16 *>(get(kP + "embed_tokens.weight").ptr));
    kernels::HcWeights m;
    m.norm = reinterpret_cast<const bf16 *>(get(kP + "hyper_connection_mixer.hc_norm.weight").ptr);
    // the final mixer streams past L2 at 1-8 rows (read once a step); lm_head loads through L2: past it, it read slower
    m.down = kernels::streamed(get(kP + "hyper_connection_mixer.input_mix_weight_down.weight").dense());
    m.up = kernels::streamed(get(kP + "hyper_connection_mixer.input_mix_weight_up.weight").dense());
    mix_.push_back(m);
    lm_.push_back(get("lm_head.weight").dense());
    if (lm_.back().n != vpc_ || m.down.n != R || m.up.n != W) throw std::runtime_error("qwen38 head: unexpected weight shapes");

    Card &k = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
    for (int i = 0; i < 2; ++i) {
      k.st.res[i] = static_cast<bf16 *>(dev(static_cast<size_t>(rows_) * W * 2));
      k.st.lora[i] = static_cast<float *>(dev(static_cast<size_t>(rows_) * lora_ld_ * 4));
    }
    k.xn = static_cast<bf16 *>(dev(static_cast<size_t>(rows_) * W * 2));
    k.s = static_cast<bf16 *>(dev(static_cast<size_t>(rows_) * R * 2));
    k.gate = static_cast<float *>(dev(static_cast<size_t>(rows_) * W * 4));
    k.out = static_cast<bf16 *>(dev(static_cast<size_t>(rows_) * H * 2));
    k.logits = static_cast<float *>(dev(static_cast<size_t>(rows_) * vpc_ * 4));
    k.tokens = static_cast<int32_t *>(dev(kernels::kPickMaxRows * 4));
    k.scratch = dev(head_shadow842()?base842(vpc_)+8*size_t(vpc_)*sizeof(float):
                        (target_pair842()?base842(vpc_):kernels::pick_scratch_bytes(vpc_)));
    if (C > 1) {
      k.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 4096));
      if (fab.pair_direct_peer())
        k.wire.hop1_inbox = static_cast<uint32_t *>(fab.alloc_pair_mailbox(static_cast<size_t>(c), static_cast<size_t>(c ^ 1), 4096));
      k.wire.step = static_cast<int32_t *>(dev(4));
      k.wire.error = static_cast<uint32_t *>(util::env_flag("XEN_DG2_WIRE_GUARD") ? fab.alloc_host(4096) : dev(4));
      k.wire.spin_backoff = fab.spin_backoff();
    }
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(ids_host_, 0, 4096);
  // Dead rows of the GEMM inputs must hold finite values: zero them once (rows < kRows reuse
  // whatever the last full step left, which is finite).
  for (int c = 0; c < C; ++c) {
    Card &k = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    for (int i = 0; i < 2; ++i) {
      q.memset(k.st.res[i], 0, static_cast<size_t>(rows_) * W * 2);
      q.memset(k.st.lora[i], 0, static_cast<size_t>(rows_) * lora_ld_ * 4);
    }
    q.memset(k.xn, 0, static_cast<size_t>(rows_) * W * 2);
    q.memset(k.s, 0, static_cast<size_t>(rows_) * R * 2);
    q.memset(k.out, 0, static_cast<size_t>(rows_) * H * 2);
    if (C > 1) {
      k.wire.peer_inbox = k.wire.hop1_inbox ? cards_[static_cast<size_t>(c ^ 1)].wire.hop1_inbox : cards_[static_cast<size_t>(c ^ 1)].wire.inbox;
      if (C == 4) k.wire.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].wire.inbox;  // the second hop (cross-RC host-staged in hybrid topo)
      static_assert(kernels::kPickWireWords4 * 4 <= 4096, "the pick inbox holds both hops' regions");
      std::vector<uint32_t> empty(1024, kernels::kMailEmpty);
      q.memcpy(k.wire.inbox, empty.data(), 4096).wait_and_throw();  // empty is stack-local: finish copy before scope exit
      if (k.wire.hop1_inbox) q.memcpy(k.wire.hop1_inbox, empty.data(), 4096).wait_and_throw();
      q.memset(k.wire.step, 0, 4);
      q.memset(k.wire.error, 0, 4);
    }
    q.wait();
  }
}

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (Card &k : cards_)
    for (void *p : {(void *)k.st.res[0], (void *)k.st.res[1], (void *)k.st.lora[0], (void *)k.st.lora[1], (void *)k.xn, (void *)k.s, (void *)k.gate, (void *)k.out, (void *)k.logits,
                    (void *)k.tokens, k.scratch, (void *)k.wire.inbox, (void *)k.wire.hop1_inbox, (void *)k.wire.step, (void *)k.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void Head::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > rows_) throw std::invalid_argument("qwen38 head: rows");
  // A host write into the pinned buffer the embed reads.
  // The waits keep it safe when an earlier embed is still queued; after a step's wait they return at once.
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void Head::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].embed = kernels::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hc_.hidden, hc_.streams, cards_[c].st.residual(), vocab_);
}

void Head::final_mix(int rows, const std::vector<bf16 *> &block, kernels::HcPath path) {
  const size_t C = cards_.size();
  for (size_t c = 0; c < C; ++c) {
    const bf16 *blk = c < block.size() ? block[c] : nullptr;
    const auto e = kernels::hc_mixer(fab_.compute(c), hc_, rows, cards_[c].st, blk, mix_[c], scratch(static_cast<int>(c)), cards_[c].out, path);
    ev_[c].norm = e.norm;
    ev_[c].down = e.down;
    ev_[c].mix = e.up;
  }
}

void Head::final_mix_own(int rows, const std::vector<bf16 *> &block) {
  const size_t C = cards_.size();
  if (static_cast<int>(C) != kernels::kWireCardsMax || rows < kernels::kOwnerMinRows || block.size() != C)
    throw std::invalid_argument("qwen38 head: rows by owner need four cards, 4+ rows and every card's block");
  for (size_t c = 0; c < C; ++c) {
    const auto e = kernels::hc_mixer_at(fab_.compute(c), hc_, kernels::owner_rows(static_cast<int>(c), rows), cards_[c].st, block[c], mix_[c],
                                        scratch(static_cast<int>(c)), cards_[c].out);
    ev_[c].norm = e.norm;
    ev_[c].down = e.down;
    ev_[c].mix = e.up;
  }
}

void Head::lm_pick(int rows) {
  const size_t C = cards_.size();
  if(target_pair842() && rows==8 && vpc_==124160 && C==2){
    for(size_t c=0;c<C;++c)ev_[c].lm=kernels::head243::target842(
        fab_.compute(c),cards_[c].out,lm_[c],cards_[c].logits,cards_[c].scratch,target_pair842());
    if(head_shadow842()){
      for(size_t c=0;c<C;++c)kernels::dense_gemm(fab_.compute(c),rows,cards_[c].out,lm_[c],reference842(cards_[c].scratch,vpc_));
    }
    static bool marked=[](){
        std::fprintf(stderr,"S842 target head pair mode=%d rows=8 columns=124160 cards=2\n",target_pair842());
        return true;
    }();
    (void)marked;
  }else{
  for (size_t c = 0; c < C; ++c) ev_[c].lm = kernels::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
  }
  for (size_t c = 0; c < C; ++c)
    ev_[c].pick = kernels::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch,
                                       C > 1 ? &cards_[c].wire : nullptr, cards_[c].tokens, &ev_[c].chunks);
}

void Head::lm_pick(int rows, const std::vector<const bf16 *> &in, const std::vector<int32_t *> &tokens, const std::vector<float *> &logits,
                   const std::vector<kernels::DenseWeights> *w) {
  const size_t C = cards_.size();
  if (in.size() != C || tokens.size() != C || logits.size() != C) throw std::invalid_argument("qwen38 head: lm_pick needs one input, token and logits buffer per card");
  if (w && (w->size() != C || (*w)[0].n != lm_[0].n || (*w)[0].k != lm_[0].k)) throw std::invalid_argument("qwen38 head: lm_pick weights must match lm_head's slice");
  for (size_t c = 0; c < C; ++c) kernels::dense_gemm(fab_.compute(c), rows, in[c], w ? (*w)[c] : lm_[c], logits[c]);
  for (size_t c = 0; c < C; ++c)  // events not kept: events(c) stays the target step's (gpu_span_ms)
    kernels::greedy_pick(fab_.compute(c), logits[c], vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch,
                         C > 1 ? &cards_[c].wire : nullptr, tokens[c]);
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

uint32_t Head::wire_error(int c) {
  uint32_t e = 0;
  const auto *err=cards_[static_cast<size_t>(c)].wire.error;
  if (err && util::env_flag("XEN_DG2_WIRE_GUARD")) return __atomic_load_n(err,__ATOMIC_ACQUIRE);
  if (cards_[static_cast<size_t>(c)].wire.error)
    fab_.compute(static_cast<size_t>(c)).memcpy(&e, cards_[static_cast<size_t>(c)].wire.error, 4).wait();
  return e;
}

}  // namespace xenithium::arch::qwen38
