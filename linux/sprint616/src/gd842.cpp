// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/dg2_xmx.hpp"
#include "xenithium/kernels/comm/wire.hpp"
namespace xenithium::kernels {
using T842=sycl::ext::oneapi::bfloat16;
extern "C" bool q4_send842(sycl::queue *q,int rows,const T842 *x,const DenseWeights *m,float *tmp,int want,const PairWire *w,T842 *out,sycl::event *write,sycl::event *read,int source);
}
#include <cstdlib>
// Xenithium · Gated DeltaNet decode block.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "linear_attention/gdn_core.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

using namespace gdn_detail;

// The core for this call: 4-row segments here, 8-row segments or an 8-row log in gdn_core8.cpp (both 128 GRF), past 8
// rows the 16-row tree core (the 256-GRF library).
template <bool SWISH>
sycl::event core_launch(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                        bf16 *core_out) {
  const int sr = st.seg ? seg_size(rows, st.seg_rows) : rows;
  // segments or replays past 8 rows (a 16-row tree, the step after one)
  if (sr > kGdnMaxRows || st.accept_max > kGdnMaxRows) return core_launch16_tree<SWISH>(q, s, rows, x, w, st, parity, ystep, core_out);
  if (st.tree) return core_launch8_tree<SWISH>(q, s, rows, x, w, st, parity, ystep, core_out);
  if (sr > kGdnRows || st.accept_max > kGdnRows) return core_launch8<SWISH>(q, s, rows, x, w, st, parity, ystep, core_out);
  return core_launch_km<SWISH, kGdnRows>(q, s, rows, x, w, st, parity, ystep, core_out);
}

}  // namespace

GdnEvents gdn_decode(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                     const GdnScratch &sc, const PairWire *wire, int wire_parity, bf16 *out, int qkvz_ks, int out_ks) {
  // A step carries up to 8 rows (rows.hpp), but one sequence's segment at most kGdnRows: the core is
  // per (value head, segment) and stages 2 x kGdnRows rows.
  // A segment holds up to GdnState:log_rows rows (4, or 8 with an 8-row log: the 8-row core)
  if (st.log_rows != kGdnRows && st.log_rows != kGdnMaxRows && st.log_rows != kGdnWideRows) throw std::invalid_argument("gdn_decode: log_rows 4, 8 or 16");
  // a 16-row log's segments / replays past 8 rows run the 16-row tree core: records only
  if (st.log_rows == kGdnWideRows && (!st.seg || !st.tree_S)) throw std::invalid_argument("gdn_decode: a 16-row log runs on records with tree_S");
  if (rows < 1 || rows > kMaxRows || (!st.seg && rows > st.log_rows) || st.accept_max > st.log_rows)
    throw std::invalid_argument("gdn_decode: rows 1..log_rows per sequence, 1.." + std::to_string(kMaxRows) + " per step");
  if (s.k_dim != kD || s.v_dim != kD || s.k_heads % s.cards || s.v_heads % s.cards || s.v_heads % s.k_heads || s.hidden % 64)
    throw std::invalid_argument("gdn_decode: head dims must be 128, heads must split over the cards, hidden % 64 == 0");
  if (w.qkvz.n < s.qkvz_n() || w.qkvz.k != s.hidden || w.out.n != s.hidden || w.out.k != s.val_w() || !w.a || !w.b || !w.conv || !w.a_log ||
      !w.dt_bias || !w.norm)
    throw std::invalid_argument("gdn_decode: weight shapes do not match the shape");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("gdn_decode: a wire is needed exactly with more than one card");
  if (st.seg && (!sc.y || !seg_rows_ok(rows, st.seg_rows, kSegRec) || seg_size(rows, st.seg_rows) > st.log_rows || seg_count(rows, st.seg_rows) > kMaxSegs))
    throw std::invalid_argument("gdn_decode: several sequences need the step scratch y and 1..rows rows per segment");
  if (st.tree && (!st.seg || !st.tree_S || st.log_rows < kGdnMaxRows || seg_size(rows, st.seg_rows) > kTreeRows))
    throw std::invalid_argument("gdn_decode: a tree step needs records, tree_S, an 8- or 16-row log and segments of <= 16 rows");
  parity &= 1;
  GdnEvents e;
  // each matrix W4 or int8 on its own (qwen38 --gdn-w4 int4-qkvz: int4 qkvz, int8 out)
  if ((w.qkvz4.w && (!w.qkvz4.valid() || w.qkvz4.n != w.qkvz.n || w.qkvz4.k != w.qkvz.k)) || (w.out4.w && (!w.out4.valid() || w.out4.n != w.out.n || w.out4.k != w.out.k)))
    throw std::invalid_argument("gdn_decode: the W4 matrices must carry the same (n, k) as the stride fields");
  if (s.hidden == 2048 && s.val_w() == 2048 && rows <= 8) {
    static const bool tuned=[](){const char *v=std::getenv("XEN_DG2_GDN_KS");return v && *v=='1';}();
    if (tuned) { qkvz_ks=4; out_ks=16; }
  }
  float *yproj = st.seg ? sc.y : st.y[parity];
  e.qkvz = w.qkvz4.w ? w4a16_gemm_rows(q, rows, x, w.qkvz4.w, w.qkvz4.scales, yproj, w.qkvz4.n, w.qkvz4.k, qkvz_ks)
                     : dense_gemm(q, rows, x, w.qkvz, yproj, qkvz_ks);
  e.core = s.swish ? core_launch<true>(q, s, rows, x, w, st, parity, sc.y, sc.core) : core_launch<false>(q, s, rows, x, w, st, parity, sc.y, sc.core);
  if(!w.out4.w && out && q4_send842(&q,rows,sc.core,&w.out,sc.partial,out_ks>0?out_ks:kOutKSplit,wire,out,&e.out,&e.reduce,0))return e;
  e.out = w.out4.w ? w4a16_gemm_rows(q, rows, sc.core, w.out4.w, w.out4.scales, sc.partial, w.out4.n, w.out4.k, out_ks)
                   : dense_gemm(q, rows, sc.core, w.out, sc.partial, out_ks > 0 ? out_ks : kOutKSplit);
  if (!out) {  // the sum is left to the next mixer (hc_pair_combine_norm reads sc.partial)
    e.reduce = e.out;
    return e;
  }
  e.reduce = pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}


} // namespace xenithium::kernels
