// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
namespace xenithium::kernels {
inline constexpr int kCandidate126=32;
inline constexpr size_t kWire126=2 * kMaxRows * kCandidate126 * 2, kWire126x4=2 * kWire126;
size_t df126_topk_scratch_bytes(int n);
sycl::event df126_topk(sycl::queue &q, const float *logits, int ld, int rows, int n, int col_base, void *scratch, const DfTopkWire *wire, uint64_t *keys);
sycl::event df126_select(sycl::queue &q, int segs, int seg_rows, const uint64_t *keys, const float *hp, int rank, const df_bf16 *pred_cb, const df_bf16 *succ_cb,
                      const int32_t *anchors, int sub_k, int sub_s0, int32_t *drafts, const DraftNoiseRec *noise);
void df126_topk_ref(const float *row, int n, int col_base, uint64_t *keys);
void df126_select_ref(int seg_rows, const uint64_t *keys, const float *hp, int rank, const uint16_t *pred_cb, const uint16_t *succ_cb, int32_t anchor, int sub_k,
                   int sub_s0, int32_t *drafts, const DraftNoiseRec *noise);
}
