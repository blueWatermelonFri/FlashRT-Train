// The shared Step translation unit also contains optional schedules (FP32
// streams, image history, fused kernels and adapters). Their configurations
// are rejected before training. Fail closed if a future schedule reaches one.
#include "kernels/kernels.h"

#include <stdexcept>

namespace flashrt_train::kernels {
namespace {
[[noreturn]] void unavailable(const char* op) {
  throw std::runtime_error(std::string(op) + " is unavailable on the split Ascend training schedule");
}
}  // namespace

void zero_row_tail_bf16(uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void cast_f32_to_bf16_rows(const float*, int64_t, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void add_rows_bias_bf16(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t) { unavailable(__func__); }
void bias_gelu_tanh_bf16(uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t) { unavailable(__func__); }
void add_bias_rows_to_bf16(const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void add_table_bias_bf16(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void add_broadcast_rows_bf16_f32(const uint16_t*, const float*, float*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void add_bf16_rows(const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void add_f32_bf16(const float*, const uint16_t*, float*, int64_t) { unavailable(__func__); }
void scale_f32(const float*, float*, float, int64_t) { unavailable(__func__); }
void add_bf16_into_f32(const uint16_t*, float*, int64_t, bool) { unavailable(__func__); }
void add_scaled_f32_into_bf16(const float*, float, uint16_t*, int64_t) { unavailable(__func__); }
void add_scaled_f32(const float*, float, float*, int64_t) { unavailable(__func__); }
void add_rounded_f32_into_bf16(const float*, uint16_t*, int64_t) { unavailable(__func__); }
void linear_ordered_f32(const DTensor&, const float*, const float*, float*, int64_t, int64_t, int64_t, int) { unavailable(__func__); }
bool linear_ordered_list_fits(int64_t, int) { unavailable(__func__); }
void linear_ordered_list_f32(const DTensor&, const float* const*, const float* const*, float* const*, int, int64_t, int64_t,
                             int64_t) { unavailable(__func__); }
void attention_stated_bf16(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, const int32_t*, uint16_t*, float*, float*,
                           int64_t, float, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool) { unavailable(__func__); }
void copy_rows_at(void*, int64_t, const void*, int64_t, const int32_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void add_to_counts(const int32_t*, int32_t*, int32_t, int64_t) { unavailable(__func__); }
void row_inv_rms_f32(const float*, float*, float, int64_t, int64_t) { unavailable(__func__); }
void row_mean_inv_std_f32(const float*, float*, float*, float, int64_t, int64_t) { unavailable(__func__); }
void rms_norm_from_inv_f32_to_bf16(const float*, const float*, const float*, uint16_t*, int64_t, int64_t) { unavailable(__func__); }
void layer_norm_from_stats_f32_to_bf16(const float*, const float*, const float*, const float*, const float*, uint16_t*, int64_t,
                                       int64_t) { unavailable(__func__); }
void layer_norm_f32_to_bf16(const float*, const float*, const float*, uint16_t*, float, int64_t, int64_t) { unavailable(__func__); }
void embedding_gather_f32(const float*, const int64_t*, float*, int64_t, int64_t) { unavailable(__func__); }
void gated_residual_fma_bf16(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void row_inv_rms_tree(const uint16_t*, float*, float, int64_t, int64_t, int, float*) { unavailable(__func__); }
void row_mean_inv_std_tree(const uint16_t*, float*, float*, float, int64_t, int64_t, float*) { unavailable(__func__); }
void layer_norm_fma_from_stats_bf16(const uint16_t*, const float*, const float*, const uint16_t*, const uint16_t*, uint16_t*,
                                    int64_t, int64_t) { unavailable(__func__); }
void ada_rms_norm_fma_from_inv_bf16(const uint16_t*, const float*, const DTensor&, uint16_t*, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void masked_softmax_with_probs_bf16(const uint16_t*, const uint8_t*, uint16_t*, float*, float, int64_t, int64_t, int64_t, int64_t,
                                    int64_t, int64_t) { unavailable(__func__); }
void masked_softmax_f32_logits(const float*, const uint8_t*, uint16_t*, float, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void masked_softmax_with_probs_f32_logits(const float*, const uint8_t*, uint16_t*, float*, float, int64_t, int64_t, int64_t,
                                          int64_t, int64_t, int64_t) { unavailable(__func__); }
void compact_keys_u8(const uint8_t*, int64_t, int64_t, int32_t*, int32_t*, int64_t, int32_t*, int64_t) { unavailable(__func__); }
void gather_rows_index(void*, int64_t, const void*, int64_t, const int32_t*, int64_t, const int32_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void attention_probs_by_rank(const uint16_t*, const float*, const int32_t*, const int32_t*, float*, uint16_t*, int64_t, int64_t,
                             int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void im2col_patches_channels_last_bf16(const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void conv_weight_channels_last_bf16(const float*, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void gelu_tanh_backward_with_act_bf16(const uint16_t*, const uint16_t*, uint16_t*, uint16_t*, int64_t) { unavailable(__func__); }
void geglu_rows_bf16(const uint16_t*, const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void geglu_backward_rows_bf16(const uint16_t*, const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*, uint16_t*, int64_t,
                              int64_t, int64_t) { unavailable(__func__); }
void geglu_logistic_bf16(const uint16_t*, const uint16_t*, uint16_t*, int64_t) { unavailable(__func__); }
void geglu_logistic_rows_bf16(const uint16_t*, const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void geglu_logistic_backward_bf16(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, uint16_t*, int64_t) { unavailable(__func__); }
void geglu_logistic_backward_rows_bf16(const uint16_t*, const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*, uint16_t*,
                                       int64_t, int64_t, int64_t) { unavailable(__func__); }
void geglu_backward_with_product_rows_bf16(const uint16_t*, const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*, int64_t,
                                           uint16_t*, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void geglu_logistic_backward_with_product_rows_bf16(const uint16_t*, const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*,
                                                    int64_t, uint16_t*, uint16_t*, int64_t, int64_t, int64_t) { unavailable(__func__); }
void rms_norm_backward_f32(const float*, const float*, const float*, const float*, float*, float*, int64_t, int64_t, bool) { unavailable(__func__); }
void layer_norm_backward_f32(const float*, const float*, const float*, const float*, const float*, float*, float*, float*, int64_t,
                             int64_t, bool) { unavailable(__func__); }
void masked_softmax_backward_f32_logits(const float*, const uint8_t*, const uint16_t*, uint16_t*, float, int64_t, int64_t, int64_t,
                                        int64_t, int64_t) { unavailable(__func__); }
void masked_softmax_backward_with_probs_bf16(const uint16_t*, const uint8_t*, const uint16_t*, uint16_t*, uint16_t*, float,
                                             int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void masked_softmax_backward_with_probs_f32_logits(const float*, const uint8_t*, const uint16_t*, uint16_t*, uint16_t*, float,
                                                   int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void masked_softmax_backward_from_probs_bf16(const float*, const uint8_t*, const uint16_t*, uint16_t*, float, int64_t, int64_t,
                                             int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void embedding_backward_accumulate_f32(const float*, const int64_t*, const int64_t*, const int64_t*, float*, const int64_t*,
                                       int64_t, int64_t) { unavailable(__func__); }
void temporal_posemb_bf16(uint16_t*, int64_t, int64_t) { unavailable(__func__); }
void add_frame_table_bf16(uint16_t*, const uint16_t*, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void frames_to_time_major_bf16(const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void time_major_to_frames_bf16(const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void causal_mask(uint8_t*, int64_t, int64_t) { unavailable(__func__); }
void temporal_attention_forward_bf16(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, float, int64_t, int64_t,
                                     int64_t, int64_t, int64_t) { unavailable(__func__); }
void temporal_attention_backward_bf16(const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, uint16_t*,
                                      uint16_t*, float, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void vision_attention_forward_bf16(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, float*, float*, float, int64_t,
                                   int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void vision_attention_backward_bf16(const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, const float*, const float*,
                                    float*, uint16_t*, uint16_t*, uint16_t*, float, int64_t, int64_t, int64_t, int64_t, int64_t) { unavailable(__func__); }
void layer_norm_backward_f32(const float*, const float*, const float*, const float*, const float*, float*, float*, float*, int64_t,
                             int64_t, bool, float*) { unavailable(__func__); }
void rms_norm_backward_f32(const float*, const float*, const float*, const float*, float*, float*, int64_t, int64_t, bool, float*) { unavailable(__func__); }

}  // namespace flashrt_train::kernels
