// Host checks for packed SIMT operations. Validate all outputs before the
// first launch, including the statistics and gradients of a multi-pass norm.
#include "kernels/kernels.h"

#include "core/ascend_ops.h"
#include "kernels/ascend_rows.h"

#include <cmath>
#include <initializer_list>
#include <limits>

namespace flashrt_train::kernels {
namespace {
using ascend::elements;
static_assert(kReduceChunk == ascend::kRowChunk);

struct Span {
  const void* ptr;
  size_t size;

  Span(const void* p, int64_t n, size_t item) : ptr(p), size(ascend::bytes(n, item)) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    if (!p || address % item) throw std::invalid_argument("null or unaligned row operand");
    if (size > size_t(std::numeric_limits<ptrdiff_t>::max()) || size > std::numeric_limits<uintptr_t>::max() - address)
      throw std::invalid_argument("row operand span overflow");
  }
  template <typename T>
  Span(const T* p, int64_t n) : Span(p, n, sizeof(T)) {}

  void separate(std::initializer_list<Span> others) const {
    const auto a = reinterpret_cast<uintptr_t>(ptr);
    for (const auto& other : others) {
      const auto b = reinterpret_cast<uintptr_t>(other.ptr);
      if (a <= b ? b - a < size : a - b < other.size) throw std::invalid_argument("overlapping row operands");
    }
  }
};

int64_t count(const DTensor& t) {
  int64_t n = 1;
  for (auto d : t.shape) n = elements(n, d);
  return n;
}

template <typename T>
void table_add(const T* x, const T* table, T* out, int64_t rows, int64_t row_len, int64_t dim) {
  const int64_t width = elements(row_len, dim), n = elements(rows, width);
  const Span dst(out, n);
  dst.separate({{table, width}});
  if (out != x) dst.separate({{x, n}});
  ascend::launch_table(ascend::stream(), sizeof(T) == 2, x, table, out, n, width);
  ascend::finish("add_broadcast_rows", n);
}

void check_stats(const uint16_t* x, const float* mean, const float* inv, float eps, int64_t rows, int64_t dim) {
  const Span data(x, elements(rows, dim)), mu(mean, rows), scale(inv, rows);
  if (!(eps > 0) || !std::isfinite(eps)) throw std::invalid_argument("LayerNorm requires finite positive epsilon");
  mu.separate({data, scale});
  scale.separate({data});
}

void check_affine(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, int64_t rows, int64_t dim) {
  const int64_t n = elements(rows, dim);
  const Span dst(out, n);
  dst.separate({{weight, dim}, {bias, dim}});
  if (out != x) dst.separate({{x, n}});
}

void swap_axes(const uint16_t* in, uint16_t* out, int64_t batch, int64_t outer, int64_t inner, int64_t width) {
  const int64_t n = elements(elements(batch, outer), elements(inner, width));
  Span(out, n).separate({{in, n}});
  ascend::launch_permute(ascend::stream(), in, out, n, outer, inner, width);
  ascend::finish("permute_bf16", n);
}

void softmax(const uint16_t* logits, const uint8_t* mask, const uint16_t* grad, uint16_t* out, float scale,
             int64_t batch, int64_t q_len, int64_t heads, int64_t keys, int64_t pitch) {
  if (pitch == 0) pitch = keys;
  if (keys < 1 || pitch < keys || !std::isfinite(scale)) throw std::invalid_argument("invalid softmax key count, pitch or scale");
  const int64_t queries = elements(batch, q_len), rows = elements(queries, heads);
  const int64_t span = elements(rows, pitch) - (pitch - keys);
  const Span dst(out, span);
  dst.separate({{logits, span}});
  if (mask) dst.separate({{mask, queries * pitch - (pitch - keys)}});
  if (grad && grad != out) dst.separate({{grad, span}});
  ascend::launch_softmax(ascend::stream(), logits, mask, grad, out, scale, rows, heads, keys, pitch);
  ascend::finish(grad ? "masked_softmax_backward_bf16" : "masked_softmax_bf16", rows * keys);
}

}  // namespace

void im2col_patches(const DTensor& images, const DTensor& out, int64_t batch, int64_t channels, int64_t size, int64_t patch) {
  ascend::type(images.dtype);
  ascend::type(out.dtype);
  const int64_t n = elements(elements(batch, channels), elements(size, size));
  if (patch <= 0 || size % patch) throw std::invalid_argument("im2col_patches: patch must divide image size");
  const auto& s = images.shape;
  // The caller flattens batch and frame count in the five-dimensional form.
  const bool valid = (s.size() == 4 && s[0] == batch) || (s.size() == 5 && elements(s[0], s[1]) == batch);
  const int64_t side = size / patch;
  if (!valid || s[s.size() - 3] != channels || s[s.size() - 2] != size || s.back() != size ||
      out.shape != std::vector<int64_t>{batch, side * side, channels * patch * patch})
    throw std::invalid_argument("im2col_patches: expected packed NCHW images and channel-first patches");
  Span(out.data, n, dtype_size(out.dtype)).separate({{images.data, n, dtype_size(images.dtype)}});
  ascend::launch_patches(ascend::stream(), images.data, images.dtype == DType::BF16, out.data, out.dtype == DType::BF16, n, channels, size, patch);
  ascend::finish(__func__, n);
}

void add_broadcast_rows_f32(const float* x, const float* table, float* out, int64_t rows, int64_t row_len, int64_t dim) {
  table_add(x, table, out, rows, row_len, dim);
}

void add_broadcast_rows_bf16(const uint16_t* x, const uint16_t* table, uint16_t* out, int64_t rows, int64_t row_len, int64_t dim) {
  table_add(x, table, out, rows, row_len, dim);
}

void add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
  const Span dst(out, n);
  if (out != a) dst.separate({{a, n}});
  if (out != b) dst.separate({{b, n}});
  ascend::launch_table(ascend::stream(), true, a, b, out, n, n);
  ascend::finish(__func__, n);
}

void permute_blhd_to_bhld_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads, int64_t head_dim) {
  swap_axes(in, out, batch, len, heads, head_dim);
}

void permute_bhld_to_blhd_bf16(const uint16_t* in, uint16_t* out, int64_t batch, int64_t len, int64_t heads, int64_t head_dim) {
  swap_axes(in, out, batch, heads, len, head_dim);
}

void exp_f32(const float* in, float* out, int64_t n) {
  const Span dst(out, n);
  if (in != out) dst.separate({{in, n}});
  ascend::launch_exp(ascend::stream(), in, out, n);
  ascend::finish(__func__, n);
}

void masked_softmax_bf16(const uint16_t* logits, const uint8_t* allowed, uint16_t* out, float scale, int64_t batch,
                         int64_t q_len, int64_t heads, int64_t k_len, int64_t k_pitch) {
  softmax(logits, allowed, nullptr, out, scale, batch, q_len, heads, k_len, k_pitch);
}

void masked_softmax_backward_bf16(const uint16_t* logits, const uint8_t* allowed, const uint16_t* grad_probs,
                                  uint16_t* grad_logits, float scale, int64_t batch, int64_t q_len, int64_t heads,
                                  int64_t k_len, int64_t k_pitch) {
  if (!grad_probs) throw std::invalid_argument("masked_softmax_backward_bf16: missing probability gradient");
  softmax(logits, allowed, grad_probs, grad_logits, scale, batch, q_len, heads, k_len, k_pitch);
}

void sum_rows_accumulate(const DTensor& grad, const DTensor& accum, int64_t rows, int64_t cols, bool accumulate) {
  ascend::type(grad.dtype);
  const int64_t n = elements(rows, cols);
  if (grad.dtype != accum.dtype || count(grad) != n || count(accum) != cols)
    throw std::invalid_argument("sum_rows_accumulate: inconsistent gradient layout or dtype");
  const size_t item = dtype_size(grad.dtype);
  Span(accum.data, cols, item).separate({{grad.data, n, item}});
  ascend::launch_column_sum(ascend::stream(), grad.dtype == DType::BF16, grad.data, accum.data, rows, cols, accumulate);
  ascend::finish(__func__, n);
}

void sum_rows_accumulate_bf16(const uint16_t* grad, uint16_t* accum, int64_t rows, int64_t cols, bool accumulate) {
  sum_rows_accumulate({const_cast<uint16_t*>(grad), {rows, cols}, DType::BF16}, {accum, {cols}, DType::BF16}, rows, cols, accumulate);
}

// One lane can traverse an entire row without dimension-dependent local storage.
bool row_norm_fits(int64_t dim) { return dim > 0; }

void row_mean_inv_std(const uint16_t* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim) {
  check_stats(x, mean, inv, eps, rows, dim);
  ascend::launch_stats(ascend::stream(), x, mean, inv, eps, rows, dim, nullptr, false, nullptr, nullptr);
  ascend::finish(__func__, rows * dim);
}

void layer_norm_from_stats_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight, const uint16_t* bias,
                                uint16_t* out, int64_t rows, int64_t dim) {
  check_affine(x, weight, bias, out, rows, dim);
  Span(out, rows * dim).separate({{mean, rows}, {inv, rows}});
  ascend::launch_norm(ascend::stream(), x, mean, inv, weight, false, bias, out, rows, dim);
  ascend::finish(__func__, rows * dim);
}

void layer_norm_rows_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float* mean, float* inv, float eps,
                          int64_t rows, int64_t dim) {
  check_affine(x, weight, bias, out, rows, dim);
  for (float* stat : {mean, inv}) Span(stat, rows).separate({{weight, dim}, {bias, dim}, {out, rows * dim}});
  check_stats(x, mean, inv, eps, rows, dim);
  ascend::launch_stats(ascend::stream(), x, mean, inv, eps, rows, dim, weight, false, bias, out);
  ascend::finish(__func__, rows * dim);
}

void layer_norm_bf16(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out, float eps, int64_t rows, int64_t dim) {
  check_affine(x, weight, bias, out, rows, dim);
  DeviceBuffer mean(ascend::bytes(rows, sizeof(float))), inv(mean.nbytes());
  layer_norm_rows_bf16(x, weight, bias, out, static_cast<float*>(mean.data()), static_cast<float*>(inv.data()), eps, rows, dim);
}

void layer_norm_backward_bf16(const uint16_t* x, const float* mean, const float* inv, const uint16_t* weight,
                              const uint16_t* grad_out, uint16_t* grad_x, uint16_t* grad_weight, uint16_t* grad_bias,
                              int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual) {
  const int64_t n = elements(rows, dim);
  const Span dx(grad_x, n), dw(grad_weight, dim), db(grad_bias, dim);
  dx.separate({dw, db});
  dw.separate({db});
  for (const auto& dest : {dx, dw, db}) {
    dest.separate({{x, n}, {mean, rows}, {inv, rows}, {weight, dim}});
    if (dest.ptr != grad_x || grad_out != grad_x) dest.separate({{grad_out, n}});
  }
  if (residual && residual != grad_x) Span(residual, n).separate({dx, dw, db});
  ascend::launch_norm_dw_db(ascend::stream(), x, mean, inv, grad_out, grad_weight, false, grad_bias, rows, dim, accumulate);
  ascend::finish("layer_norm_backward_bf16 dw/db", n);
  ascend::launch_norm_dx(ascend::stream(), x, mean, inv, weight, false, grad_out, grad_x, rows, dim, residual);
  ascend::finish("layer_norm_backward_bf16 dx", n);
}

namespace {

Span rms_weight(const DTensor& w, int64_t dim) {
  ascend::type(w.dtype);
  if (count(w) != dim) throw std::invalid_argument("RMSNorm weight size mismatch");
  return {w.data, dim, dtype_size(w.dtype)};
}

void check_rms(const uint16_t* x, const float* inv, const DTensor& w, uint16_t* out, int64_t rows, int64_t dim) {
  const int64_t n = elements(rows, dim);
  const Span dst(out, n), scale(inv, rows), data(x, n), weight = rms_weight(w, dim);
  scale.separate({data, weight, dst});
  dst.separate({weight});
  if (x != out) dst.separate({data});
}

}  // namespace

void row_inv_rms(const uint16_t* x, float* inv, float eps, int64_t rows, int64_t dim) {
  Span(inv, rows).separate({{x, elements(rows, dim)}});
  if (!(eps > 0) || !std::isfinite(eps)) throw std::invalid_argument("RMSNorm requires finite positive epsilon");
  ascend::launch_stats(ascend::stream(), x, nullptr, inv, eps, rows, dim, nullptr, false, nullptr, nullptr);
  ascend::finish(__func__, rows * dim);
}

void rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& weight, uint16_t* out, int64_t rows, int64_t dim) {
  check_rms(x, inv, weight, out, rows, dim);
  ascend::launch_norm(ascend::stream(), x, nullptr, inv, weight.data, weight.dtype == DType::F32, nullptr, out, rows, dim);
  ascend::finish(__func__, rows * dim);
}

void rms_norm_rows_bf16(const uint16_t* x, const DTensor& weight, uint16_t* out, float* inv, float eps, int64_t rows, int64_t dim) {
  check_rms(x, inv, weight, out, rows, dim);
  if (!(eps > 0) || !std::isfinite(eps)) throw std::invalid_argument("RMSNorm requires finite positive epsilon");
  ascend::launch_stats(ascend::stream(), x, nullptr, inv, eps, rows, dim, weight.data, weight.dtype == DType::F32, nullptr, out);
  ascend::finish(__func__, rows * dim);
}

void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& weight, const uint16_t* grad_out, uint16_t* grad_x,
                            const DTensor& grad_weight, int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual) {
  if (weight.dtype != grad_weight.dtype) throw std::invalid_argument("RMSNorm gradient dtype mismatch");
  const int64_t n = elements(rows, dim);
  const Span dx(grad_x, n), dw = rms_weight(grad_weight, dim);
  dx.separate({dw});
  for (const auto& dest : {dx, dw}) {
    dest.separate({{x, n}, {inv, rows}, rms_weight(weight, dim)});
    if (dest.ptr != grad_x || grad_out != grad_x) dest.separate({{grad_out, n}});
  }
  if (residual && residual != grad_x) Span(residual, n).separate({dx, dw});
  const bool f32 = weight.dtype == DType::F32;
  ascend::launch_norm_dw_db(ascend::stream(), x, nullptr, inv, grad_out, grad_weight.data, f32, nullptr, rows, dim, accumulate);
  ascend::finish("rms_norm_backward_bf16 dw", n);
  ascend::launch_norm_dx(ascend::stream(), x, nullptr, inv, weight.data, f32, grad_out, grad_x, rows, dim, residual);
  ascend::finish("rms_norm_backward_bf16 dx", n);
}

void rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* weight, const uint16_t* grad_out,
                            uint16_t* grad_x, uint16_t* grad_weight, int64_t rows, int64_t dim, bool accumulate, const uint16_t* residual) {
  rms_norm_backward_bf16(x, inv, {const_cast<uint16_t*>(weight), {dim}, DType::BF16}, grad_out, grad_x,
                         {grad_weight, {dim}, DType::BF16}, rows, dim, accumulate, residual);
}

}  // namespace flashrt_train::kernels
