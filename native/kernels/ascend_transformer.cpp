#include "kernels/kernels.h"

#include "core/ascend_ops.h"
#include "kernels/ascend_rows.h"
#include "kernels/ascend_transformer.h"

#include <cmath>

namespace flashrt_train::kernels {
namespace {
using ascend::elements;
using ascend::Span;

DTensor bf16_mod(const uint16_t* p, int64_t batch, int64_t dim) {
  return {const_cast<uint16_t*>(p), {batch, elements(3, dim)}, DType::BF16};
}

Span modulation(const DTensor& t, int64_t batch, int64_t dim) {
  ascend::type(t.dtype);
  const int64_t width = elements(3, dim);
  if (t.shape != std::vector<int64_t>{batch, width}) throw std::invalid_argument("AdaRMSNorm expects modulation [batch, 3*dim]");
  return {t.data, elements(batch, width), dtype_size(t.dtype)};
}

void ada_forward(const uint16_t* x, const float* inv, const DTensor& mod, uint16_t* out, uint16_t* gate, float eps,
                 int64_t batch, int64_t len, int64_t dim) {
  const int64_t rows = elements(batch, len), n = elements(rows, dim);
  const Span input(x, n), params = modulation(mod, batch, dim), y(out, n), g(gate, elements(batch, dim));
  g.separate({input, params, y});
  y.separate({params});
  if (x != out) y.separate({input});
  DeviceBuffer scratch;
  if (inv) {
    Span(inv, rows).separate({y, g});
  } else {
    if (!(eps > 0) || !std::isfinite(eps)) throw std::invalid_argument("AdaRMSNorm requires finite positive epsilon");
    scratch = DeviceBuffer(ascend::bytes(rows, sizeof(float)));
    row_inv_rms(x, static_cast<float*>(scratch.data()), eps, rows, dim);
    inv = static_cast<const float*>(scratch.data());
  }
  ascend::launch_ada_apply(ascend::stream(), x, inv, mod.data, mod.dtype == DType::F32, out, gate, batch, len, dim);
  ascend::finish("ada_rms_norm_bf16", n);
}

bool rotate(const uint16_t* x, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* y,
            int64_t out_len, int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t dim, bool backward, bool aligned_only) {
  const int64_t width = elements(heads, dim);
  const int64_t in_size = elements(elements(batch, in_len), width), out_size = elements(elements(batch, out_len), width);
  if (count < 0 || in_first < 0 || out_first < 0 || count > in_len - in_first || count > out_len - out_first)
    throw std::invalid_argument("RoPE tokens outside the layouts");
  const int64_t table = batch * (backward ? in_len : out_len) * dim;
  Span(y, out_size).separate({{x, in_size}, {cos, table}, {sin, table}});
  const bool aligned = dim % 16 == 0 && ((uintptr_t(x) | uintptr_t(cos) | uintptr_t(sin) | uintptr_t(y)) % 16 == 0);
  if (aligned_only && !aligned) return false;
  if (dim % 2 != 0) throw std::invalid_argument("RoPE requires an even head dimension");
  if (!count) return true;
  ascend::launch_rope(ascend::stream(), x, in_len, in_first, cos, sin, y, out_len, out_first, batch, count, heads, dim, backward, aligned);
  ascend::finish(backward ? "rope_backward_bf16" : "rope_bf16", batch * count * width);
  return true;
}

}  // namespace

void ada_rms_norm_bf16(const uint16_t* x, const DTensor& mod, uint16_t* out, uint16_t* gate, float eps, int64_t batch, int64_t len, int64_t dim) {
  ada_forward(x, nullptr, mod, out, gate, eps, batch, len, dim);
}

void ada_rms_norm_bf16(const uint16_t* x, const uint16_t* mod, uint16_t* out, uint16_t* gate, float eps, int64_t batch, int64_t len, int64_t dim) {
  ada_rms_norm_bf16(x, bf16_mod(mod, batch, dim), out, gate, eps, batch, len, dim);
}

void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const DTensor& mod, uint16_t* out, uint16_t* gate,
                                int64_t batch, int64_t len, int64_t dim) {
  if (!inv) throw std::invalid_argument("AdaRMSNorm requires inverse RMS values");
  ada_forward(x, inv, mod, out, gate, 0.f, batch, len, dim);
}

void ada_rms_norm_from_inv_bf16(const uint16_t* x, const float* inv, const uint16_t* mod, uint16_t* out, uint16_t* gate,
                                int64_t batch, int64_t len, int64_t dim) {
  ada_rms_norm_from_inv_bf16(x, inv, bf16_mod(mod, batch, dim), out, gate, batch, len, dim);
}

void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const DTensor& mod, const uint16_t* dy, const uint16_t* dgate,
                                uint16_t* dx, const DTensor& dmod, int64_t batch, int64_t len, int64_t dim) {
  if (mod.dtype != dmod.dtype) throw std::invalid_argument("AdaRMSNorm modulation gradient dtype mismatch");
  const int64_t rows = elements(batch, len), n = elements(rows, dim);
  const Span grad(dx, n), dm = modulation(dmod, batch, dim);
  dm.separate({grad, {dy, n}});
  for (const auto& dst : {grad, dm}) dst.separate({{x, n}, {inv, rows}, modulation(mod, batch, dim), {dgate, batch * dim}});
  if (dx != dy) grad.separate({{dy, n}});
  const bool f32 = mod.dtype == DType::F32;
  ascend::launch_ada_mod(ascend::stream(), x, inv, dy, dgate, dmod.data, f32, batch, len, dim);
  ascend::finish("ada_rms_norm_backward_bf16 dmod", batch * dim);
  // Each sample shares one scale vector across its tokens. Once dmod is
  // complete the regular RMSNorm backward may overwrite dy in place.
  for (int64_t b = 0; b < batch; ++b) {
    const auto* scale = static_cast<const char*>(mod.data) + b * 3 * dim * dtype_size(mod.dtype);
    const int64_t start = b * len * dim;
    ascend::launch_norm_dx(ascend::stream(), x + start, nullptr, inv + b * len, scale, f32, dy + start, dx + start, len, dim, nullptr);
    ascend::finish("ada_rms_norm_backward_bf16 dx", len * dim);
  }
}

void ada_rms_norm_backward_bf16(const uint16_t* x, const float* inv, const uint16_t* mod, const uint16_t* dy, const uint16_t* dgate,
                                uint16_t* dx, uint16_t* dmod, int64_t batch, int64_t len, int64_t dim) {
  ada_rms_norm_backward_bf16(x, inv, bf16_mod(mod, batch, dim), dy, dgate, dx, bf16_mod(dmod, batch, dim), batch, len, dim);
}

void rope_bf16(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, uint16_t* out, int64_t batch, int64_t len, int64_t heads, int64_t dim) {
  rotate(x, len, 0, cos, sin, out, len, 0, batch, len, heads, dim, false, false);
}

bool rope_rows_bf16(const uint16_t* x, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* out,
                    int64_t out_len, int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t dim) {
  return rotate(x, in_len, in_first, cos, sin, out, out_len, out_first, batch, count, heads, dim, false, true);
}

void rope_backward_bf16(const uint16_t* dy, const uint16_t* cos, const uint16_t* sin, uint16_t* dx, int64_t batch, int64_t len, int64_t heads,
                        int64_t dim) {
  rotate(dy, len, 0, cos, sin, dx, len, 0, batch, len, heads, dim, true, false);
}

bool rope_backward_rows_bf16(const uint16_t* dy, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin, uint16_t* dx,
                             int64_t out_len, int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t dim) {
  return rotate(dy, in_len, in_first, cos, sin, dx, out_len, out_first, batch, count, heads, dim, true, true);
}

void rope_backward_tokens_bf16(const uint16_t* dy, const uint16_t* cos, const uint16_t* sin, uint16_t* dx, int64_t batch, int64_t len,
                               int64_t heads, int64_t dim, int64_t first, int64_t count) {
  rotate(dy, len, first, cos, sin, dx, len, first, batch, count, heads, dim, true, false);
}

// The caller owns the vocabulary extent and constructs the grouped index
// arrays. As in inputs_objective.cu, only the device knows the active count.
void embedding_gather_bf16(const uint16_t* table, const int64_t* ids, uint16_t* out, int64_t count, int64_t dim) {
  const int64_t n = elements(count, dim);
  Span(out, n).separate({{table, dim}, {ids, count}});
  ascend::launch_gather(ascend::stream(), table, ids, out, n, dim);
  ascend::finish(__func__, n);
}

void embedding_backward_accumulate_bf16(const uint16_t* grad, const int64_t* ids, const int64_t* offsets, const int64_t* order,
                                        uint16_t* table_grad, const int64_t* count, int64_t max_unique, int64_t dim) {
  const int64_t n = elements(max_unique, dim);
  Span(table_grad, dim).separate({{grad, dim}, {ids, 1}, {offsets, 1}, {order, 1}, {count, 1}});
  ascend::launch_embedding_grad(ascend::stream(), grad, ids, offsets, order, table_grad, count, n, dim);
  ascend::finish(__func__, n);
}

}  // namespace flashrt_train::kernels
