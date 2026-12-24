#include "kernels/ascend_activation.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "core/ascend_ops.h"
#include "kernels/kernels.h"

namespace flashrt_train {
namespace {

using ascend::Span;
using ascend::elements;

// Elementwise aliases must be exact. A shifted alias races another lane.
template <typename T>
void elementwise(const T* in, T* out, int64_t n) {
  const Span dst(out, n);
  if (in != out) dst.separate({{in, n}});
}

template <typename T>
void backward(const T* x, const T* grad_out, T* grad_in, int64_t n) {
  elementwise(grad_out, grad_in, n);
  Span(grad_in, n).separate({{x, n}});
}

}  // namespace

void ascend::tanh_f32(const float* x, float* out, int64_t n) {
  elementwise(x, out, n);
  launch_tanh(stream(), x, out, n);
  finish(__func__, n);
}

namespace kernels {

// The single-stream runtime completes each operation before returning.
// Use the same device copies and zero fill as the rest of the layout.
void zero_bytes(void* dst, int64_t nbytes) {
  if (!nbytes) return;
  const Span range(dst, nbytes, 1);
  zero_device(dst, range.size);
}

void copy_rows(void* dst, int64_t dst_pitch, const void* src, int64_t src_pitch, int64_t width, int64_t rows) {
  if (width < 0 || rows < 0 || dst_pitch < 0 || src_pitch < 0) throw std::invalid_argument("copy_rows: negative extent");
  if (!width || !rows) return;
  auto span = [&](const void* p, int64_t pitch) {
    // A single contiguous copy uses zero pitches in Step::copy_of.
    if (rows > 1 && (pitch < width || pitch > (std::numeric_limits<int64_t>::max() - width) / (rows - 1)))
      throw std::invalid_argument("copy_rows: invalid pitch or size overflow");
    return Span(p, (rows - 1) * pitch + width, 1);
  };
  span(dst, dst_pitch).separate({span(src, src_pitch)});
  if (rows == 1) copy_device_to_device(dst, src, width);
  else copy_device_to_device_2d(dst, dst_pitch, src, src_pitch, width, rows);
}

void scale_bf16(const uint16_t* in, uint16_t* out, float scale, int64_t n) {
  if (!std::isfinite(scale)) throw std::invalid_argument("scale_bf16: nonfinite scale");
  elementwise(in, out, n);
  ascend::launch_scale(ascend::stream(), in, out, scale, n);
  ascend::finish(__func__, n);
}

void gelu_tanh_bf16(const uint16_t* in, uint16_t* out, int64_t n) {
  elementwise(in, out, n);
  ascend::launch_gelu(ascend::stream(), in, nullptr, nullptr, out, nullptr, n);
  ascend::finish(__func__, n);
}

void gelu_tanh_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  backward(x, grad_out, grad_in, n);
  ascend::launch_gelu(ascend::stream(), x, nullptr, grad_out, grad_in, nullptr, n);
  ascend::finish(__func__, n);
}

void geglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
  elementwise(gate, out, n);
  elementwise(up, out, n);
  ascend::launch_gelu(ascend::stream(), gate, up, nullptr, out, nullptr, n);
  ascend::finish(__func__, n);
}

void geglu_backward_bf16(const uint16_t* gate, const uint16_t* up, const uint16_t* grad_out, uint16_t* grad_up, uint16_t* grad_gate, int64_t n) {
  elementwise(up, grad_up, n);
  elementwise(gate, grad_gate, n);
  elementwise(grad_out, grad_gate, n);
  Span(grad_up, n).separate({{gate, n}, {grad_out, n}, {grad_gate, n}});
  Span(grad_gate, n).separate({{up, n}});
  ascend::launch_gelu(ascend::stream(), gate, up, grad_out, grad_gate, grad_up, n);
  ascend::finish(__func__, n);
}

void silu_f32(const float* in, float* out, int64_t n) {
  elementwise(in, out, n);
  ascend::launch_silu(ascend::stream(), in, nullptr, out, n);
  ascend::finish(__func__, n);
}

void silu_backward_f32(const float* x, const float* grad_out, float* grad_in, int64_t n) {
  backward(x, grad_out, grad_in, n);
  ascend::launch_silu(ascend::stream(), x, grad_out, grad_in, n);
  ascend::finish(__func__, n);
}

void silu_bf16(const uint16_t* in, uint16_t* out, int64_t n) {
  elementwise(in, out, n);
  ascend::launch_silu(ascend::stream(), in, nullptr, out, n);
  ascend::finish(__func__, n);
}

void silu_backward_bf16(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_in, int64_t n) {
  backward(x, grad_out, grad_in, n);
  ascend::launch_silu(ascend::stream(), x, grad_out, grad_in, n);
  ascend::finish(__func__, n);
}

void gated_residual_bf16(const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t batch, int64_t len, int64_t dim) {
  const int64_t columns = elements(batch, dim), n = elements(columns, len);
  elementwise(x, out, n);
  Span(out, n).separate({{y, n}, {gate, columns}});
  ascend::launch_gated(ascend::stream(), x, y, gate, out, n, len, dim);
  ascend::finish(__func__, n);
}

void gated_residual_backward_bf16(const uint16_t* grad_out, const uint16_t* y, const uint16_t* gate, uint16_t* grad_y,
                                  uint16_t* grad_gate, int64_t batch, int64_t len, int64_t dim) {
  const int64_t columns = elements(batch, dim), n = elements(columns, len);
  elementwise(grad_out, grad_y, n);
  Span(grad_y, n).separate({{y, n}, {gate, columns}});
  Span(grad_gate, columns).separate({{grad_out, n}, {y, n}, {gate, columns}, {grad_y, n}});
  ascend::launch_gated_backward(ascend::stream(), grad_out, y, gate, grad_y, grad_gate, columns, len, dim);
  ascend::finish(__func__, n);
}

}  // namespace kernels
}  // namespace flashrt_train
