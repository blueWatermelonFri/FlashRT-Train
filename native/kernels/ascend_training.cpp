// Synchronous ACLNN operations for the standalone training checks. All
// elementwise math here is fp32. BF16 operands are promoted before use.
#include "core/ascend_ops.h"
#include "kernels/kernels.h"

#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_div.h>
#include <aclnnop/aclnn_mul.h>
#if __has_include(<aclnnop/aclnn_muls.h>)
#include <aclnnop/aclnn_muls.h>
#endif
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_sub.h>

namespace flashrt_train::kernels {
namespace {
using ascend::Tensor;
using ascend::bytes;
using ascend::check;
using ascend::matrix;
using ascend::run;

void require(const DTensor& t, int64_t n) {
  if (!t.data || n <= 0 || t.numel() != n) throw std::invalid_argument("expected a nonempty tensor of the requested size");
  ascend::type(t.dtype);
}

DeviceBuffer scratch(int64_t n) { return DeviceBuffer(bytes(n, sizeof(float))); }

struct Input {
  DeviceBuffer converted;
  const void* ptr;
  explicit Input(const DTensor& t) : ptr(t.data) {
    if (t.dtype == DType::BF16) {
      converted = scratch(t.numel());
      ascend::cast(t.data, ACL_BF16, converted.data(), ACL_FLOAT, t.numel());
      ptr = converted.data();
    }
  }
};

void store(const void* src, const DTensor& dst) {
  if (dst.dtype == DType::BF16) ascend::cast(src, ACL_FLOAT, dst.data, ACL_BF16, dst.numel());
  else copy_device_to_device(dst.data, src, dst.nbytes());
}

Tensor row(const void* data, int64_t n) { return matrix(data, ACL_FLOAT, 1, n); }

void sub(const Tensor& a, const Tensor& b, const Tensor& out) {
  auto one = ascend::scalar(1);
  uint64_t size = 0;
  aclOpExecutor* exec = nullptr;
  check(aclnnSubGetWorkspaceSize(a.get(), b.get(), one.get(), out.get(), &size, &exec), "aclnnSubGetWorkspaceSize");
  run(exec, size, aclnnSub, "aclnnSub");
}

void mul(const Tensor& a, const Tensor& b, const Tensor& out) {
  uint64_t size = 0;
  aclOpExecutor* exec = nullptr;
  check(aclnnMulGetWorkspaceSize(a.get(), b.get(), out.get(), &size, &exec), "aclnnMulGetWorkspaceSize");
  run(exec, size, aclnnMul, "aclnnMul");
}

void scale(const Tensor& a, float factor, const Tensor& out) {
  auto s = ascend::scalar(factor);
  uint64_t size = 0;
  aclOpExecutor* exec = nullptr;
  check(aclnnMulsGetWorkspaceSize(a.get(), s.get(), out.get(), &size, &exec), "aclnnMulsGetWorkspaceSize");
  run(exec, size, aclnnMuls, "aclnnMuls");
}

// Reduce dimension 0 in FP32. The reduction order is CANN's.
void sum_rows(const DTensor& in, int64_t rows, int64_t cols, void* out) {
  const int64_t axis = 0;
  std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> dims(aclCreateIntArray(&axis, 1), aclDestroyIntArray);
  if (!dims) throw std::runtime_error("aclCreateIntArray failed");
  auto a = matrix(in.data, ascend::type(in.dtype), rows, cols);
  auto y = row(out, cols);
  uint64_t size = 0;
  aclOpExecutor* exec = nullptr;
  check(aclnnReduceSumGetWorkspaceSize(a.get(), dims.get(), true, ACL_FLOAT, y.get(), &size, &exec), "aclnnReduceSumGetWorkspaceSize");
  run(exec, size, aclnnReduceSum, "aclnnReduceSum");
}

DeviceBuffer residual(const DTensor& pi, const DTensor& actions, const float* noise, Target target) {
  const int64_t n = pi.numel();
  require(pi, n);
  require(actions, n);
  if (target != Target::kNoiseMinusActions || !noise) throw std::invalid_argument("expected a noise-minus-actions target");
  const Input a(actions), prediction(pi);
  auto velocity = scratch(n), delta = scratch(n);
  sub(row(noise, n), row(a.ptr, n), row(velocity.data(), n));
  sub(row(prediction.ptr, n), row(velocity.data(), n), row(delta.data(), n));
  return delta;
}
}  // namespace

void cast_bf16_to_f32(const uint16_t* in, float* out, int64_t n) { ascend::cast(in, ACL_BF16, out, ACL_FLOAT, n); }
void cast_f32_to_bf16(const float* in, uint16_t* out, int64_t n) { ascend::cast(in, ACL_FLOAT, out, ACL_BF16, n); }

void sum_rows_accumulate(const DTensor& grad, const DTensor& accum, int64_t rows, int64_t cols, bool accumulate) {
  require(grad, ascend::elements(rows, cols));
  require(accum, cols);
  if (grad.dtype != accum.dtype) throw std::invalid_argument("bias gradient dtype mismatch");
  auto sum = scratch(cols);
  sum_rows(grad, rows, cols, sum.data());
  if (accumulate) ascend::add_to_product(sum.data(), accum.data, accum.data, accum.dtype, 1, cols, false);
  else store(sum.data(), accum);
}

void blend_actions_noise(const DTensor& actions, const float* noise, const float* time, float a0, float a1, float n0, float n1,
                         const DTensor& out, int64_t per_sample) {
  const int64_t n = actions.numel();
  require(actions, n);
  require(out, n);
  if (!time || !noise || per_sample <= 0 || n % per_sample || a0 != 1 || a1 != -1 || n0 != 0 || n1 != 1)
    throw std::invalid_argument("expected flow matching coefficients and one time per sample");
  const int64_t batch = n / per_sample;
  const Input a(actions);
  auto ones = scratch(1), complement = scratch(batch), clean = scratch(n), noisy = scratch(n), result = scratch(n);
  const float one = 1;
  copy_host_to_device(ones.data(), &one, sizeof(one));
  auto t = matrix(time, ACL_FLOAT, batch, 1);
  auto s = matrix(complement.data(), ACL_FLOAT, batch, 1);
  sub(row(ones.data(), 1), t, s);
  mul(matrix(a.ptr, ACL_FLOAT, batch, per_sample), s, matrix(clean.data(), ACL_FLOAT, batch, per_sample));
  mul(matrix(noise, ACL_FLOAT, batch, per_sample), t, matrix(noisy.data(), ACL_FLOAT, batch, per_sample));
  ascend::add(row(noisy.data(), n), row(clean.data(), n), row(result.data(), n));
  store(result.data(), out);
}

void squared_error_f32(const DTensor& pi, const DTensor& actions, const float* noise, Target target, bool accumulate, float* out) {
  if (!out || accumulate) throw std::invalid_argument("expected a single loss block with an output buffer");
  const auto delta = residual(pi, actions, noise, target);
  auto d = row(delta.data(), pi.numel());
  mul(d, d, row(out, pi.numel()));
}

void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target, float factor, const DTensor& grad) {
  const int64_t n = pi.numel();
  require(grad, n);
  if (grad.dtype != pi.dtype) throw std::invalid_argument("loss gradient dtype mismatch");
  auto delta = residual(pi, actions, noise, target), result = scratch(n);
  scale(row(delta.data(), n), factor, row(result.data(), n));
  store(result.data(), grad);
}

void loss_mask_count(const DTensor& weights, float* count) {
  require(weights, weights.numel());
  if (!count) throw std::invalid_argument("null mask count");
  auto sum = scratch(1), rounded = scratch(1);
  DeviceBuffer bits(sizeof(uint16_t));
  sum_rows(weights, weights.numel(), 1, sum.data());
  // The reference mask.sum() rounds to BF16 even for a binary FP32 input.
  ascend::cast(sum.data(), ACL_FLOAT, bits.data(), ACL_BF16, 1);
  ascend::cast(bits.data(), ACL_BF16, rounded.data(), ACL_FLOAT, 1);
  auto one = ascend::scalar(1);
  auto value = row(rounded.data(), 1), out = row(count, 1);
  uint64_t size = 0;
  aclOpExecutor* exec = nullptr;
  check(aclnnClampMinGetWorkspaceSize(value.get(), one.get(), out.get(), &size, &exec), "aclnnClampMinGetWorkspaceSize");
  run(exec, size, aclnnClampMin, "aclnnClampMin");
}

void squared_error_backward(const DTensor& pi, const DTensor& actions, const float* noise, Target target,
                            const DTensor& weights, const float* count, const DTensor& grad) {
  const int64_t n = pi.numel();
  require(grad, n);
  require(weights, n);
  if (!count || grad.dtype != pi.dtype) throw std::invalid_argument("invalid weighted loss gradient");
  auto delta = residual(pi, actions, noise, target), ratio = scratch(n), factor = scratch(n), result = scratch(n);
  const Input mask(weights);
  auto w = row(mask.ptr, n), denom = row(count, 1), r = row(ratio.data(), n);
  uint64_t size = 0;
  aclOpExecutor* exec = nullptr;
  check(aclnnDivGetWorkspaceSize(w.get(), denom.get(), r.get(), &size, &exec), "aclnnDivGetWorkspaceSize");
  run(exec, size, aclnnDiv, "aclnnDiv");
  scale(r, 2, row(factor.data(), n));
  mul(row(factor.data(), n), row(delta.data(), n), row(result.data(), n));
  store(result.data(), grad);
}

}  // namespace flashrt_train::kernels
