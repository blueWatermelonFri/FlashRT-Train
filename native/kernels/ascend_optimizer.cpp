// FlatAdamW owns the plan, the final per-parameter clip and the step counter.
// Both reduction stages and every element of the update run on the device.
#include "kernels/kernels.h"

#include "core/ascend.h"
#include "kernels/ascend_optimizer.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace flashrt_train::kernels {
namespace {

void validate(const char* op, int64_t n, const void* a, const void* b, const void* c, const void* d) {
  if (n < 0 || uint64_t(n) > std::numeric_limits<size_t>::max() / sizeof(double) || (n && (!a || !b || !c || !d))) {
    throw std::invalid_argument(std::string(op) + ": invalid buffer or count " + std::to_string(n));
  }
}

void finish(const char* op, int64_t n) {
  const auto name = std::string(op) + " count=" + std::to_string(n);
  ascend::check(aclrtGetLastError(ACL_RT_THREAD_LEVEL), name.c_str());
  ascend::check(aclrtSynchronizeStream(ascend::stream()), name.c_str());
}

}  // namespace

void range_sum_squares_bf16(const uint16_t* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks) {
  validate(__func__, tasks, x, begin, end, out);
  if (!tasks) return;
  ascend::launch_squares(ascend::stream(), true, x, begin, end, out, tasks);
  finish(__func__, tasks);
}

void range_sum_squares_f32(const float* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks) {
  validate(__func__, tasks, x, begin, end, out);
  if (!tasks) return;
  ascend::launch_squares(ascend::stream(), false, x, begin, end, out, tasks);
  finish(__func__, tasks);
}

void range_sum_f64(const double* values, const int64_t* first, const int64_t* last, double* out, int64_t ranges) {
  validate(__func__, ranges, values, first, last, out);
  if (!ranges) return;
  ascend::launch_sum(ascend::stream(), values, first, last, out, ranges);
  finish(__func__, ranges);
}

void adamw_step_foreach(DType dtype, void* param, const void* grad, void* exp_avg, void* exp_avg_sq, int64_t n, float grad_scale, double lr,
                        double beta1, double beta2, double eps, double weight_decay, int64_t step) {
  if (dtype != DType::BF16 && dtype != DType::F32) throw std::invalid_argument("adamw_step_foreach: expected bf16 or f32");
  if (step <= 0) throw std::invalid_argument("adamw_step_foreach: expected a positive step");
  validate(__func__, n, param, grad, exp_avg, exp_avg_sq);
  if (!n) return;
  // As in optimizer.cu, list scalars enter as fp32. An in-place multiply of
  // bf16 gradients first rounds even a mixed stack's clip coefficient to bf16.
  const bool bf16 = dtype == DType::BF16;
  const float scale = bf16 ? bf16_to_f32(f32_to_bf16(grad_scale)) : grad_scale;
  const double bc1 = 1.0 - std::pow(beta1, double(step)), bc2 = 1.0 - std::pow(beta2, double(step));
  const float decay = float(1.0 - lr * weight_decay);
  ascend::launch_foreach(ascend::stream(), bf16, param, grad, exp_avg, exp_avg_sq, n, scale, decay, float(1.0 - beta1), float(beta2),
                         float(1.0 - beta2), float(std::pow(bc2, 0.5)), float(eps), float(-lr / bc1));
  finish(__func__, n);
}

}  // namespace flashrt_train::kernels
