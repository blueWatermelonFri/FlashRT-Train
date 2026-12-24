#include "core/blas.h"
#include "core/ascend_ops.h"

#include <aclnnop/aclnn_addmm.h>
#include <aclnnop/aclnn_matmul.h>
#include <aclnnop/aclnn_mm.h>

#include <limits>
#include <stdexcept>
#include <string>

namespace flashrt_train {
namespace {

using ascend::bytes;
using ascend::elements;
using ascend::matrix;

// Pitches and strides count stored elements before applying either transpose.
// An input slice can start inside a row, so the last row ends at cols, not pitch.
struct Layout {
  int64_t rows, cols, pitch, stride;

  int64_t span(int64_t batch, bool writing) const {
    const auto limit = std::numeric_limits<int64_t>::max();
    if (rows < 1 || cols < 1 || pitch < cols || stride < 0 || batch < 1 || rows - 1 > (limit - cols) / pitch)
      throw std::invalid_argument("invalid matrix shape, pitch or stride");
    const int64_t one = (rows - 1) * pitch + cols;
    if (batch > 1 && writing && stride < one) throw std::invalid_argument("overlapping output batches");
    if (stride && batch - 1 > (limit - one) / stride) throw std::invalid_argument("batch size overflow");
    return (batch - 1) * stride + one;
  }

  size_t scratch(size_t item) const { return pitch == cols ? 0 : bytes(elements(rows, cols), item); }

  const void* read(const void* base, DeviceBuffer& packed, size_t item) const {
    if (pitch == cols) return base;
    copy_device_to_device_2d(packed.data(), cols * item, base, pitch * item, cols * item, rows);
    return packed.data();
  }
};

bool overlaps(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  const auto left = reinterpret_cast<uintptr_t>(a), right = reinterpret_cast<uintptr_t>(b);
  return left <= right ? right - left < a_bytes : left - right < b_bytes;
}

// A BF16 projection with bias or a nonzero beta needs the unrounded product.
// aclnnMm on 950PR supports an FP32 destination for BF16 inputs.
void multiply(const ascend::Tensor& a, const ascend::Tensor& b, const ascend::Tensor& out, DType dtype, bool wide) {
  const int8_t mode = dtype == DType::F32 ? ascend::fp32_mode() : target::kBf16Mode;
  uint64_t size = 0;
  aclOpExecutor* executor = nullptr;
  if (wide) {
    ascend::check(aclnnMmGetWorkspaceSize(a.get(), b.get(), out.get(), mode, &size, &executor), "aclnnMmGetWorkspaceSize");
    ascend::run(executor, size, aclnnMm, "aclnnMm");
  } else {
    ascend::check(aclnnMatmulGetWorkspaceSize(a.get(), b.get(), out.get(), mode, &size, &executor), "aclnnMatmulGetWorkspaceSize");
    ascend::run(executor, size, aclnnMatmul, "aclnnMatmul");
  }
}

void product(DType dtype, DType out_dtype, bool ta, const void* a, Layout x, bool tb, const void* b, Layout w,
             void* c, Layout y, int64_t batch, float alpha, float beta, const void* bias = nullptr) {
  const auto m = y.rows, n = y.cols, k = ta ? x.rows : x.cols;
  const std::string shape = std::string("Ascend product ") + dtype_name(dtype) + " m=" + std::to_string(m) + " k=" +
                            std::to_string(k) + " n=" + std::to_string(n) + " batch=" + std::to_string(batch) + ": ";
  try {
    const auto type = ascend::type(dtype), output = ascend::type(out_dtype);
    if (dtype == DType::F32 && out_dtype != dtype) throw std::invalid_argument("unsupported output dtype");
    if (alpha != 1 || (beta != 0 && beta != 1)) throw std::invalid_argument("expected alpha=1 and beta=0 or 1");
    if (!a || !b || !c) throw std::invalid_argument("null operand");
    if (k != (tb ? w.cols : w.rows)) throw std::invalid_argument("inner dimensions differ");
    const size_t item = dtype_size(dtype), dest = dtype_size(out_dtype);
    const size_t a_size = bytes(x.span(batch, false), item), b_size = bytes(w.span(batch, false), item);
    bytes(x.pitch, item);
    bytes(w.pitch, item);
    bytes(y.pitch, dest);
    const size_t c_size = bytes(y.span(batch, true), dest);
    if (overlaps(c, c_size, a, a_size) || overlaps(c, c_size, b, b_size) || (bias && overlaps(c, c_size, bias, n * dest)))
      throw std::invalid_argument("output overlaps an input");

    // A biased FP32 linear follows the host's addmm accumulation. Adding
    // the bias to a finished matrix product can move a near-zero result
    // by several BF16 codes when the expert consumes the projection.
    if (bias && dtype == DType::F32) {
      auto input = matrix(a, type, m, k), weight = matrix(b, type, n, k, true);
      auto offset = matrix(bias, type, 1, n), result = matrix(c, output, m, n);
      auto one = ascend::scalar(1);
      uint64_t size = 0;
      aclOpExecutor* executor = nullptr;
      ascend::check(aclnnAddmmGetWorkspaceSize(offset.get(), input.get(), weight.get(), one.get(), one.get(), result.get(),
                                               ascend::fp32_mode(), &size, &executor),
                    "aclnnAddmmGetWorkspaceSize");
      ascend::run(executor, size, aclnnAddmm, "aclnnAddmm");
      return;
    }
    const bool combine = bias || beta != 0;
    const bool wide = dtype == DType::BF16 && (combine || out_dtype == DType::F32);
    DeviceBuffer packed_a(x.scratch(item)), packed_b(w.scratch(item)), packed_c(y.scratch(dest));
    DeviceBuffer raw(combine ? bytes(elements(m, n), sizeof(float)) : 0);
    for (int64_t i = 0; i < batch; ++i) {
      const auto* left = x.read(static_cast<const uint8_t*>(a) + i * x.stride * item, packed_a, item);
      const auto* right = w.read(static_cast<const uint8_t*>(b) + i * w.stride * item, packed_b, item);
      auto* dst = static_cast<uint8_t*>(c) + i * y.stride * dest;
      void* result = y.pitch == n ? dst : packed_c.data();
      multiply(matrix(left, type, x.rows, x.cols, ta), matrix(right, type, w.rows, w.cols, tb),
               matrix(combine ? raw.data() : result, wide ? ACL_FLOAT : output, m, n), dtype, wide);
      if (combine) {
        const void* extra = bias ? bias : y.read(dst, packed_c, dest);
        ascend::add_to_product(raw.data(), extra, result, out_dtype, m, n, bias != nullptr);
      }
      if (y.pitch != n) copy_device_to_device_2d(dst, y.pitch * dest, result, n * dest, n * dest, m);
    }
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(shape + e.what());
  } catch (const std::exception& e) {
    throw std::runtime_error(shape + e.what());
  }
}

}  // namespace

Blas::Blas() { ascend::stream(); }
Blas::~Blas() = default;

void Blas::linear(DType dtype, const void* x, const void* w, const void* bias, void* y, int64_t m, int64_t k, int64_t n) {
  product(dtype, dtype, false, x, {m, k, k, 0}, true, w, {n, k, k, 0}, y, {m, n, n, 0}, 1, 1, 0, bias);
}

void Blas::matmul(DType dtype, bool ta, const void* a, int64_t ar, int64_t ac, bool tb, const void* b,
                  int64_t br, int64_t bc, void* c, int64_t batch, float alpha, float beta) {
  const int64_t m = ta ? ac : ar, n = tb ? br : bc;
  product(dtype, dtype, ta, a, {ar, ac, ac, elements(ar, ac)}, tb, b, {br, bc, bc, elements(br, bc)},
          c, {m, n, n, elements(m, n)}, batch, alpha, beta);
}

void Blas::matmul(DType dtype, DType out_dtype, bool ta, const void* a, int64_t ar, int64_t ac, int64_t ap, int64_t as,
                  bool tb, const void* b, int64_t br, int64_t bc, int64_t bp, int64_t bs, void* c, int64_t cp, int64_t cs,
                  int64_t batch, float alpha, float beta) {
  product(dtype, out_dtype, ta, a, {ar, ac, ap, as}, tb, b, {br, bc, bp, bs}, c, {ta ? ac : ar, tb ? br : bc, cp, cs}, batch, alpha, beta);
}

void Blas::linear_input_grad(DType dtype, const void* dy, const void* weight, void* dx, int64_t rows, int64_t in_features,
                             int64_t out_features, float beta) {
  matmul(dtype, false, dy, rows, out_features, false, weight, out_features, in_features, dx, 1, 1, beta);
}

}  // namespace flashrt_train
