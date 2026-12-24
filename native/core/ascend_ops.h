// ACLNN helpers for the single-stream backend. All shapes are
// views of packed row-major storage, including transposed inputs.
#pragma once

#include "core/ascend.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"

#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_cast.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>

namespace flashrt_train::ascend {

using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using Scalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

inline aclDataType type(DType dtype) {
  if (dtype == DType::F32) return ACL_FLOAT;
  if (dtype == DType::BF16) return ACL_BF16;
  throw std::invalid_argument("expected F32 or BF16");
}

inline int64_t elements(int64_t rows, int64_t cols) {
  if (rows <= 0 || cols <= 0 || rows > std::numeric_limits<int64_t>::max() / cols) throw std::invalid_argument("invalid matrix shape");
  return rows * cols;
}

inline size_t bytes(int64_t count, size_t element) {
  if (count <= 0 || uint64_t(count) > std::numeric_limits<size_t>::max() / element) throw std::invalid_argument("matrix size overflow");
  return size_t(count) * element;
}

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

inline Tensor matrix(const void* data, aclDataType dtype, int64_t rows, int64_t cols, bool transpose = false) {
  if (!data) throw std::invalid_argument("null tensor");
  elements(rows, cols);
  const int64_t storage[] = {rows, cols};
  const int64_t view[] = {transpose ? cols : rows, transpose ? rows : cols};
  const int64_t stride[] = {transpose ? 1 : cols, transpose ? cols : 1};
  Tensor tensor(aclCreateTensor(view, 2, dtype, stride, 0, ACL_FORMAT_ND, storage, 2, const_cast<void*>(data)), aclDestroyTensor);
  if (!tensor) throw std::runtime_error("aclCreateTensor failed");
  return tensor;
}

inline Scalar scalar(float x) {
  Scalar s(aclCreateScalar(&x, ACL_FLOAT), aclDestroyScalar);
  if (!s) throw std::runtime_error("aclCreateScalar failed");
  return s;
}

// The caller retains operands until completion. Each workspace stays alive
// until the operation finishes, even when the next call requires a larger one.
template <typename Operation>
void run(aclOpExecutor* executor, uint64_t size, Operation op, const char* name) {
  DeviceBuffer workspace(size);
  check(op(workspace.data(), size, executor, stream()), name);
  cuda_synchronize();
}

inline void cast(const void* src, aclDataType from, void* dst, aclDataType to, int64_t count) {
  auto a = matrix(src, from, 1, count);
  auto out = matrix(dst, to, 1, count);
  uint64_t size = 0;
  aclOpExecutor* executor = nullptr;
  check(aclnnCastGetWorkspaceSize(a.get(), to, out.get(), &size, &executor), "aclnnCastGetWorkspaceSize");
  run(executor, size, aclnnCast, "aclnnCast");
}

inline void add(const Tensor& a, const Tensor& b, const Tensor& out) {
  auto one = scalar(1);
  uint64_t size = 0;
  aclOpExecutor* executor = nullptr;
  check(aclnnAddGetWorkspaceSize(a.get(), b.get(), one.get(), out.get(), &size, &executor), "aclnnAddGetWorkspaceSize");
  run(executor, size, aclnnAdd, "aclnnAdd");
}

// Accumulate a float product or reduction and the old output (or a bias)
// before the single rounding at the store. Reading and writing the same
// allocation is safe because the add always writes to separate storage.
inline void add_to_product(const void* product, const void* other, void* out, DType dtype, int64_t rows, int64_t cols, bool bias) {
  const int64_t count = elements(rows, cols), extra = bias ? cols : count;
  const bool bf16 = dtype == DType::BF16;
  DeviceBuffer other_f32(bf16 ? bytes(extra, sizeof(float)) : 0);
  if (bf16) cast(other, ACL_BF16, other_f32.data(), ACL_FLOAT, extra);
  DeviceBuffer sum(bytes(count, sizeof(float)));
  add(matrix(product, ACL_FLOAT, rows, cols), matrix(bf16 ? other_f32.data() : other, ACL_FLOAT, bias ? 1 : rows, cols),
      matrix(sum.data(), ACL_FLOAT, rows, cols));
  if (bf16) cast(sum.data(), ACL_FLOAT, out, ACL_BF16, count);
  else copy_device_to_device(out, sum.data(), sum.nbytes());
}

}  // namespace flashrt_train::ascend
