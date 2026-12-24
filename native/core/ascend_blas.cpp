#include "core/blas.h"
#include "core/ascend.h"

#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_matmul.h>

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace flashrt_train {
namespace {

using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using Scalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

// Describe the transposed weight with strides. Storage remains [out, in].
Tensor matrix(const void* data, aclDataType type, int64_t rows, int64_t cols, bool transpose = false) {
  const int64_t storage[] = {rows, cols};
  const int64_t view[] = {transpose ? cols : rows, transpose ? rows : cols};
  const int64_t stride[] = {transpose ? 1 : cols, transpose ? cols : 1};
  Tensor tensor(aclCreateTensor(view, 2, type, stride, 0, ACL_FORMAT_ND, storage, 2, const_cast<void*>(data)), aclDestroyTensor);
  if (!tensor) throw std::runtime_error("aclCreateTensor failed");
  return tensor;
}

size_t matrix_bytes(int64_t rows, int64_t cols, size_t element) {
  if (rows <= 0 || cols <= 0 || rows > std::numeric_limits<int64_t>::max() / cols ||
      size_t(rows) > std::numeric_limits<size_t>::max() / size_t(cols) / element) {
    throw std::invalid_argument("invalid matrix shape");
  }
  return size_t(rows) * size_t(cols) * element;
}

bool overlaps(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  const auto left = reinterpret_cast<uintptr_t>(a), right = reinterpret_cast<uintptr_t>(b);
  return left <= right ? right - left < a_bytes : left - right < b_bytes;
}

// ACLNN enqueues work. A call's temporary buffers and descriptors live through
// completion on the one stream owned by the standalone checks.
template <typename Operation>
void run(aclOpExecutor* executor, uint64_t bytes, Operation op, const char* name) {
  DeviceBuffer workspace(bytes);
  ascend::check(op(workspace.data(), bytes, executor, ascend::stream()), name);
  cuda_synchronize();
}

}  // namespace

Blas::Blas() { ascend::stream(); }
Blas::~Blas() = default;

void Blas::linear(DType dtype, const void* x, const void* w, const void* bias, void* y, int64_t m, int64_t k, int64_t n) {
  const std::string shape = std::string("Ascend linear ") + dtype_name(dtype) + " m=" + std::to_string(m) + " k=" +
                            std::to_string(k) + " n=" + std::to_string(n) + ": ";
  try {
    if (dtype != DType::F32 && dtype != DType::BF16) throw std::invalid_argument("expected F32 or BF16");
    if (bias && dtype != DType::F32) throw std::invalid_argument("only F32 supports bias");
    const size_t element = dtype_size(dtype);
    const size_t x_bytes = matrix_bytes(m, k, element), w_bytes = matrix_bytes(n, k, element), out_bytes = matrix_bytes(m, n, element);
    if (!x || !w || !y) throw std::invalid_argument("null operand");
    if (overlaps(y, out_bytes, x, x_bytes) || overlaps(y, out_bytes, w, w_bytes) || (bias && overlaps(y, out_bytes, bias, n * element))) {
      throw std::invalid_argument("output overlaps an input");
    }

    const auto type = dtype == DType::F32 ? ACL_FLOAT : ACL_BF16;
    const int8_t mode = dtype == DType::F32 ? ascend::fp32_mode() : target::kBf16Mode;
    auto a = matrix(x, type, m, k);
    auto b = matrix(w, type, n, k, true);
    DeviceBuffer product(bias ? out_bytes : 0);
    auto out = matrix(bias ? product.data() : y, type, m, n);
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    ascend::check(aclnnMatmulGetWorkspaceSize(a.get(), b.get(), out.get(), mode, &bytes, &executor), "aclnnMatmulGetWorkspaceSize");
    run(executor, bytes, aclnnMatmul, "aclnnMatmul");
    if (!bias) return;

    // Add the [1, n] bias after the fp32 product. No intermediate BF16 cast.
    auto c = matrix(bias, type, 1, n);
    auto sum = matrix(y, type, m, n);
    float one = 1.0f;
    Scalar alpha(aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
    if (!alpha) throw std::runtime_error("aclCreateScalar failed");
    executor = nullptr;
    bytes = 0;
    ascend::check(aclnnAddGetWorkspaceSize(out.get(), c.get(), alpha.get(), sum.get(), &bytes, &executor), "aclnnAddGetWorkspaceSize");
    run(executor, bytes, aclnnAdd, "aclnnAdd");
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(shape + e.what());
  } catch (const std::exception& e) {
    throw std::runtime_error(shape + e.what());
  }
}

}  // namespace flashrt_train
