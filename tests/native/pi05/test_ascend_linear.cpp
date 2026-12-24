// Check the two M0 linear forms without a checkpoint. Compare every element
// against the same fp64 reference and rounding bounds as test_weights_load.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"
#include "models/pi05/bundle.h"
#include "models/pi05/config.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

static_assert(Config{}.profile == bundle::kCheckpointProfile);

namespace {

template <class F>
void expect_rejected(const char* what, F call) {
  try {
    call();
  } catch (const std::invalid_argument& e) {
    std::printf("[PASS] rejected %s: %s\n", what, e.what());
    return;
  }
  throw std::runtime_error(what);
}

template <class T>
void check_linear(Blas& blas) {
  constexpr bool bf16 = std::is_same_v<T, uint16_t>;
  constexpr DType dtype = bf16 ? DType::BF16 : DType::F32;
  // action_in_proj and expert q_proj, with the same row count as test_weights_load.
  constexpr int m = 37, k = bf16 ? arch::kExpertDim : 32, n = bf16 ? arch::kHeads * arch::kHeadDim : arch::kExpertDim;
  std::mt19937 rng(17);
  std::normal_distribution<float> normal;
  auto sample = [&]() -> T {
    if constexpr (bf16) return f32_to_bf16(normal(rng));
    else return normal(rng);
  };
  auto value = [](T v) -> double {
    if constexpr (bf16) return bf16_to_f32(v);
    else return v;
  };
  std::vector<T> x(m * k), w(n * k), b(n), y(m * n);
  for (auto& v : x) v = sample();
  for (auto& v : w) v = sample();
  for (auto& v : b) v = sample();

  DeviceBuffer dx(x.size() * sizeof(T)), dw(w.size() * sizeof(T)), db(b.size() * sizeof(T)), dy(y.size() * sizeof(T));
  copy_host_to_device(dx.data(), x.data(), dx.nbytes());
  copy_host_to_device(dw.data(), w.data(), dw.nbytes());
  copy_host_to_device(db.data(), b.data(), db.nbytes());
  const auto bias = bf16 ? nullptr : db.data();
  blas.linear(dtype, dx.data(), dw.data(), bias, dy.data(), m, k, n);
  copy_device_to_host(y.data(), dy.data(), dy.nbytes());

  bool control_rejected = false;
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double ref = bf16 ? 0.0 : value(b[c]), terms = std::fabs(ref);
      for (int i = 0; i < k; ++i) {
        const double product = value(x[r * k + i]) * value(w[c * k + i]);
        ref += product;
        terms += std::fabs(product);
      }
      const double bound = (k + int(!bf16)) * 0x1p-24 * terms + (bf16 ? std::fabs(ref) * 0x1p-8 : 0.0);
      const auto matches = [&](int col) { return std::fabs(value(y[r * n + col]) - ref) <= bound; };
      if (!std::isfinite(ref) || !std::isfinite(bound) || !matches(c)) {
        std::fprintf(stderr, "%s [%d,%d] got %.9g ref %.9g bound %.9g\n", dtype_name(dtype), r, c, value(y[r * n + c]), ref, bound);
        throw std::runtime_error("linear exceeded the M0 bound");
      }
      if (!matches((c + 1) % n)) control_rejected = true;
    }
  }
  if (!control_rejected) throw std::runtime_error("linear accepted the shifted-column control");
  std::printf("[PASS] %s linear: %zu elements, shifted-column control rejected\n", dtype_name(dtype), y.size());

  if constexpr (bf16) {
    // A product rounded to BF16 before adding the bias loses this residual.
    std::fill(x.begin(), x.end(), T{});
    std::fill(w.begin(), w.end(), T{});
    std::fill(b.begin(), b.end(), T{});
    x[0] = w[0] = f32_to_bf16(129.f / 128);
    b[0] = f32_to_bf16(-65.f / 64);
    copy_host_to_device(dx.data(), x.data(), dx.nbytes());
    copy_host_to_device(dw.data(), w.data(), dw.nbytes());
    copy_host_to_device(db.data(), b.data(), db.nbytes());
    blas.linear(dtype, dx.data(), dw.data(), db.data(), dy.data(), m, k, n);
    copy_device_to_host(y.data(), dy.data(), dy.nbytes());
    if (value(y[0]) != 0x1p-14 || value(y[n]) != -65. / 64 || value(y[1]) != 0)
      throw std::runtime_error("BF16 bias broadcast or rounding mismatch");
    std::puts("[PASS] BF16 bias added before rounding");
  } else {
    // Even if the check regresses, keep the aliased output inside its allocation.
    DeviceBuffer shared((y.size() + 1) * sizeof(T));
    zero_device(shared.data(), shared.nbytes());
    expect_rejected("zero rows", [&] { blas.linear(dtype, dx.data(), dw.data(), bias, dy.data(), 0, k, n); });
    expect_rejected("shape overflow", [&] { blas.linear(dtype, dx.data(), dw.data(), bias, dy.data(), std::numeric_limits<int64_t>::max(), k, n); });
    expect_rejected("null weight", [&] { blas.linear(dtype, dx.data(), nullptr, bias, dy.data(), m, k, n); });
    expect_rejected("partial overlap", [&] { blas.linear(dtype, shared.data(), dw.data(), bias, static_cast<T*>(shared.data()) + 1, m, k, n); });
    expect_rejected("fp16 operands", [&] { blas.linear(DType::F16, dx.data(), dw.data(), nullptr, dy.data(), m, k, n); });
    expect_rejected("output aliasing input", [&] { blas.linear(dtype, shared.data(), dw.data(), bias, shared.data(), m, k, n); });
  }
}

}  // namespace

int main() {
  try {
    Blas blas;
    check_linear<float>(blas);
    check_linear<uint16_t>(blas);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
