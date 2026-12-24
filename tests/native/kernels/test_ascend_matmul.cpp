// Dyadic inputs keep every product and partial sum exact in fp32. The only
// rounding in the reference is the final store, including when beta is one.
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "core/blas.h"
#include "core/cuda_buffer.h"
#include "core/tensor.h"

using namespace flashrt_train;

namespace {

template <class T>
T encode(double x) {
  if constexpr (std::is_same_v<T, uint16_t>) return f64_to_bf16(x);
  else return static_cast<float>(x);
}

template <class T>
double value(T x) {
  if constexpr (std::is_same_v<T, uint16_t>) return bf16_to_f32(x);
  else return x;
}

enum class Form { kInputGrad, kWeightGrad, kPackedBatch, kBroadcastA, kBroadcastB };

template <class T>
void check(Blas& blas, Form form, bool ta, bool tb, int beta) {
  constexpr DType dtype = std::is_same_v<T, uint16_t> ? DType::BF16 : DType::F32;
  constexpr int m = 7, k = 16, n = 8;
  const int ar = ta ? k : m, ac = ta ? m : k, br = tb ? n : k, bc = tb ? k : n;
  const bool pitched = form == Form::kBroadcastA || form == Form::kBroadcastB;
  const int batch = pitched || form == Form::kPackedBatch ? 2 : 1;
  const int ap = ac + (pitched ? 3 : 0), bp = bc + (pitched ? 5 : 0), cp = n + (pitched ? 4 : 0);
  const int as = form == Form::kBroadcastA ? 0 : ar * ap + (pitched ? 8 : 0);
  const int bs = form == Form::kBroadcastB ? 0 : br * bp + (pitched ? 16 : 0);
  const int cs = m * cp + (pitched ? 8 : 0);
  const T guard = encode<T>(-123);
  std::vector<T> a((batch - 1) * as + ar * ap, guard), b((batch - 1) * bs + br * bp, guard), c(batch * cs + 8, guard);
  auto left = [&](int h, int i, int l) -> T& { return a[h * as + (ta ? l * ap + i : i * ap + l)]; };
  auto right = [&](int h, int l, int j) -> T& { return b[h * bs + (tb ? j * bp + l : l * bp + j)]; };
  for (int h = 0; h < batch; ++h) {
    for (int i = 0; i < m; ++i)
      for (int l = 0; l < k; ++l) left(h, i, l) = encode<T>(((i * 5 + l * 3 + h * 7) % 17 - 8) / 8.);
    for (int l = 0; l < k; ++l)
      for (int j = 0; j < n; ++j) right(h, l, j) = encode<T>(((l * 7 + j * 2 + h * 3) % 19 - 9) / 8.);
    // (129/128)^2 - 65/64 = 2^-14. Rounding the product to BF16 before adding C gives zero.
    for (int l = 0; l < k; ++l) left(h, 0, l) = encode<T>(l ? 0. : 129. / 128.);
    right(h, 0, 0) = encode<T>(129. / 128.);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) c[h * cs + i * cp + j] = encode<T>(-65. / 64.);
  }
  auto expected = c;
  for (int h = 0; h < batch; ++h) {
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        const int offset = h * cs + i * cp + j;
        double dot = 0.;
        for (int l = 0; l < k; ++l) dot += value(left(h, i, l)) * value(right(h, l, j));
        expected[offset] = encode<T>(dot + beta * value(c[offset]));
      }
    }
  }
  if (dtype == DType::BF16 && beta) {
    const auto early = encode<T>(value(left(0, 0, 0)) * value(right(0, 0, 0)));
    if (value(expected[0]) != 0x1p-14 || value(early) + value(c[0]) != 0.) throw std::runtime_error("invalid early-rounding control");
  }

  DeviceBuffer da(a.size() * sizeof(T)), db(b.size() * sizeof(T)), dc(c.size() * sizeof(T));
  copy_host_to_device(da.data(), a.data(), da.nbytes());
  copy_host_to_device(db.data(), b.data(), db.nbytes());
  copy_host_to_device(dc.data(), c.data(), dc.nbytes());
  if (form == Form::kInputGrad) {
    blas.linear_input_grad(dtype, da.data(), db.data(), dc.data(), m, n, k, beta);  // dX = dY W
  } else if (pitched) {
    blas.matmul(dtype, ta, da.data(), ar, ac, ap, as, tb, db.data(), br, bc, bp, bs, dc.data(), cp, cs, batch, 1, beta);
  } else {
    // Weight gradient uses the same packed transpose as Step::linear_backward (dW = dY^T X).
    blas.matmul(dtype, ta, da.data(), ar, ac, tb, db.data(), br, bc, dc.data(), batch, 1, beta);
  }
  copy_device_to_host(c.data(), dc.data(), dc.nbytes());
  for (size_t i = 0; i < c.size(); ++i) {
    if (value(c[i]) == value(expected[i])) continue;
    std::fprintf(stderr, "%s form=%d transposes=%d,%d beta=%d offset=%zu got %.9g expected %.9g\n",
                 dtype_name(dtype), int(form), ta, tb, beta, i, value(c[i]), value(expected[i]));
    throw std::runtime_error("matmul result or output padding mismatch");
  }
}

template <class T>
void products(Blas& blas) {
  for (int beta : {0, 1}) {
    check<T>(blas, Form::kInputGrad, false, false, beta);
    check<T>(blas, Form::kWeightGrad, true, false, beta);
    check<T>(blas, Form::kPackedBatch, false, true, beta);
    check<T>(blas, Form::kBroadcastA, true, true, beta);
    check<T>(blas, Form::kBroadcastB, false, true, beta);
  }
}

void wide_output(Blas& blas) {
  // The optional fp32 attention logits use a BF16 product without an output cast.
  const uint16_t x = f32_to_bf16(129.f / 128);
  DeviceBuffer a(sizeof(x)), c(sizeof(float));
  copy_host_to_device(a.data(), &x, sizeof(x));
  for (int beta : {0, 1}) {
    float result = -65.f / 64;
    copy_host_to_device(c.data(), &result, sizeof(result));
    blas.matmul(DType::BF16, DType::F32, false, a.data(), 1, 1, 1, 1, false, a.data(), 1, 1, 1, 1, c.data(), 1, 1, 1, 1, beta);
    copy_device_to_host(&result, c.data(), sizeof(result));
    if (result != (beta ? 0x1p-14f : 16641.f / 16384)) throw std::runtime_error("BF16 product lost fp32 precision");
  }
}

void invalid_products(Blas& blas) {
  DeviceBuffer a(256), b(256), c(256);
  auto reject = [&](const char* what, int inner, int pitch, int stride, void* dst, float alpha, float beta) {
    try {
      blas.matmul(DType::F32, false, a.data(), 3, 4, pitch, 16, false, b.data(), inner, 2, 2, 8, dst, 2, stride, 2, alpha, beta);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error(what);
  };
  reject("accepted unequal inner dimensions", 3, 4, 6, c.data(), 1, 0);
  reject("accepted short row pitch", 4, 3, 6, c.data(), 1, 0);
  reject("accepted overlapping output batches", 4, 4, 5, c.data(), 1, 0);
  reject("accepted broadcast output", 4, 4, 0, c.data(), 1, 0);
  reject("accepted input/output alias", 4, 4, 6, a.data(), 1, 0);
  reject("accepted unsupported alpha", 4, 4, 6, c.data(), 0.5f, 0);
  reject("accepted unsupported beta", 4, 4, 6, c.data(), 1, 0.5f);
}

}  // namespace

int main() {
  try {
    Blas blas;
    products<float>(blas);
    products<uint16_t>(blas);
    wide_output(blas);
    invalid_products(blas);
    std::puts("[PASS] F32/BF16 dX, dW, packed and pitched batches, broadcast, accumulation, padding and invalid inputs");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
