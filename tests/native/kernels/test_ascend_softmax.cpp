// The same order as test_reduction_order: use device exponentials, but
// evaluate both ordered reductions and all BF16 rounding points on the host.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

template <typename T>
struct Device {
  DeviceBuffer buffer;
  T* ptr;
  explicit Device(const std::vector<T>& host) : buffer(host.size() * sizeof(T)), ptr(static_cast<T*>(buffer.data())) {
    copy_host_to_device(ptr, host.data(), buffer.nbytes());
  }
  std::vector<T> read() const {
    std::vector<T> host(buffer.nbytes() / sizeof(T));
    copy_device_to_host(host.data(), ptr, buffer.nbytes());
    return host;
  }
};

std::vector<float> device_exp(const std::vector<float>& x) {
  Device<float> in(x), out(std::vector<float>(x.size(), -1.f));
  kernels::exp_f32(in.ptr, out.ptr, x.size());
  return out.read();
}

void check_exp() {
  std::vector<float> x(12 * 1024 + 1);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(i) / 1024 - 12.f;
  const auto y = device_exp(x);
  int worst = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    const float ref = float(std::exp(double(x[i])));
    if (!(y[i] > 0) || !std::isfinite(y[i])) throw std::runtime_error("invalid exp_f32 result");
    const int diff = std::abs(std::bit_cast<int32_t>(y[i]) - std::bit_cast<int32_t>(ref));
    if (diff > 1 || (x[i] == 0 && diff != 0)) {
      std::fprintf(stderr, "exp_f32(%a) got %a expected %a (%d ulp)\n", x[i], y[i], ref, diff);
      throw std::runtime_error("exp_f32 accuracy");
    }
    worst = std::max(worst, diff);
  }
  std::printf("[PASS] exp_f32 [-12,0] samples=%zu max_ulp=%d\n", x.size(), worst);
}

// Set c owns 8 consecutive keys starting at 256*j + 8*c for each j.
template <class Op>
float ordered(int keys, Op add) {
  float total = 0.f;
  for (int c = 0; c < 32; ++c) {
    float part = 0.f;
    for (int first = c * 8; first < keys; first += 256)
      for (int k = first; k < std::min(keys, first + 8); ++k) part = add(k, part);
    total += part;
  }
  return total;
}

using Codes = std::vector<uint16_t>;

void check(const char* name, const Codes& got, const Codes& ref, int pitch) {
  for (size_t i = 0; i < ref.size(); ++i) {
    if (got[i] == ref[i]) continue;
    std::fprintf(stderr, "%s[%zu,%zu] got %04x expected %04x\n", name, i / pitch, i % pitch, unsigned(got[i]), unsigned(ref[i]));
    throw std::runtime_error("softmax code or padding mismatch");
  }
}

void run(int batch, int queries, int heads, int keys, bool masked, int k_pitch = 0, float scale = 0.125f) {
  const int rows = batch * queries * heads, pitch = k_pitch ? k_pitch : keys, n = rows * pitch;
  std::printf("softmax B=%d Q=%d H=%d K=%d pitch=%d masked=%d scale=%g\n", batch, queries, heads, keys, pitch, masked, scale);
  std::mt19937 rng(19);
  std::normal_distribution<float> logit(0.f, keys == 1202 ? 40.f : 2.f), grad(0.f, keys == 1202 ? .01f : .1f);
  std::bernoulli_distribution keep(keys == 1202 ? .6 : .7);
  Codes logits(n, f32_to_bf16(256.f)), dp(n, f32_to_bf16(9.f)), initial(n, f32_to_bf16(-3.f));
  std::vector<uint8_t> mask(batch * queries * pitch, 1);
  for (int q = 0; q < batch * queries; ++q)
    for (int k = 0; k < keys; ++k) mask[q * pitch + k] = q == batch * queries - 1 ? 0 : keep(rng);
  auto on = [&](int r, int k) { return !masked || mask[(r / heads) * pitch + k] != 0; };
  std::vector<float> args(n);
  std::vector<int> count(rows);
  for (int r = 0; r < rows; ++r) {
    float mx = std::numeric_limits<float>::lowest();
    for (int k = 0; k < keys; ++k) {
      const int i = r * pitch + k;
      logits[i] = f32_to_bf16(logit(rng));
      dp[i] = f32_to_bf16(grad(rng));
      if (!on(r, k)) continue;
      ++count[r];
      args[i] = bf16_to_f32(f32_to_bf16(bf16_to_f32(logits[i]) * scale));
      mx = std::max(mx, args[i]);
    }
    for (int k = 0; k < keys; ++k)
      if (on(r, k)) args[r * pitch + k] -= mx;
  }
  const auto ex = device_exp(args);
  Codes y = initial, dx = initial, in_place = dp;
  int early_prob = 0, late_grad = 0;
  for (int r = 0; r < rows; ++r) {
    const int base = r * pitch;
    const float sum = ordered(keys, [&](int k, float s) { return on(r, k) ? s + ex[base + k] : s; });
    // A fully masked query attends uniformly in both directions.
    auto active = [&](int k) { return count[r] == 0 || on(r, k); };
    auto prob = [&](int k) { return count[r] == 0 ? 1.f / float(keys) : ex[base + k] / sum; };
    const float dot = ordered(keys, [&](int k, float s) {
      return active(k) ? std::fma(prob(k), bf16_to_f32(dp[base + k]), s) : s;
    });
    for (int k = 0; k < keys; ++k) {
      const int i = base + k;
      if (!active(k)) {
        y[i] = dx[i] = in_place[i] = 0;
        continue;
      }
      const float p = prob(k), delta = bf16_to_f32(dp[i]) - dot;
      y[i] = f32_to_bf16(p);
      auto backward = [&](float v) { return f32_to_bf16(bf16_to_f32(f32_to_bf16(v * delta)) * scale); };
      dx[i] = in_place[i] = backward(p);
      early_prob += dx[i] != backward(bf16_to_f32(y[i]));
      late_grad += dx[i] != f32_to_bf16(p * delta * scale);
    }
  }
  if (!early_prob || (scale == .137f && !late_grad)) throw std::runtime_error("ineffective softmax rounding control");
  Device<uint16_t> x(logits), g(dp), out(initial), gx(initial), alias(dp);
  Device<uint8_t> allowed(mask);
  const uint8_t* a = masked ? allowed.ptr : nullptr;
  kernels::masked_softmax_bf16(x.ptr, a, out.ptr, scale, batch, queries, heads, keys, k_pitch);
  kernels::masked_softmax_backward_bf16(x.ptr, a, g.ptr, gx.ptr, scale, batch, queries, heads, keys, k_pitch);
  kernels::masked_softmax_backward_bf16(x.ptr, a, alias.ptr, alias.ptr, scale, batch, queries, heads, keys, k_pitch);
  check("forward", out.read(), y, pitch);
  check("backward", gx.read(), dx, pitch);
  check("in-place backward", alias.read(), in_place, pitch);
  check("logits", x.read(), logits, pitch);
  check("dp", g.read(), dp, pitch);
  if (allowed.read() != mask) throw std::runtime_error("mask changed");
  std::printf("[PASS] %d keys bitwise per path, %d guards, early/late controls differ at %d/%d\n", rows * keys, n - rows * keys, early_prob, late_grad);
}

void invalid() {
  const Codes initial(64, f32_to_bf16(-1.f));
  Device<uint16_t> x(initial), g(initial), y(initial);
  auto reject = [](auto fn) {
    try {
      fn();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid softmax call accepted");
  };
  auto* mask = reinterpret_cast<uint8_t*>(y.ptr);
  using namespace kernels;
  reject([&] { masked_softmax_bf16(x.ptr, nullptr, y.ptr, 1.f, 1, 2, 2, 8, 7); });
  reject([&] { masked_softmax_bf16(x.ptr, nullptr, y.ptr, 1.f, 1, 2, 2, -1); });
  reject([&] { masked_softmax_bf16(x.ptr, nullptr, x.ptr + 1, 1.f, 1, 2, 2, 8); });
  reject([&] { masked_softmax_bf16(x.ptr, mask, y.ptr, 1.f, 1, 2, 2, 8); });
  reject([&] { masked_softmax_backward_bf16(x.ptr, nullptr, g.ptr, y.ptr, 1.f, 1, 2, 2, 8, 7); });
  reject([&] { masked_softmax_backward_bf16(x.ptr, nullptr, nullptr, y.ptr, 1.f, 1, 2, 2, 8); });
  reject([&] { masked_softmax_backward_bf16(x.ptr, nullptr, g.ptr, g.ptr + 1, 1.f, 1, 2, 2, 8); });
  reject([&] { masked_softmax_backward_bf16(x.ptr, nullptr, g.ptr, x.ptr, 1.f, 1, 2, 2, 8); });
  reject([&] { masked_softmax_backward_bf16(x.ptr, mask, g.ptr, y.ptr, 1.f, 1, 2, 2, 8); });
  if (x.read() != initial || g.read() != initial || y.read() != initial) throw std::runtime_error("invalid call changed data");
  std::puts("[PASS] invalid shapes, null gradient and overlaps rejected");
}

}  // namespace

int main() {
  try {
    check_exp();
    invalid();
    // All softmax cases of test_reduction_order, in both directions.
    run(1, 32, 2, 256, false);
    run(1, 32, 2, 1018, true);
    run(1, 8, 2, 1018, false);
    run(1, 8, 2, 1017, true);
    run(1, 4, 2, 2100, true);
    for (bool mask : {false, true}) run(1, 32, 2, 1018, mask, 1024);
    for (int q : {9, 11}) run(2, q, 8, 1202, true, 0, 1.f / 16);
    run(2, 5, 3, 257, true, 263, .137f);  // odd pitch, both BF16 rounding points observable
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
