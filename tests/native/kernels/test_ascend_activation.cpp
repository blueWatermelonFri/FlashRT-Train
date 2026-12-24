// Check the device transcendentals separately, then use their values to
// check every operation, BF16 store and permitted alias bit for bit.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/ascend_activation.h"
#include "kernels/kernels.h"

using namespace flashrt_train;
using namespace flashrt_train::kernels;

namespace {

using Codes = std::vector<uint16_t>;
using Values = std::vector<float>;
float bf(float x) { return bf16_to_f32(f32_to_bf16(x)); }

template <typename T>
struct Device {
  DeviceBuffer buffer;
  T* p;
  explicit Device(const std::vector<T>& x) : buffer(x.size() * sizeof(T)), p(static_cast<T*>(buffer.data())) {
    copy_host_to_device(p, x.data(), buffer.nbytes());
  }
  std::vector<T> read() const {
    std::vector<T> host(buffer.nbytes() / sizeof(T));
    copy_device_to_host(host.data(), p, buffer.nbytes());
    return host;
  }
  void check(const char* name, const std::vector<T>& ref) const {
    auto got = read();
    if (got.size() != ref.size()) throw std::runtime_error("wrong result size");
    for (size_t i = 0; i < got.size(); ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(T)) == 0) continue;
      std::fprintf(stderr, "%s[%zu] got %a expected %a\n", name, i, double(got[i]), double(ref[i]));
      throw std::runtime_error("activation mismatch");
    }
  }
};

Codes codes(const Values& x) {
  Codes out(x.size());
  std::transform(x.begin(), x.end(), out.begin(), f32_to_bf16);
  return out;
}

Values sample(int n, float sigma, unsigned seed) {
  Values x(n);
  std::normal_distribution<float> normal(0.f, sigma);
  std::mt19937 rng(seed);
  for (auto& v : x) v = normal(rng);
  return x;
}

Values transcendental(const Values& arg, bool tanh) {
  Device x(arg), out(Values(arg.size(), 0.f));
  if (tanh) ascend::tanh_f32(x.p, out.p, arg.size());
  else exp_f32(x.p, out.p, arg.size());
  const auto y = out.read();
  int worst = 0;
  for (size_t i = 0; i < arg.size(); ++i) {
    const float ref = float(tanh ? std::tanh(double(arg[i])) : std::exp(double(arg[i])));
    const auto ulp = std::abs(int64_t(std::bit_cast<int32_t>(y[i])) - std::bit_cast<int32_t>(ref));
    if (!std::isfinite(y[i]) || ulp > 1 || (arg[i] == 0 && ulp)) {
      std::fprintf(stderr, "%s(%a) got %a expected %a\n", tanh ? "tanh" : "exp", arg[i], y[i], ref);
      throw std::runtime_error("transcendental accuracy");
    }
    worst = std::max(worst, int(ulp));
  }
  std::printf("[PASS] %s samples=%zu max_ulp=%d\n", tanh ? "tanh" : "exp", y.size(), worst);
  return y;
}

void activations() {
  constexpr int n = 65539;
  constexpr float beta = 0.7978845608028654f, k = .044715f;
  const auto x = codes(sample(n, 2.f, 73)), up = codes(sample(n, 1.5f, 4)), grad = codes(sample(n, .1f, 11));
  Values args(2 * n);
  for (int i = 0; i < n; ++i) {
    const float v = bf16_to_f32(x[i]), sq = v * v;
    args[i] = beta * std::fma(sq * v, k, v);
    args[n + i] = beta * std::fma(k * sq, v, v);
  }
  const auto t = transcendental(args, true);
  Codes act(n), dx(n), product(n), du(n), dg(n), scaled(n);
  const float scale = std::sqrt(2048.f);
  int late_act = 0, late_grad = 0, early_scale = 0;
  for (int i = 0; i < n; ++i) {
    const float v = bf16_to_f32(x[i]), u = bf16_to_f32(up[i]), d = bf16_to_f32(grad[i]);
    const float a = .5f * v * (1.f + t[i]), b = t[n + i];
    const float rhs = .5f * v * std::fma(-b, b, 1.f) * beta;
    const float slope = std::fma(rhs, std::fma(3.f * k, v * v, 1.f), .5f * (1.f + b));
    act[i] = f32_to_bf16(a);
    dx[i] = f32_to_bf16(d * slope);
    product[i] = f32_to_bf16(bf(a) * u);
    du[i] = f32_to_bf16(d * bf(a));
    dg[i] = f32_to_bf16(bf(d * u) * slope);
    scaled[i] = f32_to_bf16(v * scale);
    late_act += product[i] != f32_to_bf16(a * u);
    late_grad += dg[i] != f32_to_bf16(d * u * slope);
    early_scale += scaled[i] != f32_to_bf16(v * bf(scale));
  }
  if (!late_act || !late_grad || !early_scale) throw std::runtime_error("ineffective GeGLU or scale rounding control");
  Device gate(x), d(grad), aux(up), inplace(x), other(grad);
  gelu_tanh_bf16(inplace.p, inplace.p, n);
  inplace.check("GELU", act);
  gelu_tanh_backward_bf16(gate.p, d.p, d.p, n);
  d.check("dGELU", dx);
  geglu_bf16(gate.p, aux.p, inplace.p, n);
  inplace.check("GeGLU", product);
  geglu_backward_bf16(gate.p, aux.p, other.p, aux.p, gate.p, n);
  aux.check("dUp", du);
  gate.check("dGate", dg);
  Device gx(x), gu(up), gd(grad);
  geglu_backward_bf16(gx.p, gu.p, gd.p, d.p, gd.p, n);
  gd.check("dGate over dProduct", dg);
  d.check("dUp separate", du);
  geglu_bf16(gx.p, gu.p, gu.p, n);
  gu.check("GeGLU over up", product);
  scale_bf16(gx.p, gx.p, scale, n);
  gx.check("scale", scaled);
  std::printf("[PASS] GELU, GeGLU and scale bitwise, rounding controls=%d/%d/%d\n", late_act, late_grad, early_scale);
}

void silu(bool bf16) {
  constexpr int n = 8193;
  auto x = sample(n, 2.f, 3), grad = sample(n, .3f, 103);
  x[0] = 0.f;
  x[1] = -0.f;
  Values arg(n), output(n), dx(n);
  for (int i = 0; i < n; ++i) {
    if (bf16) {
      x[i] = bf(x[i]);
      grad[i] = bf(grad[i]);
    }
    arg[i] = -x[i];
  }
  const auto ex = transcendental(arg, false);
  int changes = 0;
  for (int i = 0; i < n; ++i) {
    const float denom = 1.f + ex[i], s = 1.f / denom;
    output[i] = x[i] / denom;
    dx[i] = (grad[i] * s) * std::fma(x[i], 1.f - s, 1.f);
    changes += bf(dx[i]) != bf(grad[i] * s);
  }
  if (!changes) throw std::runtime_error("ineffective SiLU derivative control");
  if (bf16) {
    Device v(codes(x)), g(codes(grad));
    silu_backward_bf16(v.p, g.p, g.p, n);
    g.check("dSiLU BF16", codes(dx));
    silu_bf16(v.p, v.p, n);
    v.check("SiLU BF16", codes(output));
  } else {
    Device v(x), g(grad);
    silu_backward_f32(v.p, g.p, g.p, n);
    g.check("dSiLU F32", dx);
    silu_f32(v.p, v.p, n);
    v.check("SiLU F32", output);
  }
  std::printf("[PASS] %s SiLU forward/backward bitwise\n", bf16 ? "BF16" : "FP32");
}

void residual() {
  constexpr int batch = 2, len = 50, dim = 1024, cols = batch * dim, n = len * cols;
  auto x = codes(sample(n, 2.f, 17)), y = codes(sample(n, 1.f, 21));
  auto gate = codes(sample(cols, .5f, 177)), grad = codes(sample(n, .2f, 19));
  // A float-only accumulator would lose the unit in column zero.
  for (int t = 0; t < len; ++t) {
    grad[t * dim] = f32_to_bf16(1.f);
    y[t * dim] = f32_to_bf16(t == 0 ? 0x1p25f : t == 1 ? 1.f : t == 2 ? -0x1p25f : 0.f);
  }
  Codes out(n), dy(n), dg(cols);
  int late_product = 0, late_sum = 0;
  for (int col = 0; col < cols; ++col) {
    const float g = bf16_to_f32(gate[col]);
    double sum = 0, raw = 0;
    for (int t = 0; t < len; ++t) {
      const int i = (col / dim * len + t) * dim + col % dim;
      const float v = bf16_to_f32(y[i]), d = bf16_to_f32(grad[i]), skip = bf16_to_f32(x[i]);
      out[i] = f32_to_bf16(skip + bf(v * g));
      dy[i] = f32_to_bf16(d * g);
      sum += bf(d * v);
      raw += double(d * v);
      late_product += out[i] != f32_to_bf16(std::fma(v, g, skip));
    }
    dg[col] = f32_to_bf16(float(sum));
    late_sum += dg[col] != f32_to_bf16(float(raw));
  }
  if (!late_product || !late_sum || dg[0] != f32_to_bf16(1.f)) throw std::runtime_error("ineffective gated residual controls");
  Device a(x), b(y), c(gate), d(grad), e(gate);
  gated_residual_bf16(a.p, b.p, c.p, a.p, batch, len, dim);
  a.check("gated residual", out);
  gated_residual_backward_bf16(d.p, b.p, c.p, d.p, e.p, batch, len, dim);
  d.check("dY", dy);
  e.check("dGate", dg);
  std::printf("[PASS] gated residual forward/backward bitwise, rounding controls=%d/%d\n", late_product, late_sum);
}

void copies() {
  std::vector<uint8_t> src(257), ref(257, 77);
  for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i);
  Device in(src), out(ref);
  copy_rows(out.p + 3, 29, in.p + 1, 27, 23, 7);
  for (int i = 0; i < 7; ++i) std::copy_n(src.data() + 1 + i * 27, 23, ref.data() + 3 + i * 29);
  out.check("pitched copy", ref);
  copy_rows(out.p, 0, in.p, 0, src.size(), 1);
  out.check("contiguous copy", src);
  zero_bytes(out.p + 5, 241);
  std::fill_n(src.data() + 5, 241, 0);
  out.check("partial zero", src);
  std::puts("[PASS] zero, contiguous and pitched copies with guards");
}

void invalid() {
  auto reject = [](auto fn) {
    try {
      fn();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid activation call accepted");
  };
  const Codes initial(128, 0x3f80);
  Device a(initial), b(initial), c(initial), d(initial);
  reject([&] { gelu_tanh_bf16(a.p, b.p, -1); });
  reject([&] { gelu_tanh_backward_bf16(a.p, b.p, b.p + 1, 32); });
  reject([&] { silu_f32(nullptr, nullptr, 12); });
  reject([&] { geglu_bf16(a.p, b.p, b.p + 1, 32); });
  reject([&] { geglu_backward_bf16(a.p, b.p, c.p, d.p, d.p, 32); });
  reject([&] { gated_residual_bf16(a.p, b.p, c.p, c.p, 1, 4, 16); });
  reject([&] { gated_residual_backward_bf16(a.p, b.p, c.p, d.p, d.p, 1, 4, 16); });
  reject([&] { scale_bf16(a.p, b.p, std::numeric_limits<float>::infinity(), 4); });
  reject([&] { copy_rows(a.p, 7, b.p, 8, 8, 2); });
  reject([&] { copy_rows(a.p, 8, a.p + 1, 8, 8, 2); });
  reject([&] { zero_bytes(nullptr, 1); });
  a.check("bad call a", initial);
  b.check("bad call b", initial);
  c.check("bad call c", initial);
  d.check("bad call d", initial);
  std::puts("[PASS] rejected invalid shapes, operands and aliases");
}

}  // namespace

int main() {
  try {
    invalid();
    copies();
    activations();
    silu(false);
    silu(true);
    residual();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
