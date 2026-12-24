// SigLIP LayerNorm against the chunk and rounding order in test_reduction_order.
// The forward and backward references both use host statistics.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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
  T* data;
  explicit Device(size_t n) : buffer(n * sizeof(T)), data(static_cast<T*>(buffer.data())) { zero_device(data, buffer.nbytes()); }
  explicit Device(const std::vector<T>& src) : buffer(src.size() * sizeof(T)), data(static_cast<T*>(buffer.data())) {
    copy_host_to_device(data, src.data(), buffer.nbytes());
  }
  void check(const char* name, const std::vector<T>& ref) const {
    if (ref.size() * sizeof(T) != buffer.nbytes()) throw std::runtime_error("reference length mismatch");
    std::vector<T> got(ref.size());
    copy_device_to_host(got.data(), data, buffer.nbytes());
    for (size_t i = 0; i < ref.size(); ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(T)) == 0) continue;
      if constexpr (sizeof(T) == 2)
        std::fprintf(stderr, "%s[%zu] got BF16 %04x expected %04x\n", name, i, unsigned(got[i]), unsigned(ref[i]));
      else
        std::fprintf(stderr, "%s[%zu] got %a expected %a\n", name, i, got[i], ref[i]);
      throw std::runtime_error("LayerNorm bit mismatch");
    }
  }
};

template <typename Op>
float chunked(int64_t n, Op add) {
  float total = 0.f;
  for (int64_t start = 0; start < n; start += kernels::kReduceChunk) {
    float partial = 0.f;
    for (int64_t i = start; i < std::min(n, start + kernels::kReduceChunk); ++i) partial = add(i, partial);
    total += partial;
  }
  return total;
}

void run(int64_t rows, int64_t dim) {
  std::printf("LayerNorm %lldx%lld\n", (long long)rows, (long long)dim);
  const int64_t n = rows * dim;
  constexpr float eps = 1.e-6f;
  std::mt19937 rng(11);
  auto random = [&](int64_t count, float scale) {
    std::normal_distribution<float> normal(0.f, scale);
    std::vector<uint16_t> codes(count);
    for (auto& x : codes) x = f32_to_bf16(normal(rng));
    return codes;
  };
  auto x = random(n, 3.f);
  std::fill_n(x.begin(), dim, f32_to_bf16(1.f));  // zero variance exercises epsilon
  const auto w = random(dim, .5f), b = random(dim, .5f), dy = random(n, .3f), residual = random(n, .1f);
  const auto dw0 = random(dim, .05f), db0 = random(dim, .05f);
  std::vector<float> mean(rows), inv(rows), xhat(n);
  std::vector<uint16_t> y(n), dx(n), dx_res(n), dw(dim), db(dim), dw_acc(dim), db_acc(dim);
  size_t early_cast = 0, late_cast = 0;
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t start = r * dim;
    auto input = [&](int64_t d) { return bf16_to_f32(x[start + d]); };
    mean[r] = chunked(dim, [&](int64_t d, float s) { return s + input(d); }) / float(dim);
    const float squares = chunked(dim, [&](int64_t d, float s) {
      const float v = input(d) - mean[r];
      return std::fma(v, v, s);
    });
    inv[r] = 1.f / std::sqrt(squares / float(dim) + eps);
    auto g = [&](int64_t d) { return bf16_to_f32(dy[start + d]) * bf16_to_f32(w[d]); };
    for (int64_t d = 0; d < dim; ++d) xhat[start + d] = (input(d) - mean[r]) * inv[r];
    const float mg = chunked(dim, [&](int64_t d, float s) { return s + g(d); }) / float(dim);
    const float mgx = chunked(dim, [&](int64_t d, float s) { return std::fma(g(d), xhat[start + d], s); }) / float(dim);
    for (int64_t d = 0; d < dim; ++d) {
      const int64_t i = start + d;
      auto affine = [&](float z) { return f32_to_bf16(std::fma(z, bf16_to_f32(w[d]), bf16_to_f32(b[d]))); };
      y[i] = affine(xhat[i]);
      const float raw = inv[r] * std::fma(-xhat[i], mgx, g(d) - mg);
      dx[i] = f32_to_bf16(raw);
      dx_res[i] = f32_to_bf16(bf16_to_f32(dx[i]) + bf16_to_f32(residual[i]));
      // Controls: rounding xhat before applying the affine, or waiting until after the residual to round dx.
      early_cast += y[i] != affine(bf16_to_f32(f32_to_bf16(xhat[i])));
      late_cast += dx_res[i] != f32_to_bf16(raw + bf16_to_f32(residual[i]));
    }
  }
  if (!early_cast || !late_cast) throw std::runtime_error("ineffective LayerNorm rounding controls");
  for (int64_t d = 0; d < dim; ++d) {
    const float sw = chunked(rows, [&](int64_t r, float s) {
      const int64_t i = r * dim + d;
      return std::fma(bf16_to_f32(dy[i]), xhat[i], s);
    });
    const float sb = chunked(rows, [&](int64_t r, float s) { return s + bf16_to_f32(dy[r * dim + d]); });
    dw[d] = f32_to_bf16(sw);
    db[d] = f32_to_bf16(sb);
    dw_acc[d] = f32_to_bf16(bf16_to_f32(dw0[d]) + sw);
    db_acc[d] = f32_to_bf16(bf16_to_f32(db0[d]) + sb);
  }

  Device<uint16_t> input(x), weight(w), bias(b), grad(dy), res(residual);
  Device<float> m(rows), s(rows), m_rows(rows), s_rows(rows);
  Device<uint16_t> from_stats(n), together(n), plain(n);
  // A bad second pass must be rejected before the first pass writes.
  auto reject = [](auto call) {
    try {
      call();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("accepted invalid LayerNorm operands");
  };
  reject([&] { kernels::row_mean_inv_std(input.data, m.data, m.data, eps, rows, dim); });
  reject([&] { kernels::layer_norm_rows_bf16(input.data, weight.data, bias.data, nullptr, m.data, s.data, eps, rows, dim); });
  m.check("mean on rejection", std::vector<float>(rows));
  s.check("inv on rejection", std::vector<float>(rows));
  kernels::row_mean_inv_std(input.data, m.data, s.data, eps, rows, dim);
  m.check("mean", mean);
  s.check("inv", inv);
  kernels::layer_norm_from_stats_bf16(input.data, m.data, s.data, weight.data, bias.data, from_stats.data, rows, dim);
  from_stats.check("from_stats", y);
  kernels::layer_norm_rows_bf16(input.data, weight.data, bias.data, together.data, m_rows.data, s_rows.data, eps, rows, dim);
  m_rows.check("rows mean", mean);
  s_rows.check("rows inv", inv);
  together.check("rows", y);
  kernels::layer_norm_bf16(input.data, weight.data, bias.data, plain.data, eps, rows, dim);
  plain.check("plain", y);
  Device<uint16_t> inplace(x);
  kernels::layer_norm_bf16(inplace.data, weight.data, bias.data, inplace.data, eps, rows, dim);
  inplace.check("in-place forward", y);
  Device<uint16_t> saved_w(dw0), saved_b(db0);
  reject([&] {
    kernels::layer_norm_backward_bf16(input.data, m.data, s.data, weight.data, grad.data, grad.data + 1, saved_w.data, saved_b.data, rows, dim);
  });
  saved_w.check("dw on rejection", dw0);
  saved_b.check("db on rejection", db0);

  for (bool accumulate : {false, true}) {
    for (bool add : {false, true}) {
      // Nonzero prior values also check overwrite. One residual call aliases its destination.
      Device<uint16_t> gx(residual), gw(dw0), gb(db0);
      const auto* skip = add ? (accumulate ? gx.data : res.data) : nullptr;
      kernels::layer_norm_backward_bf16(input.data, m.data, s.data, weight.data, grad.data, gx.data, gw.data, gb.data, rows, dim, accumulate, skip);
      gx.check(add ? "residual dx" : "dx", add ? dx_res : dx);
      gw.check(accumulate ? "accumulated dw" : "dw", accumulate ? dw_acc : dw);
      gb.check(accumulate ? "accumulated db" : "db", accumulate ? db_acc : db);
    }
  }
  kernels::layer_norm_backward_bf16(input.data, m.data, s.data, weight.data, grad.data, grad.data, saved_w.data, saved_b.data, rows, dim, false);
  grad.check("dx in place of dy", dx);
  saved_w.check("in-place dw", dw);
  saved_b.check("in-place db", db);
  std::printf("[PASS] ordered FP32 statistics, four BF16 forwards and five backwards bitwise, early/late controls differ at %zu/%zu\n",
              early_cast, late_cast);
}

// Unlike a widened BF16 weight, this FP32 weight can change the output's BF16 code.
void rms_fp32() {
  constexpr int64_t rows = 37, dim = 2048, n = rows * dim;
  constexpr float eps = 1.e-6f;
  std::mt19937 rng(23);
  std::normal_distribution<float> normal;
  std::vector<uint16_t> x(n), dy(n), residual(n), y(n), dx(n), dx_res(n);
  std::vector<float> w(dim), dw0(dim), dw(dim), dw_acc(dim), inv(rows);
  for (auto& v : x) v = f32_to_bf16(3.f * normal(rng));
  for (auto& v : dy) v = f32_to_bf16(.3f * normal(rng));
  for (auto& v : residual) v = f32_to_bf16(.1f * normal(rng));
  for (auto& v : w) v = .3f * normal(rng);
  for (auto& v : dw0) v = .05f * normal(rng);
  size_t changed = 0;
  for (int64_t r = 0; r < rows; ++r) {
    auto value = [&](int64_t d) { return bf16_to_f32(x[r * dim + d]); };
    auto g = [&](int64_t d) { return bf16_to_f32(dy[r * dim + d]) * (1.f + w[d]); };
    const float sq = chunked(dim, [&](int64_t d, float s) { return std::fma(value(d), value(d), s); });
    const float dot = chunked(dim, [&](int64_t d, float s) { return std::fma(g(d), value(d), s); });
    const float rr = inv[r] = 1.f / std::sqrt(sq / float(dim) + eps);
    const float coef = rr * rr * rr / float(dim) * dot;
    for (int64_t d = 0; d < dim; ++d) {
      const int64_t i = r * dim + d;
      auto apply = [&](float weight) { return f32_to_bf16(value(d) * rr * (1.f + weight)); };
      y[i] = apply(w[d]);
      changed += y[i] != apply(bf16_to_f32(f32_to_bf16(w[d])));
      dx[i] = f32_to_bf16(std::fma(rr, g(d), -(coef * value(d))));
      dx_res[i] = f32_to_bf16(bf16_to_f32(dx[i]) + bf16_to_f32(residual[i]));
    }
  }
  if (!changed) throw std::runtime_error("ineffective RMSNorm weight control");
  for (int64_t d = 0; d < dim; ++d) {
    dw[d] = chunked(rows, [&](int64_t r, float s) {
      const int64_t i = r * dim + d;
      return std::fma(bf16_to_f32(dy[i]), bf16_to_f32(x[i]) * inv[r], s);
    });
    dw_acc[d] = dw0[d] + dw[d];
  }
  Device<float> weight(w), stats(rows);
  Device<uint16_t> input(x), grad(dy), out(n), from_inv(n);
  const DTensor wt{weight.data, {dim}, DType::F32};
  kernels::rms_norm_rows_bf16(input.data, wt, out.data, stats.data, eps, rows, dim);
  stats.check("RMSNorm inv", inv);
  out.check("RMSNorm rows", y);
  kernels::rms_norm_from_inv_bf16(input.data, stats.data, wt, from_inv.data, rows, dim);
  from_inv.check("RMSNorm from inv", y);
  for (bool accumulate : {false, true}) {
    Device<uint16_t> gx(residual);
    Device<float> gw(dw0);
    const DTensor dwt{gw.data, {dim}, DType::F32};
    kernels::rms_norm_backward_bf16(input.data, stats.data, wt, grad.data, gx.data, dwt, rows, dim, accumulate, accumulate ? gx.data : nullptr);
    gx.check("RMSNorm dx", accumulate ? dx_res : dx);
    gw.check("RMSNorm FP32 dw", accumulate ? dw_acc : dw);
  }
  Device<float> alias_dw(dw0);
  kernels::rms_norm_backward_bf16(input.data, stats.data, wt, grad.data, grad.data, {alias_dw.data, {dim}, DType::F32}, rows, dim, false);
  grad.check("RMSNorm dx in place of dy", dx);
  alias_dw.check("RMSNorm in-place dw", dw);
  std::printf("[PASS] RMSNorm FP32 weight, dw, accumulation and in-place residual bitwise, BF16 weight differs at %zu\n", changed);
}

}  // namespace

int main() {
  try {
    run(37, 67);  // partial chunks on both axes
    run(256, 1152);
    run(1024, 1152);
    rms_fp32();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
