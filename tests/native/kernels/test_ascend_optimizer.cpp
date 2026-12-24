// Check FlatAdamW against the scalar foreach arithmetic, including the
// intermediate dtype stores. This is a formula test, independent of a host dump.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "core/optimizer.h"
#include "core/safetensors.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

float store(DType dtype, float x) {
  return dtype == DType::BF16 ? bf16_to_f32(f32_to_bf16(x)) : x;
}

struct Parameter {
  std::string name;
  DType dtype;
  std::vector<float> p, grad, m, v;

  Parameter(std::string name, DType dtype, size_t n) : name(name), dtype(dtype), p(n), grad(n), m(n), v(n) {}
};

// Exercise the real compacted gradient layout, including an intervening
// frozen parameter and alignment gaps between adjacent trainable tensors.
ModelWeights load(const std::vector<Parameter>& params) {
  std::string path = (std::filesystem::temp_directory_path() / "frt-adamw-XXXXXX").string();
  const int fd = mkstemp(path.data());
  if (fd < 0) throw std::runtime_error("cannot create temporary checkpoint");
  close(fd);
  struct Cleanup {
    const std::string& path;
    ~Cleanup() { std::remove(path.c_str()); }
  } cleanup{path};
  std::vector<SafetensorsTensor> tensors;
  for (const auto& t : params) tensors.push_back({t.name, DType::F32, {int64_t(t.p.size())}, t.p.data()});
  write_safetensors(path, tensors);
  return ModelWeights::load(path, [](const auto& name) { return name == "frozen"; }, [&](const auto& name, DType) {
    for (const auto& t : params)
      if (t.name == name) return t.dtype;
    throw std::runtime_error("unexpected parameter " + name);
  });
}

void upload(void* dst, const Parameter& t) {
  if (t.dtype == DType::F32) {
    copy_host_to_device(dst, t.grad.data(), t.grad.size() * sizeof(float));
  } else {
    std::vector<uint16_t> codes(t.grad.size());
    std::transform(t.grad.begin(), t.grad.end(), codes.begin(), f32_to_bf16);
    copy_host_to_device(dst, codes.data(), codes.size() * sizeof(uint16_t));
  }
}

void check(const std::string& field, DType dtype, const void* src, const std::vector<float>& ref) {
  if (!src) throw std::runtime_error("missing " + field);
  std::vector<float> got(ref.size());
  if (dtype == DType::F32) {
    copy_device_to_host(got.data(), src, got.size() * sizeof(float));
  } else {
    std::vector<uint16_t> codes(ref.size());
    copy_device_to_host(codes.data(), src, codes.size() * sizeof(uint16_t));
    std::transform(codes.begin(), codes.end(), got.begin(), bf16_to_f32);
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(ref[i])) continue;
    std::fprintf(stderr, "%s %s[%zu] got %a expected %a\n", dtype_name(dtype), field.c_str(), i, got[i], ref[i]);
    throw std::runtime_error("foreach bit mismatch");
  }
}

// Every ordinary gradient is an integer multiple of 2^-19 with magnitude
// below 2^-6. Even the largest tensor's sum of squares is exact in double.
// The separate precision witness needs 49 bits across two reduction tasks.
float clip(FlatAdamW& opt, DeviceBuffer& grads, const std::vector<Parameter>& params, const AdamWConfig& config, DType stack) {
  std::vector<double> squares;
  double raw = 0, rounded = 0;
  for (const auto& t : params) {
    if (t.name == "frozen") continue;
    double sum = 0;
    for (float g : t.grad) sum += double(g) * g;
    squares.push_back(sum);
    const double norm = store(t.dtype, std::sqrt(sum));
    raw += sum;
    rounded += norm * norm;
  }
  std::vector<double> observed;
  opt.set_norm_reducer([&](const auto& sums) { observed = sums; });
  const auto got = opt.clip(grads);
  opt.set_norm_reducer({});
  if (observed.size() != squares.size()) throw std::runtime_error("wrong number of parameter norms");
  for (size_t i = 0; i < squares.size(); ++i) {
    if (observed[i] == squares[i]) continue;
    std::fprintf(stderr, "sum of squares[%zu] got %a expected %a\n", i, observed[i], squares[i]);
    throw std::runtime_error("gradient reduction mismatch");
  }
  const float norm = store(stack, std::sqrt(rounded));
  const float denom = store(stack, norm + 1.e-6f);
  const float scale = config.max_grad_norm <= 0 ? 1.f : std::min(1.f, store(stack, float(config.max_grad_norm) / denom));
  if (got.total_norm_fp64 != std::sqrt(raw) || got.total_norm != norm || got.coefficient != scale) {
    std::fprintf(stderr, "raw, stacked, scale got %a %a %a expected %a %a %a\n", got.total_norm_fp64, got.total_norm,
                 got.coefficient, std::sqrt(raw), norm, scale);
    throw std::runtime_error("gradient clip mismatch");
  }
  return scale;
}

struct Controls {
  bool unrounded_scale = false, skipped_store = false;
};

void reference(Parameter& t, const AdamWConfig& config, int step, double lr, float scale, Controls& controls) {
  const auto cast = [&](float x) { return store(t.dtype, x); };
  const float decay = float(1. - lr * config.weight_decay);
  const float correction = float(std::sqrt(1. - std::pow(config.beta2, double(step))));
  const float update = float(-lr / (1. - std::pow(config.beta1, double(step))));
  for (size_t i = 0; i < t.p.size(); ++i) {
    const float g = cast(t.grad[i] * cast(scale));
    const float p = cast(t.p[i] * decay);
    const auto lerp = [&](float x) { return cast(std::fma(float(1. - config.beta1), x - t.m[i], t.m[i])); };
    const float m = lerp(g);
    const float old = t.v[i] * float(config.beta2);
    const float v = cast(std::fma(float(1. - config.beta2), g * g, cast(old)));
    const float denom = cast(cast(cast(std::sqrt(v)) / correction) + float(config.eps));
    // Two incorrect variants must each be distinguishable on the input.
    controls.unrounded_scale |= m != lerp(cast(t.grad[i] * scale));
    controls.skipped_store |= v != cast(std::fma(float(1. - config.beta2), g * g, old));
    t.p[i] = cast(std::fma(update, m / denom, p));
    t.m[i] = m;
    t.v[i] = v;
  }
}

void reject_unsupported(ModelWeights& weights) {
  auto reject = [&](const AdamWConfig& config) {
    try {
      FlatAdamW opt(weights, config);
    } catch (const std::exception& e) {
      if (std::string(e.what()).find("foreach") == std::string::npos) throw;
      return;
    }
    throw std::runtime_error("accepted unsupported AdamW implementation");
  };
  AdamWConfig config;
  config.impl = AdamWImpl::kFusedBf16;
  reject(config);
  config.impl = AdamWImpl::kFusedFp32Master;
  reject(config);
  config.impl = AdamWImpl::kForeach;
  config.shards = 2;
  reject(config);
}

void reject_bad_inputs(FlatAdamW& opt, size_t bytes) {
  DeviceBuffer short_grads(bytes - sizeof(float));
  auto reject = [&](auto run) {
    try {
      run();
    } catch (const std::invalid_argument&) {
      if (opt.steps() != 0) throw std::runtime_error("failed step changed step count");
      return;
    }
    throw std::runtime_error("accepted invalid optimizer input");
  };
  reject([&] { opt.clip(short_grads); });
  reject([&] { opt.step(short_grads, 1.e-3); });
  reject([&] { opt.step_finish(short_grads); });
  reject([&] { opt.update_bytes(short_grads, 0, bytes); });
  reject([&] { opt.update_bytes(short_grads, 1, 4); });
  DeviceBuffer p(64), g(64), m(64), v(64);
  reject([&] {
    kernels::adamw_step_foreach(DType::F16, p.data(), g.data(), m.data(), v.data(), 1, 1.f, 1.e-3, 0.9, 0.95, 1.e-8, 0., 1);
  });
}

void square_order() {
  // Each small square is lost if added directly to 1. The four odd
  // lanes below combine to one ulp before reaching lane 0 in the tree.
  // A short tail is added to the corresponding lanes after all vectors.
  constexpr int n = 4099;
  std::vector<float> input(n + 8);
  input[0] = 1;
  for (int lane : {1, 3, 5, 7}) input[4 * lane] = 0x1p-27f;
  input[n - 1] = 0x1p-26f;
  input[n + 1] = std::numeric_limits<float>::denorm_min();
  input[n + 5] = std::numeric_limits<float>::max();
  const int64_t first[] = {0, n + 1, n + 5}, last[] = {n, n + 2, n + 6};
  const double large = input[n + 5];
  const double expected[] = {1. + 0x1p-51, 0x1p-298, large * large};
  DeviceBuffer x(input.size() * sizeof(float)), begin(sizeof(first)), end(sizeof(last)), out(sizeof(expected));
  copy_host_to_device(x.data(), input.data(), x.nbytes());
  copy_host_to_device(begin.data(), first, sizeof(first));
  copy_host_to_device(end.data(), last, sizeof(last));
  kernels::range_sum_squares_f32(static_cast<const float*>(x.data()), begin.as_int64(), end.as_int64(), static_cast<double*>(out.data()),
                                 std::size(expected));
  double got[std::size(expected)];
  copy_device_to_host(got, out.data(), sizeof(got));
  for (size_t i = 0; i < std::size(got); ++i) {
    if (got[i] == expected[i]) continue;
    std::fprintf(stderr, "sum of squares[%zu] got %a expected %a\n", i, got[i], expected[i]);
    throw std::runtime_error("FP64 tree or exponent mismatch");
  }
}

void signed_sums() {
  // In-range additions are left to right. The first two halfway additions
  // round down and up respectively, and the third leaves a negative residual.
  const double inputs[] = {1., 0x1p-53, -1., 0x1.0000000000001p0, 0x1p-53, -1., -1., -0x1p-52, 1.,
                           0x1p80, -0x1p80, 0x1p-80, -8., 3.5, 2.};
  const int64_t first[] = {0, 3, 6, 9, 12}, last[] = {3, 6, 9, 12, 15};
  const double expected[] = {0., 0x1p-51, -0x1p-52, 0x1p-80, -2.5};
  auto send = [](const auto& values) {
    DeviceBuffer b(sizeof(values));
    copy_host_to_device(b.data(), values, b.nbytes());
    return b;
  };
  auto x = send(inputs), begin = send(first), end = send(last);
  DeviceBuffer out(sizeof(expected));
  double got[std::size(expected)];
  kernels::range_sum_f64(static_cast<const double*>(x.data()), begin.as_int64(), end.as_int64(), static_cast<double*>(out.data()),
                         std::size(expected));
  copy_device_to_host(got, out.data(), sizeof(got));
  for (size_t i = 0; i < std::size(got); ++i) {
    if (std::bit_cast<uint64_t>(got[i]) == std::bit_cast<uint64_t>(expected[i])) continue;
    std::fprintf(stderr, "range_sum_f64[%zu] got %a expected %a\n", i, got[i], expected[i]);
    throw std::runtime_error("FP64 range sum mismatch");
  }
}

void run(const char* name, DType stack, const AdamWConfig& config, Controls& controls) {
  const bool recipe = stack == DType::F32 && config.max_grad_norm > 0;
  // The long run crosses the boundary of 256 tasks of 4096 elements.
  std::vector<Parameter> params;
  params.emplace_back("matrix", DType::BF16, recipe ? (1 << 20) + 13 : 4109);
  params.emplace_back("zero", DType::BF16, 7);
  params.emplace_back("frozen", DType::F32, 11);
  params.emplace_back("bias", stack, 4123);
  if (stack == DType::F32) params.emplace_back("precision", DType::F32, 4097);
  std::mt19937 rng(521);
  // Sum twelve uniforms to approximate a normal sample with standard
  // deviation 1024. Use the weight and gradient scales of the host dump.
  auto sample = [&]() {
    int total = -6138;
    for (int i = 0; i < 12; ++i) total += int(rng() % 1024);
    return float(total);
  };
  for (auto& t : params) {
    for (auto& p : t.p) p = store(t.dtype, sample() * (0.05f / 1024));
    t.p[0] = 0.f;
    t.p[1] = -0.f;
  }
  auto weights = load(params);
  if (stack == DType::BF16) reject_unsupported(weights);
  FlatAdamW opt(weights, config);
  if (opt.steps() != 0 || opt.has_master()) throw std::runtime_error("wrong initial state");
  if (recipe) reject_bad_inputs(opt, weights.grad_total_bytes());
  DeviceBuffer grads(weights.grad_total_bytes());
  if (stack == DType::BF16) {
    zero_device(grads.data(), grads.nbytes());
    clip(opt, grads, params, config, stack);  // zero norm, positive maximum, clamped to one
  }
  for (int step : {1, 2}) {
    zero_device(grads.data(), grads.nbytes());
    for (auto& t : params) {
      if (t.name == "frozen") continue;
      if (t.name == "precision") {
        t.grad.front() = 0x1.000002p-10f;
        t.grad.back() = 0x1p-34f;
      } else if (t.name != "zero") {
        for (auto& g : t.grad) g = store(t.dtype, sample() * 0x1p-19f);
      }
      if (config.max_grad_norm <= 0 && step == 2) std::fill(t.grad.begin(), t.grad.end(), 0.f);
      upload(static_cast<char*>(grads.data()) + weights.get(t.name).grad_offset, t);
    }
    // A second step without clip() must not inherit the previous scale.
    const float scale = recipe && step == 2 ? 1.f : clip(opt, grads, params, config, stack);
    if (config.max_grad_norm > 0 && step == 1 && scale >= 1.f) throw std::runtime_error("inactive clipping control");
    const double lr = recipe ? lr_at(config, step - 1) : config.lr;
    opt.step(grads, lr);
    if (opt.steps() != step) throw std::runtime_error("wrong step count");
    for (auto& t : params) {
      const auto& p = weights.get(t.name);
      if (t.name == "frozen") {
        if (opt.state_nbytes(p) || opt.state_data(0, p, 0) || opt.state_data(1, p, 0)) throw std::runtime_error("frozen state");
      } else {
        reference(t, config, step, lr, scale, controls);
        check(t.name + ".grad", t.dtype, static_cast<char*>(grads.data()) + p.grad_offset, t.grad);
        check(t.name + ".exp_avg", t.dtype, opt.state_data(0, p, 0), t.m);
        check(t.name + ".exp_avg_sq", t.dtype, opt.state_data(1, p, 0), t.v);
      }
      check(t.name, t.dtype, weights.device_ptr(p), t.p);
    }
    std::printf("[PASS] %s step=%d scale=%a lr=%g parameters, gradients and both moments bitwise\n", name, step, scale, lr);
  }
}

}  // namespace

int main() {
  try {
    signed_sums();
    square_order();
    Controls controls;
    AdamWConfig config;
    run("mixed default", DType::F32, config, controls);
    config.lr = 0.01;
    config.weight_decay = 0.5;
    config.max_grad_norm = 0.0625;
    run("BF16 clipped", DType::BF16, config, controls);
    config.max_grad_norm = 0;
    run("mixed unclipped", DType::F32, config, controls);
    if (!controls.unrounded_scale || !controls.skipped_store) throw std::runtime_error("ineffective rounding controls");
    std::puts("[PASS] FP64 reductions, frozen parameter, zero gradients, decay, rounding controls and unsupported modes");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
