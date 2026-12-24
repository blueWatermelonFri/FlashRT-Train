// One flow block, starting at the final norm's BF16 output.
// The noised input is checked separately: the expert between it and the head is not run here.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/blas.h"
#include "core/optimizer.h"
#include "kernels/kernels.h"
#include "models/pi05/flow_matching.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

template <class T>
void upload(const DTensor& t, const std::vector<T>& data) {
  if (data.size() * sizeof(T) != t.nbytes()) throw std::runtime_error("wrong upload size");
  copy_host_to_device(t.data, data.data(), t.nbytes());
}

template <class T = float>
std::vector<T> readback(const DTensor& t) {
  std::vector<T> data(t.numel());
  if (data.size() * sizeof(T) != t.nbytes()) throw std::runtime_error("wrong readback size");
  copy_device_to_host(data.data(), t.data, t.nbytes());
  return data;
}

void check(const char* name, int index, double got, double expected, double tolerance = 0.) {
  if (std::fabs(got - expected) <= tolerance) return;
  std::fprintf(stderr, "%s[%d]: got %.12g expected %.12g\n", name, index, got, expected);
  throw std::runtime_error("action head mismatch");
}

void same_bits(const char* name, const std::vector<float>& got, const std::vector<float>& expected) {
  if (got.size() != expected.size()) throw std::runtime_error("wrong size after resume");
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::isfinite(got[i]) && !std::memcmp(&got[i], &expected[i], sizeof(float))) continue;
    std::fprintf(stderr, "%s[%zu] after resume: got %a expected %a\n", name, i, got[i], expected[i]);
    throw std::runtime_error("action head resume mismatch");
  }
}

// The projection's FP32 weight, bias and moments are saved alongside the step.
// The new optimizer gets its own allocations and builds its own plan.
struct ParamState {
  std::vector<float> value, m, v;
};

struct Head {
  ModelWeights weights;
  DeviceBuffer grads;
  FlatAdamW adam;

  Head(const std::vector<float>& w, const std::vector<float>& b, const AdamWConfig& config)
      : weights(ModelWeights::from_host({{"action_out_proj.weight", {static_cast<int64_t>(b.size()), arch::kExpertDim}, w.data()},
                                         {"action_out_proj.bias", {static_cast<int64_t>(b.size())}, b.data()}})),
        grads(weights.grad_total_bytes()), adam(weights, config) {
    zero_device(grads.data(), grads.nbytes());
  }

  DTensor param(int i) const {
    const auto& p = weights.params().at(i);
    return {weights.device_ptr(p), p.shape, p.dtype};
  }

  DTensor grad(int i) const {
    const auto& p = weights.params().at(i);
    return {static_cast<char*>(grads.data()) + p.grad_offset, p.shape, p.dtype};
  }

  DTensor moment(int i, int which) {
    const auto& p = weights.params().at(i);
    void* data = adam.state_data(which, p, 0);
    if (!data || adam.state_nbytes(p) != p.nbytes) throw std::runtime_error("missing foreach state");
    return {data, p.shape, p.dtype};
  }

  ParamState save(int i) { return {readback(param(i)), readback(moment(i, 0)), readback(moment(i, 1))}; }

  void restore(int i, const ParamState& s) {
    upload(param(i), s.value);
    upload(moment(i, 0), s.m);
    upload(moment(i, 1), s.v);
  }
};

void run() {
  constexpr int B = 2, S = 50, A = 32, D = arch::kExpertDim, rows = B * S, count = rows * A;
  std::vector<DeviceBuffer> storage;
  auto alloc = [&](const std::vector<int64_t>& shape, DType dtype = DType::F32) {
    storage.emplace_back(numel(shape) * dtype_size(dtype));
    return DTensor{storage.back().data(), shape, dtype};
  };

  // Residuals are integer multiples of 25/8192. Division by 1600 in the
  // mean-loss derivative then gives multiples of 2^-19. Even the worst-case
  // dX sum has at most (1024*3*2 + 14*64) * 50 * 32 < 2^24 integer units.
  std::mt19937 rng(7);
  auto sample = [&](int limit) { return int(rng() % (2 * limit + 1)) - limit; };
  std::vector<uint16_t> hidden(rows * D);
  std::vector<float> weights(A * D), bias(A), actions(count), noise(count);
  for (auto& v : hidden) v = f32_to_bf16(sample(3) / 4.f);
  for (auto& v : weights) v = sample(2) * (25.f / 2048);
  for (auto& v : bias) v = sample(4) * (25.f / 128);
  for (auto& v : actions) v = sample(5) * (25.f / 128);
  for (auto& v : noise) v = sample(5) * (25.f / 128);

  StepInputs in;
  in.batch = B;
  in.time = {0.25f, 0.75f};
  in.actions = alloc({B, S, A});
  in.noise = alloc({B, S, A});
  const auto time = alloc({B}), xt = alloc({B, S, A}), h = alloc({B, S, D}, DType::BF16);
  upload(in.actions, actions);
  upload(in.noise, noise);
  upload(time, in.time);
  upload(h, hidden);

  Blas blas;
  FlowMatchingObjective flow;
  flow.block_input(0, in, time, xt);
  const AdamWConfig config;
  Head head(weights, bias, config);
  struct Output { DTensor pi, loss, dpi, dx, dh; };
  auto backward = [&](Head& model) {
    const auto x = alloc(h.shape), pi = alloc(xt.shape), loss = alloc(xt.shape), dpi = alloc(xt.shape);
    const auto dx = alloc(h.shape), dh = alloc(h.shape, DType::BF16);
    const auto w = model.param(0), b = model.param(1), dw = model.grad(0), db = model.grad(1);
    kernels::cast_bf16_to_f32(h.as<uint16_t>(), x.as<float>(), h.numel());
    blas.linear(DType::F32, x.data, w.data, b.data, pi.data, rows, D, A);
    flow.loss(in, {pi}, loss);
    DTensor count_dev;
    if (in.loss_mask.data) {
      count_dev = alloc({1});
      kernels::loss_mask_count(in.loss_mask, count_dev.as<float>());
    }
    flow.loss_backward(in, {pi}, {dpi}, in.loss_mask, count_dev);
    blas.linear_input_grad(DType::F32, dpi.data, w.data, dx.data, rows, D, A);
    kernels::cast_f32_to_bf16(dx.as<float>(), dh.as<uint16_t>(), dx.numel());
    blas.matmul(DType::F32, true, dpi.data, rows, A, false, x.data, rows, D, dw.data, 1);
    upload(db, bias);  // nonzero initial contents must be overwritten on the first call
    kernels::sum_rows_accumulate(dpi, db, rows, A, false);
    return Output{pi, loss, dpi, dx, dh};
  };
  auto update = [&](Head& model) {
    const auto clip = model.adam.clip(model.grads);
    model.adam.step(model.grads, lr_at(config, model.adam.steps()));
    return clip;
  };
  const auto [pi, loss, dpi, dx, dh] = backward(head);
  const auto dw = head.grad(0), db = head.grad(1);
  const auto first_db = readback(db);
  const auto clip1 = update(head);
  // Exercise accumulation only after the optimizer has consumed the single gradient.
  kernels::sum_rows_accumulate(dpi, db, rows, A, true);
  const auto second_db = readback(db);
  const auto noised = readback(xt), predicted = readback(pi), losses = readback(loss), gradients = readback(dpi);
  const auto gx = readback(dx), gw = readback(dw);
  const auto gh = readback<uint16_t>(dh);

  std::vector<double> residuals(count), ref_dx(rows * D), ref_dw(A * D), ref_db(A);
  bool rejected_reversed_target = false;
  for (int r = 0; r < rows; ++r) {
    const double t = in.time[r / S];
    for (int a = 0; a < A; ++a) {
      const int i = r * A + a;
      check("x_t", i, noised[i], t * noise[i] + (1 - t) * actions[i]);
      double y = bias[a];
      for (int d = 0; d < D; ++d) y += double(bf16_to_f32(hidden[r * D + d])) * weights[a * D + d];
      const double target = double(noise[i]) - actions[i], residual = y - target, grad = 2 * residual / count;
      residuals[i] = residual;
      check("pi", i, predicted[i], y);
      check("loss", i, losses[i], static_cast<float>(residual * residual));
      check("dPi", i, gradients[i], grad);
      if (gradients[i] != 2 * (y + target) / count) rejected_reversed_target = true;
      ref_db[a] += grad;
      for (int d = 0; d < D; ++d) {
        ref_dx[r * D + d] += grad * weights[a * D + d];
        ref_dw[a * D + d] += grad * bf16_to_f32(hidden[r * D + d]);
      }
    }
  }
  if (!rejected_reversed_target) throw std::runtime_error("accepted actions - noise");
  for (int i = 0; i < rows * D; ++i) {
    check("dX", i, gx[i], ref_dx[i]);
    check("dHidden", i, bf16_to_f32(gh[i]), bf16_to_f32(f64_to_bf16(ref_dx[i])));
  }
  for (int i = 0; i < A * D; ++i) check("dW", i, gw[i], ref_dw[i]);
  for (int i = 0; i < A; ++i) {
    check("db", i, first_db[i], ref_db[i]);
    check("accumulated db", i, second_db[i], 2 * ref_db[i]);
  }

  // Keep 50 alternating rows, with different time positions in the two samples.
  // Both mask types use max(BF16(sum(mask)), 1), including the halfway case 650.
  auto make_mask = [&](int width) {
    std::vector<float> mask(count, 0.f);
    for (int r = 0; r < rows; ++r)
      if (r % 2 == r / S)
        for (int a = 0; a < width; ++a) mask[r * A + a] = 1.f;
    return mask;
  };
  const auto denom = alloc({1});
  for (DType dtype : {DType::BF16, DType::F32}) {
    in.loss_mask = alloc(pi.shape, dtype);
    for (int width : {7, 13, 0}) {
      const auto mask = make_mask(width);
      if (dtype == DType::BF16) {
        std::vector<uint16_t> bits(count);
        for (int i = 0; i < count; ++i) bits[i] = f32_to_bf16(mask[i]);
        upload(in.loss_mask, bits);
      } else {
        upload(in.loss_mask, mask);
      }
      upload(dpi, std::vector<float>(count, 1.f));  // every masked element must be overwritten
      kernels::loss_mask_count(in.loss_mask, denom.as<float>());
      flow.loss_backward(in, {pi}, {dpi}, in.loss_mask, denom);
      const double divisor = width == 13 ? 648 : width == 7 ? 350 : 1;
      check("loss_mask_count", width, readback(denom)[0], divisor);
      const auto masked = readback(dpi);
      for (int i = 0; i < count; ++i) {
        const double ref = 2 * mask[i] * residuals[i] / divisor;
        const double tolerance = 4 * std::numeric_limits<float>::epsilon() * std::fabs(ref);
        check("masked dPi", i, masked[i], ref, tolerance);
      }
      std::printf("[PASS] %s mask active=%d denominator=%.0f gradients=%d\n", dtype_name(dtype), S * width, divisor, count);
    }
  }

  const auto saved_w = head.save(0), saved_b = head.save(1);
  const auto saved_steps = head.adam.steps();
  check("saved steps", 0, saved_steps, 1);
  check("unclipped scale", 0, clip1.coefficient, 1);
  if (!(clip1.total_norm > 0 && clip1.total_norm < config.max_grad_norm) || saved_w.value == weights || saved_b.value == bias)
    throw std::runtime_error("expected an unclipped first update of both tensors");

  // Recompute all outputs and gradients on the updated parameters. The
  // narrower mask now triggers clipping at the default max_grad_norm.
  constexpr int active = 13;
  in.loss_mask = alloc(pi.shape);
  upload(in.loss_mask, make_mask(active));
  const auto next = backward(head);
  const auto clip2 = update(head);
  check("continuous steps", 0, head.adam.steps(), 2);
  if (!(clip2.total_norm > config.max_grad_norm && clip2.coefficient > 0 && clip2.coefficient < 1) || readback(next.loss) == losses)
    throw std::runtime_error("expected a changed loss and a clipped second update");
  check("clipped scale", 0, clip2.coefficient, float(config.max_grad_norm) / (clip2.total_norm + 1.e-6f));

  Head resumed(weights, bias, config);
  resumed.restore(0, saved_w);
  resumed.restore(1, saved_b);
  resumed.adam.set_steps(saved_steps);
  const auto replay = backward(resumed);
  const auto clip_resume = update(resumed);
  check("resumed steps", 0, resumed.adam.steps(), 2);
  check("total norm", 0, clip_resume.total_norm, clip2.total_norm);
  check("fp64 norm", 0, clip_resume.total_norm_fp64, clip2.total_norm_fp64);
  check("clip scale", 0, clip_resume.coefficient, clip2.coefficient);
  same_bits("pi", readback(replay.pi), readback(next.pi));
  same_bits("loss", readback(replay.loss), readback(next.loss));
  same_bits("dPi", readback(replay.dpi), readback(next.dpi));
  same_bits("dX", readback(replay.dx), readback(next.dx));
  if (readback<uint16_t>(replay.dh) != readback<uint16_t>(next.dh)) throw std::runtime_error("BF16 dHidden after resume");
  for (int i : {0, 1}) {
    const auto actual = resumed.save(i), expected = head.save(i);
    const auto& saved = i == 0 ? saved_w : saved_b;
    if (expected.value == saved.value || expected.m == saved.m || expected.v == saved.v)
      throw std::runtime_error("second update did not advance a parameter or moment");
    const auto grad = readback(head.grad(i));
    same_bits(i == 0 ? "dW" : "db", readback(resumed.grad(i)), grad);
    same_bits(i == 0 ? "W" : "b", actual.value, expected.value);
    same_bits("exp_avg", actual.m, expected.m);
    same_bits("exp_avg_sq", actual.v, expected.v);
    // The masked rows have zero new gradient. Default decay rounds to one,
    // so losing the saved moments would leave these parameters unchanged.
    bool moved = false;
    for (size_t j = active * (i == 0 ? D : 1); j < grad.size(); ++j) {
      check("masked gradient", j, grad[j], 0);
      moved |= expected.value[j] != saved.value[j];
    }
    if (!moved) throw std::runtime_error("missing momentum update on masked rows");
  }
  std::printf("[PASS] action head foreach steps=2 norm=%.9g,%.9g scale=%.9g,%.9g resume bitwise (loss, gradients, params, m, v)\n",
              clip1.total_norm, clip2.total_norm, clip1.coefficient, clip2.coefficient);
}

}  // namespace

int main() {
  try {
    run();
    std::puts("[PASS] action head x_t, pi, loss, dPi, dX, BF16 dHidden, dW, db and accumulation (reversed target rejected)");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
