// One flow block, starting at the final norm's BF16 output.
// The noised input is checked separately: the expert between it and the head is not run here.
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/blas.h"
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
  const auto time = alloc({B}), xt = alloc({B, S, A}), pi = alloc({B, S, A}), loss = alloc({B, S, A}), dpi = alloc({B, S, A});
  const auto h = alloc({B, S, D}, DType::BF16), x = alloc(h.shape), w = alloc({A, D}), b = alloc({A});
  const auto dx = alloc(h.shape), dh = alloc(h.shape, DType::BF16), dw = alloc(w.shape), db = alloc(b.shape);
  upload(in.actions, actions);
  upload(in.noise, noise);
  upload(time, in.time);
  upload(h, hidden);
  upload(w, weights);
  upload(b, bias);

  Blas blas;
  FlowMatchingObjective flow;
  flow.block_input(0, in, time, xt);
  kernels::cast_bf16_to_f32(h.as<uint16_t>(), x.as<float>(), h.numel());
  blas.linear(DType::F32, x.data, w.data, b.data, pi.data, rows, D, A);
  flow.loss(in, {pi}, loss);
  flow.loss_backward(in, {pi}, {dpi}, {}, {});
  blas.linear_input_grad(DType::F32, dpi.data, w.data, dx.data, rows, D, A);
  kernels::cast_f32_to_bf16(dx.as<float>(), dh.as<uint16_t>(), dx.numel());
  blas.matmul(DType::F32, true, dpi.data, rows, A, false, x.data, rows, D, dw.data, 1);
  upload(db, bias);  // nonzero initial contents must be overwritten on the first call
  kernels::sum_rows_accumulate(dpi, db, rows, A, false);
  const auto first_db = readback(db);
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
  const auto denom = alloc({1});
  for (DType dtype : {DType::BF16, DType::F32}) {
    in.loss_mask = alloc(pi.shape, dtype);
    for (int width : {7, 13, 0}) {
      std::vector<float> mask(count, 0.f);
      for (int r = 0; r < rows; ++r)
        if (r % 2 == r / S)
          for (int a = 0; a < width; ++a) mask[r * A + a] = 1.f;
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
