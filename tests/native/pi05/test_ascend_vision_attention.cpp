// Split SigLIP attention between the Q/K/V and output projections. The
// output projection is the identity here. The GEMMs use the full shapes.
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/blas.h"
#include "kernels/kernels.h"
#include "models/pi05/config.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05::arch;

namespace {

constexpr int T = kVisionTokens, H = kVisionHeads, D = kVisionHeadDim, G = 16;
constexpr int N = T * H * D, M = H * T * T;
static_assert(T == 256 && H == 16 && D == 72 && T % G == 0);
using Codes = std::vector<uint16_t>;
using Values = std::vector<float>;
float bf(float x) { return bf16_to_f32(f32_to_bf16(x)); }

// Each of G distinct tokens occurs T/G times per head. Form the reference
// on the distinct tokens, then expand it to the device layout.
int group(int t) { return (t + t / G) % G; }

Codes expand(const Values& rows, bool head_major) {
  Codes result(N);
  for (int h = 0; h < H; ++h)
    for (int t = 0; t < T; ++t)
      for (int d = 0; d < D; ++d)
        result[(head_major ? h * T + t : t * H + h) * D + d] = f32_to_bf16(rows[(h * G + group(t)) * D + d]);
  return result;
}

Codes scores(const Values& matrix) {
  Codes result(M);
  for (int h = 0; h < H; ++h)
    for (int i = 0; i < T; ++i)
      for (int j = 0; j < T; ++j)
        result[(h * T + i) * T + j] = f32_to_bf16(matrix[(h * G + group(i)) * G + group(j)]);
  return result;
}

void check(const char* name, const uint16_t* src, const Codes& ref) {
  Codes actual(ref.size());
  copy_device_to_host(actual.data(), src, actual.size() * sizeof(uint16_t));
  for (size_t i = 0; i < ref.size(); ++i) {
    if (actual[i] == ref[i]) continue;
    std::fprintf(stderr, "%s[%zu] got %a expected %a\n", name, i, bf16_to_f32(actual[i]), bf16_to_f32(ref[i]));
    throw std::runtime_error("vision attention mismatch");
  }
}

void run() {
  constexpr int size = H * G * D;
  const float scale = 1.f / std::sqrt(float(D));
  Values q(size), k(size), v(size), grad(size), mixed(size), dq(size), dk(size), dv(size);
  Values logits(H * G * G), dp(H * G * G), dl(H * G * G);
  std::mt19937 rng(267);
  auto sample = [&](int r) { return int(rng() % (2 * r + 1)) - r; };
  int rounding_controls = 0, nonzero_q = 0, nonzero_k = 0;
  for (int h = 0; h < H; ++h) {
    auto row = [=](int i) { return (h * G + i) * D; };
    auto at = [=](int i, int j) { return (h * G + i) * G + j; };
    // Within each pair Q has equal entries and K has a constant pair
    // sum. Every query has equal scores across keys, but K still varies.
    for (int d = 0; d < D; d += 2) {
      const float center = sample(2) / 8.f;
      for (int i = 0; i < G; ++i) {
        const int a = row(i) + d;
        const float delta = sample(4) / 8.f;
        q[a] = q[a + 1] = sample(4) / 8.f;
        k[a] = center + delta;
        k[a + 1] = center - delta;
      }
    }
    for (int d = 0; d < D; ++d) {
      float sv = 0, sg = 0;
      for (int i = 0; i < G; ++i) {
        const int a = row(i) + d;
        v[a] = (i % 2 ? -1 : 1) * (6 + sample(1)) / 8.f;
        grad[a] = (6 + sample(1)) / 8.f;
        sv += v[a];
        sg += grad[a];
      }
      for (int i = 0; i < G; ++i) {
        mixed[row(i) + d] = bf(sv / G);
        dv[row(i) + d] = bf(sg / G);
      }
    }
    for (int i = 0; i < G; ++i) {
      float mean = 0;
      for (int j = 0; j < G; ++j) {
        float score = 0, dot = 0;
        for (int d = 0; d < D; ++d) {
          score = std::fma(q[row(i) + d], k[row(j) + d], score);
          dot = std::fma(grad[row(i) + d], v[row(j) + d], dot);
        }
        logits[at(i, j)] = bf(score);
        if (logits[at(i, j)] != logits[at(i, 0)]) throw std::runtime_error("nonuniform score row");
        dp[at(i, j)] = bf(dot);
        mean += dp[at(i, j)] / G;
      }
      for (int j = 0; j < G; ++j) {
        const float z = (dp[at(i, j)] - mean) / T;
        const float g = bf(bf(z) * scale);
        rounding_controls += g != bf(z * scale);
        dl[at(i, j)] = g;
        // Check that every dQ/dK dot is exact in any FP32 order. In
        // 2^-18 units the absolute sum is below 256 * 2048 * 6 < 2^24.
        if (!(std::fabs(g) >= 0x1p-8f && std::fabs(g) < 0x1p-4f)) throw std::runtime_error("gradient outside exact range");
        for (int d = 0; d < D; ++d) {
          dq[row(i) + d] = std::fma(g, k[row(j) + d], dq[row(i) + d]);
          dk[row(j) + d] = std::fma(g, q[row(i) + d], dk[row(j) + d]);
        }
      }
    }
  }
  for (int i = 0; i < size; ++i) {
    dq[i] = bf(dq[i] * (T / G));
    dk[i] = bf(dk[i] * (T / G));
    nonzero_q += dq[i] != 0;
    nonzero_k += dk[i] != 0;
  }
  if (!rounding_controls || !nonzero_q || !nonzero_k || expand(q, true) == expand(q, false))
    throw std::runtime_error("ineffective attention controls");

  Blas blas;
  std::vector<DeviceBuffer> storage;
  auto alloc = [&](int n) {
    storage.emplace_back(n * sizeof(uint16_t));
    return static_cast<uint16_t*>(storage.back().data());
  };
  auto upload = [&](const Codes& host) {
    auto* dst = alloc(host.size());
    copy_host_to_device(dst, host.data(), host.size() * sizeof(uint16_t));
    return dst;
  };
  auto heads = [&](const char* name, const Values& ref) {
    auto* out = alloc(N);
    kernels::permute_blhd_to_bhld_bf16(upload(expand(ref, false)), out, 1, T, H, D);
    check(name, out, expand(ref, true));
    return out;
  };
  auto tokens = [&](const char* name, const uint16_t* data, const Values& ref) {
    auto* out = alloc(N);
    kernels::permute_bhld_to_blhd_bf16(data, out, 1, T, H, D);
    check(name, out, expand(ref, false));
    return out;
  };
  auto* qh = heads("Q", q);
  auto* kh = heads("K", k);
  auto* vh = heads("V", v);
  auto* l = alloc(M);
  auto* p = alloc(M);
  auto* y = alloc(N);
  blas.matmul_bf16(false, qh, T, D, true, kh, T, D, l, H);
  check("logits", l, scores(logits));
  kernels::masked_softmax_bf16(l, nullptr, p, scale, H, T, 1, T);
  check("probabilities", p, Codes(M, f32_to_bf16(1.f / T)));
  blas.matmul_bf16(false, p, T, T, false, vh, T, D, y, H);
  auto* attention = tokens("PV", y, mixed);
  Codes residual(N), sum = expand(mixed, false);
  for (int i = 0; i < N; ++i) {
    residual[i] = f32_to_bf16(sample(127) / 16.f);
    sum[i] = f32_to_bf16(bf16_to_f32(sum[i]) + bf16_to_f32(residual[i]));
  }
  auto* skip = upload(residual);
  auto* out = alloc(N);
  kernels::add_bf16(skip, attention, out, N);
  check("residual", out, sum);
  kernels::add_bf16(skip, attention, skip, N);
  check("in-place residual", skip, sum);
  kernels::add_bf16(upload(residual), attention, attention, N);
  check("in-place attention", attention, sum);

  auto* dy = heads("dMixed", grad);
  auto* d = alloc(M);
  auto* dqh = alloc(N);
  auto* dkh = alloc(N);
  auto* dvh = alloc(N);
  blas.matmul_bf16(false, dy, T, D, true, vh, T, D, d, H);
  check("dP", d, scores(dp));
  blas.matmul_bf16(true, p, T, T, false, dy, T, D, dvh, H);
  kernels::masked_softmax_backward_bf16(l, nullptr, d, d, scale, H, T, 1, T);
  check("dLogits", d, scores(dl));
  blas.matmul_bf16(false, d, T, T, false, kh, T, D, dqh, H);
  blas.matmul_bf16(true, d, T, T, false, qh, T, D, dkh, H);
  tokens("dQ", dqh, dq);
  tokens("dK", dkh, dk);
  tokens("dV", dvh, dv);
  std::printf("[PASS] split vision attention T=%d heads=%d dim=%d, scores=%d, dQ/dK/dV=%d each, rounding controls=%d\n",
              T, H, D, M, N, rounding_controls);
}

}  // namespace

int main() {
  try {
    run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
