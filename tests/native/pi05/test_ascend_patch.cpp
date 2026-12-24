// The openpi_bf16 image entrance, from NCHW pixels through the BF16 cast
// and back from a supplied tower gradient. No encoder layers run here.
#include <bit>
#include <cmath>
#include <cstdint>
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

template <class T>
void upload(const DTensor& dst, const std::vector<T>& values) {
  if (dst.nbytes() != values.size() * sizeof(T)) throw std::runtime_error("bad upload size");
  copy_host_to_device(dst.data, values.data(), dst.nbytes());
}

template <class T>
void check(const char* field, int cam, const DTensor& src, const std::vector<T>& expected) {
  if (src.nbytes() != expected.size() * sizeof(T)) throw std::runtime_error("bad readback size");
  std::vector<T> got(expected.size());
  copy_device_to_host(got.data(), src.data, src.nbytes());
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::bit_cast<uint32_t>(float(got[i])) == std::bit_cast<uint32_t>(float(expected[i]))) continue;
    std::fprintf(stderr, "camera=%d %s[%zu] got %a expected %a\n", cam, field, i, double(got[i]), double(expected[i]));
    throw std::runtime_error("patch embedding mismatch");
  }
}

void run() {
  constexpr int C = kCameras, P = kPatch, S = kImage, T = kVisionTokens, D = kVisionDim, K = 3 * P * P;
  std::vector<DeviceBuffer> storage;
  auto alloc = [&](const std::vector<int64_t>& shape, DType dtype = DType::F32) {
    storage.emplace_back(numel(shape) * dtype_size(dtype));
    return DTensor{storage.back().data(), shape, dtype};
  };
  const auto w = alloc({D, 3, P, P}), b = alloc({D}), pos = alloc({T, D});
  const auto dw = alloc(w.shape), db = alloc(b.shape), dpos = alloc(pos.shape);
  const auto patches = alloc({1, T, K}), embedded = alloc({1, T, D}), h = alloc({1, T, D}, DType::BF16);
  const auto dh = alloc({C, T, D}, DType::BF16), dy = alloc(dh.shape);
  Blas blas;
  std::mt19937 rng(1503);
  auto sample = [&](int limit) { return int(rng() % (2 * limit + 1)) - limit; };

  // X[t,k] = row[t] + col[k]. This makes both dense GEMMs independently
  // checkable in O(D * (T + K)) per camera. Pixel, weight and upstream
  // numerators are bounded by 510, 15 and 15. The largest sum of products
  // has at most 510 * 15 * max(K, C*T) integer units, exact in fp32.
  std::vector<float> weight(D * K), bias(D), table(T * D), upstream(C * T * D);
  for (auto& x : weight) x = sample(15) * 0x1p-9f;
  for (auto& x : bias) x = sample(31) * 0x1p-9f;
  for (auto& x : table) x = sample(4095) * 0x1p-18f;
  for (auto& x : upstream) x = sample(15) * 0x1p-10f;
  // An early BF16 cast turns 1 + 1/256 into 1, losing the residual.
  for (int k = 0; k < K; ++k) weight[k] = 0;
  bias[0] = 1.f + 0x1p-8f;
  table[0] = -1.f;
  std::vector<uint16_t> codes(upstream.size());
  for (size_t i = 0; i < codes.size(); ++i) codes[i] = f32_to_bf16(upstream[i]);
  upload(w, weight);
  upload(b, bias);
  upload(pos, table);
  upload(dh, codes);
  kernels::cast_bf16_to_f32(dh.as<uint16_t>(), dy.as<float>(), dh.numel());
  check("dEmbedded", -1, dy, upstream);
  // Nonzero initial contents expose an erroneous accumulation on camera 0.
  upload(dw, weight);
  upload(db, bias);
  upload(dpos, table);
  std::vector<float> ref_dw(D * K), ref_db(D), ref_dpos(T * D);
  for (int cam = 0; cam < C; ++cam) {
    const bool bf16 = cam == 1;
    const auto image = alloc({1, 3, S, S}, bf16 ? DType::BF16 : DType::F32);
    std::vector<float> row(T), col(K), pixels(3 * S * S), x(T * K);
    for (auto& v : row) v = sample(bf16 ? 127 : 255) * 0x1p-9f;
    for (auto& v : col) v = sample(bf16 ? 127 : 255) * 0x1p-9f;
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < S; ++y) {
        for (int z = 0; z < S; ++z) {
          const int t = (y / P) * (S / P) + z / P, k = (c * P + y % P) * P + z % P;
          pixels[(c * S + y) * S + z] = x[t * K + k] = row[t] + col[k];
        }
      }
    }
    if (bf16) {
      std::vector<uint16_t> bits(pixels.size());
      for (size_t i = 0; i < bits.size(); ++i) bits[i] = f32_to_bf16(pixels[i]);
      upload(image, bits);
    } else {
      upload(image, pixels);
    }
    kernels::im2col_patches(image, patches, 1, 3, S, P);
    check("patches", cam, patches, x);
    blas.linear(DType::F32, patches.data, w.data, b.data, embedded.data, T, K, D);
    std::vector<float> projected(T * D), positioned(T * D);
    std::vector<uint16_t> hidden(T * D);
    const float* g = upstream.data() + cam * T * D;
    bool lost_dw = false, lost_db = false;
    for (int d = 0; d < D; ++d) {
      double sum_w = 0, sum_w_col = 0, sum_g = 0, sum_g_row = 0;
      for (int k = 0; k < K; ++k) {
        sum_w += weight[d * K + k];
        sum_w_col = std::fma(double(weight[d * K + k]), double(col[k]), sum_w_col);
      }
      for (int t = 0; t < T; ++t) {
        const int i = t * D + d;
        projected[i] = float(std::fma(double(row[t]), sum_w, sum_w_col) + bias[d]);
        positioned[i] = projected[i] + table[i];
        hidden[i] = f32_to_bf16(positioned[i]);
        sum_g += g[i];
        sum_g_row = std::fma(double(g[i]), double(row[t]), sum_g_row);
        ref_dpos[i] += g[i];
      }
      ref_db[d] += float(sum_g);
      lost_db |= ref_db[d] != float(sum_g);
      for (int k = 0; k < K; ++k) {
        const float contribution = float(std::fma(double(col[k]), sum_g, sum_g_row));
        ref_dw[d * K + k] += contribution;
        lost_dw |= ref_dw[d * K + k] != contribution;
      }
    }
    check("projection + bias", cam, embedded, projected);
    kernels::add_broadcast_rows_f32(embedded.as<float>(), pos.as<float>(), embedded.as<float>(), 1, T, D);
    check("projection + bias + position", cam, embedded, positioned);
    kernels::cast_f32_to_bf16(embedded.as<float>(), h.as<uint16_t>(), h.numel());
    check("BF16 hidden codes", cam, h, hidden);
    if (hidden[0] == f32_to_bf16(bf16_to_f32(f32_to_bf16(projected[0])) + table[0]))
      throw std::runtime_error("ineffective early-rounding control");

    // The tower recomputes patches and accumulates the shared projection
    // parameters camera by camera. It never requests a pixel gradient.
    const DTensor grad{dy.as<float>() + cam * T * D, {1, T, D}, DType::F32};
    kernels::im2col_patches(image, patches, 1, 3, S, P);
    blas.matmul(DType::F32, true, grad.data, T, D, false, patches.data, T, K, dw.data, 1, 1, cam ? 1 : 0);
    kernels::sum_rows_accumulate(grad, db, T, D, cam != 0);
    check("dW", cam, dw, ref_dw);
    check("db", cam, db, ref_db);
    if (cam && (!lost_dw || !lost_db)) throw std::runtime_error("ineffective gradient overwrite control");
  }
  kernels::sum_rows_accumulate(dy, dpos, C, T * D, false);
  check("dPosition", -1, dpos, ref_dpos);
  check("position table", -1, pos, table);
  std::printf("[PASS] patch embedding cameras=%d pixels=F32/BF16 tokens=%d patch=%d width=%d, exact forward, dW/db accumulation and dPosition\n",
              C, T, K, D);
}

}  // namespace

void check_patch_checkpoint(const char* path);

int main(int argc, char** argv) {
  try {
    if (argc > 2) throw std::invalid_argument("usage: test_ascend_patch [model.safetensors]");
    run();
    if (argc == 2) check_patch_checkpoint(argv[1]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
