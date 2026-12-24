// One synthetic camera, the public checkpoint's patch embedding and the
// first spatial LayerNorm. Keep the GEMM bound separate from the bit checks.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/blas.h"
#include "core/safetensors.h"
#include "kernels/kernels.h"
#include "models/pi05/config.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

constexpr int P = arch::kPatch, S = arch::kImage, T = arch::kVisionTokens, D = arch::kVisionDim, K = 3 * P * P;

template <class T>
std::vector<T> load(const SafetensorsFile& file, const char* suffix, const std::vector<int64_t>& shape) {
  const std::string name = std::string("paligemma_with_expert.paligemma.model.vision_tower.vision_model.") + suffix;
  const auto* p = file.find("model." + name);
  if (!p) p = file.find(name);
  constexpr DType dtype = sizeof(T) == 4 ? DType::F32 : DType::BF16;
  if (!p || p->shape != shape || (p->dtype != DType::F32 && p->dtype != DType::BF16) ||
      param_dtype(Config{}.profile, p->name, p->dtype) != dtype)
    throw std::runtime_error("missing or incompatible SigLIP tensor " + name);
  std::vector<T> values(numel(shape));
  const auto* src = file.data(*p);
  for (auto& v : values) {
    float x;
    if (p->dtype == DType::F32) {
      std::memcpy(&x, src, sizeof(x));
      src += sizeof(x);
    } else {
      uint16_t code;
      std::memcpy(&code, src, sizeof(code));
      src += sizeof(code);
      x = bf16_to_f32(code);
    }
    if (!std::isfinite(x)) throw std::runtime_error("nonfinite SigLIP weight " + name);
    if constexpr (dtype == DType::BF16) v = f32_to_bf16(x);
    else v = x;
  }
  return values;
}

template <class T>
DeviceBuffer upload(const std::vector<T>& values) {
  DeviceBuffer buffer(values.size() * sizeof(T));
  copy_host_to_device(buffer.data(), values.data(), buffer.nbytes());
  return buffer;
}

template <class T>
std::vector<T> read(const DeviceBuffer& buffer) {
  std::vector<T> values(buffer.nbytes() / sizeof(T));
  copy_device_to_host(values.data(), buffer.data(), buffer.nbytes());
  return values;
}

template <class T>
void exact(const char* field, int i, T got, T expected) {
  const float value = sizeof(T) == 2 ? bf16_to_f32(got) : got;
  if (std::isfinite(value) && std::memcmp(&got, &expected, sizeof(T)) == 0) return;
  std::fprintf(stderr, "%s[%d] got %.10g expected %.10g\n", field, i, double(got), double(expected));
  throw std::runtime_error("SigLIP checkpoint bit mismatch");
}

// The chunks variant of LayerNorm. Both passes accumulate FP32 partials
// in element order, then combine the partials in chunk order.
float row_sum(const float* x, bool centered, float mean = 0.f) {
  float total = 0;
  for (int start = 0; start < D; start += kernels::kReduceChunk) {
    float part = 0;
    for (int d = start; d < std::min(D, start + int(kernels::kReduceChunk)); ++d) {
      const float v = x[d] - mean;
      part = centered ? std::fma(v, v, part) : part + v;
    }
    total += part;
  }
  return total;
}

}  // namespace

void check_patch_checkpoint(const char* path) {
  const SafetensorsFile file(path);
  const auto w = load<float>(file, "embeddings.patch_embedding.weight", {D, 3, P, P});
  const auto b = load<float>(file, "embeddings.patch_embedding.bias", {D});
  const auto pos = load<float>(file, "embeddings.position_embedding.weight", {T, D});
  const auto gamma = load<uint16_t>(file, "encoder.layers.0.layer_norm1.weight", {D});
  const auto beta = load<uint16_t>(file, "encoder.layers.0.layer_norm1.bias", {D});
  std::mt19937 rng(714);
  std::vector<float> pixels(3 * S * S), x(T * K);
  for (int i = 0; i < 3 * S * S; ++i) {
    const int c = i / (S * S), y = i / S % S, z = i % S;
    const int t = (y / P) * (S / P) + z / P, k = (c * P + y % P) * P + z % P;
    x[t * K + k] = pixels[i] = ((rng() & 255) * (1.f / 255)) * 2 - 1;
  }
  const auto image = upload(pixels), weight = upload(w), bias = upload(b), table = upload(pos);
  DeviceBuffer patches(image.nbytes()), embedded(table.nbytes());
  kernels::im2col_patches({image.data(), {1, 3, S, S}, DType::F32}, {patches.data(), {1, T, K}, DType::F32}, 1, 3, S, P);
  const auto packed = read<float>(patches);
  for (int i = 0; i < T * K; ++i) exact("patch", i, packed[i], x[i]);
  Blas blas;
  blas.linear(DType::F32, patches.data(), weight.data(), bias.data(), embedded.data(), T, K, D);
  const auto projected = read<float>(embedded);
  auto* y = static_cast<float*>(embedded.data());
  kernels::add_broadcast_rows_f32(y, static_cast<const float*>(table.data()), y, 1, T, D);
  const auto positioned = read<float>(embedded);
  bool rejected = false;
  double worst = 0;
  for (int i = 0; i < T * D; ++i) {
    const int d = i % D, t = i / D;
    double ref = b[d], terms = std::fabs(ref);
    for (int k = 0; k < K; ++k) {
      const double product = double(x[t * K + k]) * w[d * K + k];
      ref += product;
      terms += std::fabs(product);
    }
    // M0's FP32 accumulation bound, with one more add for position.
    const double bound = (K + 1) * 0x1p-24 * terms;
    const double pos_bound = (K + 2) * 0x1p-24 * (terms + std::fabs(pos[i]));
    const double err = std::fabs(projected[i] - ref), pos_err = std::fabs(positioned[i] - (ref + pos[i]));
    if (!(err <= bound && pos_err <= pos_bound)) {
      std::fprintf(stderr, "patch[%d,%d] errors %.9g %.9g bounds %.9g %.9g\n", t, d, err, pos_err, bound, pos_bound);
      throw std::runtime_error("SigLIP projection exceeded FP32 bound");
    }
    rejected |= std::fabs(projected[t * D + (d + 1) % D] - ref) > bound;
    worst = std::max({worst, bound ? err / bound : 0., pos_bound ? pos_err / pos_bound : 0.});
    exact("position add", i, positioned[i], projected[i] + pos[i]);
  }
  if (!rejected) throw std::runtime_error("accepted shifted patch projection");

  // Start the bitwise check at the actual FP32 sum on this device.
  const auto scale = upload(gamma), shift = upload(beta);
  DeviceBuffer hidden(T * D * sizeof(uint16_t)), out(hidden.nbytes()), mu(T * sizeof(float)), inv(mu.nbytes());
  auto* h = static_cast<uint16_t*>(hidden.data());
  kernels::cast_f32_to_bf16(y, h, T * D);
  kernels::layer_norm_rows_bf16(h, static_cast<const uint16_t*>(scale.data()), static_cast<const uint16_t*>(shift.data()),
                                static_cast<uint16_t*>(out.data()), static_cast<float*>(mu.data()), static_cast<float*>(inv.data()),
                                arch::kEps, T, D);
  const auto codes = read<uint16_t>(hidden), normalized = read<uint16_t>(out);
  const auto means = read<float>(mu), inverses = read<float>(inv);
  for (int t = 0; t < T; ++t) {
    float row[D];
    for (int d = 0; d < D; ++d) {
      const int i = t * D + d;
      exact("hidden", i, codes[i], f32_to_bf16(positioned[i]));
      row[d] = bf16_to_f32(codes[i]);
    }
    const float m = row_sum(row, false) / D;
    const float r = 1.f / std::sqrt(row_sum(row, true, m) / D + arch::kEps);
    exact("mean", t, means[t], m);
    exact("inv", t, inverses[t], r);
    for (int d = 0; d < D; ++d) {
      const float v = std::fma((row[d] - m) * r, bf16_to_f32(gamma[d]), bf16_to_f32(beta[d]));
      exact("LayerNorm", t * D + d, normalized[t * D + d], f32_to_bf16(v));
    }
  }
  std::printf("[PASS] SigLIP checkpoint, %d elements, max FP32 error/bound %.6g, shifted column rejected, BF16 and LayerNorm bitwise\n",
              T * D, worst);
}
