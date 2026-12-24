// Layout, rounding and accumulation order at the image embedding boundary.
#include <bit>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

float rounded(DType dtype, float x) { return dtype == DType::F32 ? x : bf16_to_f32(f32_to_bf16(x)); }

struct Array {
  DeviceBuffer data;
  DTensor t;
  Array(DType type, const std::vector<int64_t>& shape) : data(numel(shape) * dtype_size(type)), t{data.data(), shape, type} {}
  void write(const std::vector<float>& values) {
    if (int64_t(values.size()) != t.numel()) throw std::runtime_error("bad upload size");
    if (t.dtype == DType::F32) return copy_host_to_device(t.data, values.data(), t.nbytes());
    std::vector<uint16_t> codes(values.size());
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = f32_to_bf16(values[i]);
    copy_host_to_device(t.data, codes.data(), t.nbytes());
  }
  void check(const char* op, const std::vector<float>& values) const {
    if (int64_t(values.size()) != t.numel()) throw std::runtime_error("bad readback size");
    std::vector<float> actual(values.size());
    if (t.dtype == DType::F32) {
      copy_device_to_host(actual.data(), t.data, t.nbytes());
    } else {
      std::vector<uint16_t> codes(values.size());
      copy_device_to_host(codes.data(), t.data, t.nbytes());
      for (size_t i = 0; i < codes.size(); ++i) actual[i] = bf16_to_f32(codes[i]);
    }
    for (size_t i = 0; i < values.size(); ++i) {
      const float ref = rounded(t.dtype, values[i]);
      if (std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(ref)) continue;
      std::fprintf(stderr, "%s %s[%zu] got %a expected %a\n", op, dtype_name(t.dtype), i, actual[i], ref);
      throw std::runtime_error("row kernel mismatch");
    }
  }
};

void reject(const char* op, auto call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(op);
}

void patches(DType from, DType to) {
  constexpr int frames = 4, size = 6, patch = 3, channels = 3;
  Array image(from, {2, 2, channels, size, size}), out(to, {frames, 4, 27});
  std::mt19937 rng(334);
  std::vector<float> pixels(image.t.numel()), expected;
  for (auto& x : pixels) x = (int(rng() % 65537) - 32768) * 0x1p-15f;
  pixels[0] = 1.f + 0x1p-8f;  // midpoint rounds down
  pixels[1] = 1.f + 3 * 0x1p-8f;  // midpoint rounds up
  for (int f = 0; f < frames; ++f)
    for (int y = 0; y < size; y += patch)
      for (int x = 0; x < size; x += patch)
        for (int c = 0; c < channels; ++c)
          for (int i = 0; i < patch; ++i)
            for (int j = 0; j < patch; ++j)
              expected.push_back(rounded(from, pixels[((f * channels + c) * size + y + i) * size + x + j]));
  if (rounded(to, expected[1]) == rounded(to, pixels[size * size])) throw std::runtime_error("ineffective channel-last control");
  image.write(pixels);
  kernels::im2col_patches(image.t, out.t, frames, channels, size, patch);
  out.check("patches", expected);
  reject("accepted partial patches", [&] { kernels::im2col_patches(image.t, out.t, frames, channels, size, 4); });
  reject("accepted wrong output", [&] { kernels::im2col_patches(image.t, {out.t.data, {frames, 4, 26}, to}, frames, channels, size, patch); });
  reject("accepted F16", [&] { kernels::im2col_patches({image.t.data, image.t.shape, DType::F16}, out.t, frames, channels, size, patch); });
  reject("accepted patch alias", [&] { kernels::im2col_patches(image.t, {image.t.data, out.t.shape, from}, frames, channels, size, patch); });
  image.check("pixels", pixels);
}

void broadcast(DType dt) {
  Array x(dt, {3, 2, 5}), table(dt, {2, 5}), y(dt, {3, 2, 5});
  std::vector<float> a(30), b(10), ref(30);
  for (int i = 0; i < 10; ++i) b[i] = (2 * i + 1) * 0x1p-8f;
  for (int i = 0; i < 30; ++i) {
    a[i] = 1.f - i * 0x1p-4f;
    ref[i] = a[i] + b[i % 10];
  }
  x.write(a);
  table.write(b);
  auto add = [&](const DTensor& bias, const DTensor& out) {
    if (dt == DType::BF16) kernels::add_broadcast_rows_bf16(x.t.as<uint16_t>(), bias.as<uint16_t>(), out.as<uint16_t>(), 3, 2, 5);
    else kernels::add_broadcast_rows_f32(x.t.as<float>(), bias.as<float>(), out.as<float>(), 3, 2, 5);
  };
  add(table.t, y.t);
  y.check("broadcast", ref);
  x.check("input", a);
  add(table.t, x.t);
  x.check("in-place broadcast", ref);
  table.check("table", b);
  reject("accepted table alias", [&] { add(y.t, y.t); });
  if (dt == DType::BF16) {
    auto* p = x.t.as<uint16_t>();
    reject("accepted oversized aliased vector", [&] { kernels::add_bf16(p, p, p, std::numeric_limits<int64_t>::max()); });
    x.check("rejected vector", ref);
  }
}

void sums(DType dt) {
  // In column 0 the two ones combine in chunk 1. A serial sum loses both.
  // Column 1 leaves 2^-8 after adding the old value, lost by an early BF16
  // store. Column 2 loses its ones in chunk 0. Chunks of 16 save both.
  constexpr int rows = 67, cols = 3;
  Array grad(dt, {rows, cols}), result(dt, {cols});
  std::vector<float> g(rows * cols), old{1, -1, 1};
  g[31 * cols] = 0x1p24f;
  g[32 * cols] = g[33 * cols] = 1;
  g[64 * cols] = -0x1p24f;
  g[66 * cols] = 4;
  g[1] = 1;
  g[32 * cols + 1] = 0x1p-8f;
  g[2] = 0x1p24f;
  g[16 * cols + 2] = g[17 * cols + 2] = 1;
  g[32 * cols + 2] = -0x1p24f;
  float serial = 0;
  for (int i = 0; i < rows; ++i) serial += g[i * cols];
  if (serial != 4) throw std::runtime_error("ineffective serial sum control");
  grad.write(g);
  result.write(old);
  kernels::sum_rows_accumulate(grad.t, result.t, rows, cols, false);
  result.check("sum", {6, 1 + 0x1p-8f, 0});
  result.write(old);
  kernels::sum_rows_accumulate(grad.t, result.t, rows, cols, true);
  result.check("accumulate", {7, 0x1p-8f, 1});
  reject("accepted overlapping sum", [&] { kernels::sum_rows_accumulate(grad.t, {grad.t.data, {cols}, dt}, rows, cols); });
  reject("accepted short gradient", [&] { kernels::sum_rows_accumulate(grad.t, result.t, rows + 1, cols); });
  grad.check("gradient", g);
}

}  // namespace

int main() {
  try {
    for (auto type : {DType::F32, DType::BF16}) {
      for (auto out : {DType::F32, DType::BF16}) patches(type, out);
      broadcast(type);
      sums(type);
    }
    std::puts("[PASS] F32/BF16 patches, position broadcast, ordered column sums and invalid inputs");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
