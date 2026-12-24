// Interleaved RGB bytes to planar normalized BF16, including every input code.
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {

void run(int batch, int h, int w) {
  const int plane = h * w, n = batch * 3 * plane;
  std::vector<uint8_t> pixels(n);
  std::vector<uint16_t> result(n + 2, 0x7fc1), ref = result;
  int changed_channel = 0, early_cast = 0;
  for (int i = 0; i < n; ++i) pixels[i] = uint8_t(i * 71 + (i / (3 * plane)) * 17);
  for (int i = 0; i < n; ++i) {
    const int b = i / (3 * plane), c = i % 3, p = (i / 3) % plane;
    const float x = float(pixels[i]) * (1.f / 255.f);
    const uint16_t code = f32_to_bf16(x * 2.f - 1.f);
    ref[1 + (b * 3 + c) * plane + p] = code;
    changed_channel += code != f32_to_bf16(float(pixels[i - c + (c + 1) % 3]) * (1.f / 255.f) * 2.f - 1.f);
    early_cast += code != f32_to_bf16(bf16_to_f32(f32_to_bf16(x)) * 2.f - 1.f);
  }
  if (!changed_channel || !early_cast) throw std::runtime_error("ineffective layout or rounding control");
  DeviceBuffer src(n), dst(result.size() * sizeof(uint16_t));
  copy_host_to_device(src.data(), pixels.data(), n);
  copy_host_to_device(dst.data(), result.data(), dst.nbytes());
  const auto* in = static_cast<const uint8_t*>(src.data());
  auto* out = static_cast<uint16_t*>(dst.data()) + 1;
  kernels::images_u8_to_bf16(in, out, batch, h, w);
  kernels::images_u8_to_bf16(in, out, 0, h, w);
  auto reject = [&](uint16_t* target, int64_t b, int64_t height, int64_t width) {
    try {
      kernels::images_u8_to_bf16(in, target, b, height, width);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("accepted invalid image shape or overlap");
  };
  reject(static_cast<uint16_t*>(src.data()), batch, h, w);
  reject(out, batch, 0, w);
  reject(out, -1, h, w);
  reject(out, batch, h, std::numeric_limits<int64_t>::max());
  copy_device_to_host(result.data(), dst.data(), dst.nbytes());
  for (size_t i = 0; i < result.size(); ++i) {
    if (result[i] == ref[i]) continue;
    std::fprintf(stderr, "pixel or guard[%zu] got %04x expected %04x\n", i, unsigned(result[i]), unsigned(ref[i]));
    throw std::runtime_error("image mapping mismatch");
  }
  std::printf("[PASS] NHWC %dx%dx%dx3 to NCHW BF16, %d values bitwise, channel and rounding controls %d/%d\n",
              batch, h, w, n, changed_channel, early_cast);
}

}  // namespace

int main() {
  try {
    run(2, 224, 224);
    run(3, 17, 7);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
}
