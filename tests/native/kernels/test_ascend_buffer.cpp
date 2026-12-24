// Exercise the C ABI's direction-independent copies and the step's staging stream.
#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

using namespace flashrt_train;

int main() try {
  constexpr int n = 1031;
  std::array<float, n> host{}, result{};
  for (int i = 0; i < n; ++i) host[i] = (i - 506) * 0.125f;
  constexpr size_t size = sizeof(host);
  PinnedBuffer source(size), dest(size);
  copy_bytes(source.data(), host.data(), size);
  PinnedBuffer moved(std::move(source));
  if (source.data() || source.nbytes() || moved.nbytes() != size) return 1;
  DeviceBuffer a(size), b(size);
  copy_host_to_device_async(a.data(), moved.data(), size);
  copy_device_to_host_async(dest.data(), a.data(), size);
  cuda_synchronize();
  if (std::memcmp(dest.data(), host.data(), size)) return 2;
  copy_bytes(b.data(), a.data(), size);
  zero_device(a.data(), size);
  copy_bytes(a.data(), host.data(), size);
  auto* x = static_cast<float*>(a.data());
  auto* y = static_cast<float*>(b.data());
  kernels::add_f32(x, y, y, n);
  kernels::add_f32(x, y, x, n);
  copy_bytes(result.data(), x, size);
  for (int i = 0; i < n; ++i)
    if (result[i] != 3 * host[i]) return 3;
  copy_bytes(nullptr, nullptr, 0);
  try {
    copy_bytes(nullptr, x, 1);
    return 4;
  } catch (const std::invalid_argument&) {
  }
  std::puts("Pinned staging, stream order, generic copies and in-place FP32 adds passed");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 5;
}
