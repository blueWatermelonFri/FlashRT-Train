#include "kernels/ascend_images.h"

#include <limits>
#include <stdexcept>

#include "core/ascend.h"
#include "kernels/kernels.h"

namespace flashrt_train::kernels {

void images_u8_to_bf16(const uint8_t* src, uint16_t* dst, int64_t batch, int64_t height, int64_t width) {
  const auto limit = std::numeric_limits<int64_t>::max() / 2;
  if (!src || !dst || reinterpret_cast<uintptr_t>(dst) % alignof(uint16_t) || batch < 0 || height < 1 || width < 1 ||
      height > limit / 3 / width || batch > limit / 3 / height / width)
    throw std::invalid_argument("images_u8_to_bf16: invalid buffers or image shape");
  if (!batch) return;
  const auto plane = height * width, count = batch * 3 * plane;
  const auto a = reinterpret_cast<uintptr_t>(src), b = reinterpret_cast<uintptr_t>(dst);
  if (a <= b ? b - a < size_t(count) : a - b < size_t(count) * sizeof(uint16_t))
    throw std::invalid_argument("images_u8_to_bf16: overlapping input and output");
  ascend::launch_images(ascend::stream(), src, dst, plane, count);
  ascend::finish(__func__, count);
}

}  // namespace flashrt_train::kernels
