#include "kernels/kernels.h"

#include <stdexcept>

namespace flashrt_train::kernels {

// ModelWeights::refresh_shadows references this even for profiles without shadow copies.
void cast_ranges_f32_to_bf16(const float*, uint16_t*, const int64_t*, const int64_t*, int64_t) {
  throw std::runtime_error("BF16 shadow weights are not built for the standalone Ascend target");
}

}  // namespace flashrt_train::kernels
