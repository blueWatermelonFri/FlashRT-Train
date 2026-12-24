// The M0 test loads the default openpi_bf16 profile. There is no training
// schedule on this target yet, so no attention, MLP or policy defaults.
#pragma once

#include "models/pi05/profiles.h"

namespace flashrt_train::pi05::bundle {
inline constexpr Profile kCheckpointProfile = Profile::kOpenpiBf16;
}  // namespace flashrt_train::pi05::bundle
