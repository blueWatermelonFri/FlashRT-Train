#pragma once

#include <cstdint>

// No CUDA plan storage or fused optimizers in the single-device training build.
#define FRT_TRAIN_SPLIT_BF16_ONLY 1
#define FRT_TRAIN_NO_CUBLAS_PLANS 1
#define FRT_TRAIN_ADAMW_FOREACH_ONLY 1

namespace flashrt_train::target {

inline constexpr char kName[] = "ascend_950pr";
inline constexpr char kSoc[] = "Ascend950PR";
// Arithmetic: aclnnMatmul cubeMathType. Only the fp32 path accepts an override
// (FRT_TRAIN_ASCEND_FP32_MODE=0|4). Both must pass the same fp32 error bound.
inline constexpr int8_t kFp32Mode = 0;
inline constexpr int8_t kBf16Mode = 0;

}  // namespace flashrt_train::target
