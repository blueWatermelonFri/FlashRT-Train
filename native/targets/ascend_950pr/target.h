#pragma once

#include <cstdint>

// Do not expose CUDA plan storage or training operations in this standalone build.
#define FRT_TRAIN_STANDALONE_OPS 1

namespace flashrt_train::target {

inline constexpr char kName[] = "ascend_950pr";
inline constexpr char kSoc[] = "Ascend950PR";
// Arithmetic: aclnnMatmul cubeMathType. Only the fp32 path accepts an override
// (FRT_TRAIN_ASCEND_FP32_MODE=0|4). Both must pass the same fp32 error bound.
inline constexpr int8_t kFp32Mode = 0;
inline constexpr int8_t kBf16Mode = 0;

}  // namespace flashrt_train::target
