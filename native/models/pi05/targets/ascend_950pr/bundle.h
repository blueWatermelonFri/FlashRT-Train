// Single-device flow matching. The split schedules retain each BF16 store.
// Matrix products use the same ACLNN entry points as the projection checks.
#pragma once

#include "models/pi05/profiles.h"

namespace flashrt_train::pi05::bundle {
inline constexpr Profile kCheckpointProfile = Profile::kOpenpiBf16;

// Arithmetic. Joint scores and the softmax result are stored in BF16.
// The position table is added in FP32 before the tower's BF16 cast.
inline constexpr bool kFusedGateUp = false;
inline constexpr bool kAlignedKeyPitch = false, kPaddedKeyExtent = false, kBackwardKeysPadded = false;
inline constexpr bool kFp32AttentionLogits = false, kRopePhaseF64 = false;
inline constexpr bool kGegluLogistic = false, kGatedResidualOneRounding = false;
inline constexpr bool kBiasAfterRounding = false, kActionInRounded = false;
inline constexpr bool kLayerNormTree = false, kRmsNormTree = false, kAdaNormTree = false;
inline constexpr bool kPatchEmbedBf16 = false, kTimePathOrdered = false, kActionTailOrdered = false;
inline constexpr bool kJointAttentionStated = false, kFusedVisionAttention = false, kFusedTemporalAttention = false;
inline constexpr int64_t kMlpChunkSamples = 8;

// Scheduling. The training step uses explicit intermediate buffers.
inline constexpr bool kNormBackwardResidual = false, kBiasFold = false, kSoftmaxBackwardProbsOut = false;
inline constexpr bool kGegluBackwardOnePass = false, kGeluBackwardOnePass = false, kKeptLogitsLast = false;
inline constexpr bool kJointStreamsHandOff = false, kStatedProbsFromRecompute = false, kJointRowsDirect = false;

// Shared headers also declare policy settings. There is no rollout schedule here.
inline constexpr bool kPolicyFused = false, kPolicyGraph = false, kPolicyPrefixGraph = false, kPolicyValidTextRows = false;
inline constexpr int64_t kPolicyRowMultiple = 1, kPolicyMlpChunkSamples = 8;
}  // namespace flashrt_train::pi05::bundle
