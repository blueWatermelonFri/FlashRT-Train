// The SIMT target has no double scalar. Widen to the binary64 encodings
// consumed by add64, and reproduce the FP32 rounding before a BF16 store.
#pragma once

#include "ascend_math.h"

namespace flashrt_train::ascend {
namespace {

template <typename T>
__aicore__ inline uint64_t wide64(T value) {
  const uint32_t bits = bits32(value);
  const uint64_t sign = uint64_t(bits >> 31) << 63;
  uint32_t m = bits & 0x7fffffffu;
  if (!m) return sign;
  if (m >= 0x7f800000u) return sign | (m == 0x7f800000u ? kInf : kNaN);
  const int e = normalize32(m);
  return sign | ((uint64_t(e + 1022) << 52) + (uint64_t(m) << 29));
}

__aicore__ inline float narrow32(uint64_t bits) {
  const uint32_t sign = uint32_t(bits >> 63) << 31;
  const uint64_t magnitude = bits & ~kSign;
  const int e = int(magnitude >> 52) - 1023;
  if (e > 127) return __uint_as_float(sign | (magnitude > kInf ? 0x7fc00000u : 0x7f800000u));
  if (e < -150) return __uint_as_float(sign);
  // Keep 24 bits for a normal result, or round directly in units of
  // 2^-149 for a subnormal. The leading bit increments the exponent.
  const uint64_t m = (magnitude & (kHidden - 1)) | kHidden;
  const int shift = e < -126 ? -97 - e : 29;
  const uint64_t half_ulp = uint64_t(1) << (shift - 1);
  const uint32_t rounded_m = uint32_t((m + half_ulp - 1 + ((m >> shift) & 1)) >> shift);
  const uint32_t base = e < -126 ? 0 : uint32_t(e + 126) << 23;
  return __uint_as_float(sign | (base + rounded_m));
}

}  // namespace
}  // namespace flashrt_train::ascend
