// Internal Ascend C SIMT arithmetic. Compile with --cce-ftz=false and
// -ffp-contract=off. Only explicit fmaf calls should contract.
#pragma once

#include "asc_simt.h"

namespace flashrt_train::ascend {
namespace {

constexpr int kBlock = 256;
uint32_t grid(int64_t blocks) { return uint32_t(blocks < 65535 ? blocks : 65535); }

constexpr uint64_t kHidden = uint64_t(1) << 52;
constexpr uint64_t kInf = uint64_t(2047) << 52;
constexpr uint64_t kNaN = kInf | (kHidden >> 1);
constexpr uint64_t kSign = uint64_t(1) << 63;

// Add binary64 encodings. Keep guard, round and sticky bits until the one
// ties-to-even rounding. Only the general range sum needs signed operands.
template <bool Signed>
__aicore__ inline uint64_t add64(uint64_t x, uint64_t y) {
  const bool swap = (x & ~kSign) < (y & ~kSign);
  const uint64_t a = swap ? y : x, b = swap ? x : y;
  const uint64_t sign = a & kSign;
  const uint64_t hi = a & ~kSign, lo = b & ~kSign;
  if (hi >= kInf) return hi > kInf || (lo == kInf && a != b) ? kNaN : a;
  if (!lo) return hi ? a : (a & b);
  int e = int(hi >> 52), f = int(lo >> 52);
  uint64_t u = ((hi & (kHidden - 1)) | (e ? kHidden : 0)) << 3;
  uint64_t v = ((lo & (kHidden - 1)) | (f ? kHidden : 0)) << 3;
  if (!e) e = 1;
  if (!f) f = 1;
  const int shift = e - f;
  if (shift > 54) return a;
  v = (v >> shift) | ((v & ((uint64_t(1) << shift) - 1)) != 0);
  if (Signed && ((a ^ b) & kSign)) {
    u -= v;
    if (!u) return 0;
    while (u < (kHidden << 3) && e > 1) {
      u <<= 1;
      --e;
    }
  } else {
    u += v;
    if (u >= (kHidden << 4)) {
      u = (u >> 1) | (u & 1);
      if (++e == 2047) return sign | kInf;
    }
  }
  const uint64_t rounded = (u + 3 + ((u >> 3) & 1)) >> 3;
  return sign | ((uint64_t(e - 1) << 52) + rounded);
}

// For a finite nonzero input return the unbiased exponent and put the
// leading one at bit 23, including for a subnormal.
__aicore__ inline int normalize32(uint32_t& m) {
  int e = int(m >> 23) - 127;
  m &= 0x7fffff;
  if (e != -127) {
    m |= 1u << 23;
    return e;
  }
  e = -126;
  while (m < (1u << 23)) {
    m <<= 1;
    --e;
  }
  return e;
}

__aicore__ inline uint32_t bits32(uint16_t x) { return uint32_t(x) << 16; }
__aicore__ inline uint32_t bits32(float x) { return __float_as_uint(x); }

template <typename T>
__aicore__ inline T store_value(float value) {
  if constexpr (sizeof(T) == 4) {
    return value;
  } else {
    const uint32_t u = __float_as_uint(value);
    if ((u & 0x7fffffff) > 0x7f800000) return uint16_t((u >> 16) | 0x40);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
  }
}

template <typename T>
__aicore__ inline float rounded(float x) {
  return __uint_as_float(bits32(store_value<T>(x)));
}

// The device sqrtf and / can be a code away from nearest, even for
// ordinary inputs. Recover the binary32 rounding before each dtype store.
__aicore__ inline float root32(float x) {
  uint32_t m = __float_as_uint(x);
  if (!m || m >= 0x7f800000) return sqrtf(x);
  const int e = normalize32(m);
  // Estimate in [1,2], then compare the exact radicand in significand
  // units to (q +/- 1/2)^2. Its integer value can never be a tie.
  const float scaled = __uint_as_float((uint32_t(126 + (e & 1)) << 23) + m);
  uint64_t q = __float_as_uint(sqrtf(scaled)) - 0x3f000000u;
  const uint64_t n = uint64_t(m) << (23 + (e & 1));
  while (n > q * q + q) ++q;
  while (n <= q * q - q) --q;
  return __uint_as_float((uint32_t(126 + ((e - (e & 1)) / 2)) << 23) + uint32_t(q));
}

__aicore__ inline float divide32(float a, float b) {
  const uint32_t x = __float_as_uint(a), y = __float_as_uint(b);
  const uint32_t sign = (x ^ y) & 0x80000000u;
  uint32_t m = x & 0x7fffffff, d = y & 0x7fffffff;
  if (!m || !d || m >= 0x7f800000 || d >= 0x7f800000) return a / b;
  int e = normalize32(m) - normalize32(d);
  if (m < d) {
    m <<= 1;
    --e;
  }
  if (e > 127) return __uint_as_float(sign | 0x7f800000u);
  if (e < -150) return __uint_as_float(sign);
  // A subnormal has a fixed unit of 2^-149. Round the quotient once
  // directly in those units, including the half-minimum case.
  const int shift = e < -126 ? e + 149 : 23;
  if (shift < 0) d <<= 1;
  const uint64_t n = uint64_t(m) << (shift < 0 ? 0 : shift);
  uint32_t q = uint32_t(n / d);
  const uint32_t twice = 2 * uint32_t(n - uint64_t(q) * d);
  if (twice > d || (twice == d && (q & 1))) ++q;
  const uint32_t base = e < -126 ? 0 : uint32_t(e + 126) << 23;
  return __uint_as_float(sign | (base + q));
}

__aicore__ inline float load_value(uint16_t x) { return __uint_as_float(bits32(x)); }
__aicore__ inline float load_value(float x) { return x; }

}  // namespace
}  // namespace flashrt_train::ascend
