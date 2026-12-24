// Internal to the standalone, single-device Ascend checks.
#pragma once

#include <acl/acl.h>

#include <cstdint>
#include <string>

namespace flashrt_train::ascend {

void check(int status, const char* operation);
aclrtStream stream();
int8_t fp32_mode();

inline void finish(const char* op, int64_t n) {
  const auto name = std::string(op) + " count=" + std::to_string(n);
  check(aclrtGetLastError(ACL_RT_THREAD_LEVEL), name.c_str());
  check(aclrtSynchronizeStream(stream()), name.c_str());
}

}  // namespace flashrt_train::ascend
