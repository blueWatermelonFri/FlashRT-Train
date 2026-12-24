// Internal to the standalone, single-device Ascend checks.
#pragma once

#include <acl/acl.h>

#include <cstdint>

namespace flashrt_train::ascend {

void check(int status, const char* operation);
aclrtStream stream();
int8_t fp32_mode();

}  // namespace flashrt_train::ascend
