#pragma once

#include <acl/acl.h>
#include <cstdint>

namespace flashrt_train::ascend {

void launch_images(aclrtStream stream, const uint8_t* src, uint16_t* dst, int64_t plane, int64_t count);

}  // namespace flashrt_train::ascend
