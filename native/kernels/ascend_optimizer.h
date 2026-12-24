// Interface between C++ and BiSheng. All tensor addresses are device pointers.
#pragma once

#include <acl/acl.h>
#include <cstdint>

namespace flashrt_train::ascend {

void launch_squares(aclrtStream stream, bool bf16, const void* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks);
void launch_sum(aclrtStream stream, const double* x, const int64_t* begin, const int64_t* end, double* out, int64_t tasks);
void launch_foreach(aclrtStream stream, bool bf16, void* param, const void* grad, void* m, void* v, int64_t n, float scale, float decay,
                    float lerp, float beta2, float one_minus_beta2, float bc2_sqrt, float eps, float step_size);

}  // namespace flashrt_train::ascend
