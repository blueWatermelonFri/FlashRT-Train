#pragma once

#include <acl/acl.h>
#include <cstdint>

namespace flashrt_train::ascend {

void launch_ada_apply(aclrtStream stream, const uint16_t* x, const float* inv, const void* modulation, bool f32, uint16_t* out,
                      uint16_t* gate, int64_t batch, int64_t len, int64_t dim);
void launch_ada_mod(aclrtStream stream, const uint16_t* x, const float* inv, const uint16_t* dy, const uint16_t* dgate,
                    void* dmod, bool f32, int64_t batch, int64_t len, int64_t dim);
void launch_rope(aclrtStream stream, const uint16_t* x, int64_t in_len, int64_t in_first, const uint16_t* cos, const uint16_t* sin,
                 uint16_t* y, int64_t out_len, int64_t out_first, int64_t batch, int64_t count, int64_t heads, int64_t dim, bool backward,
                 bool aligned);
void launch_gather(aclrtStream stream, const uint16_t* table, const int64_t* ids, uint16_t* out, int64_t n, int64_t dim);
void launch_embedding_grad(aclrtStream stream, const uint16_t* grad, const int64_t* ids, const int64_t* offsets, const int64_t* order,
                           uint16_t* table_grad, const int64_t* count, int64_t n, int64_t dim);

}  // namespace flashrt_train::ascend
