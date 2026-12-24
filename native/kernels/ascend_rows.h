// Host launch interfaces. Tensor pointers refer to packed device storage.
#pragma once

#include <acl/acl.h>
#include <cstdint>

namespace flashrt_train::ascend {

inline constexpr int kRowChunk = 32;

void launch_patches(aclrtStream stream, const void* x, bool bf16_in, void* y, bool bf16_out, int64_t n, int64_t channels, int64_t size, int64_t patch);
void launch_table(aclrtStream stream, bool bf16, const void* x, const void* table, void* out, int64_t n, int64_t width);
void launch_column_sum(aclrtStream stream, bool bf16, const void* x, void* out, int64_t rows, int64_t dim, bool accumulate);

void launch_stats(aclrtStream stream, const uint16_t* x, float* mean, float* inv, float eps, int64_t rows, int64_t dim,
                  const void* weight, bool f32, const uint16_t* bias, uint16_t* out);

void launch_norm(aclrtStream stream, const uint16_t* x, const float* mean, const float* inv, const void* weight, bool f32,
                 const uint16_t* bias, uint16_t* out, int64_t rows, int64_t dim);

void launch_norm_dw_db(aclrtStream stream, const uint16_t* x, const float* mean, const float* inv, const uint16_t* dy,
                       void* dw, bool f32, uint16_t* db, int64_t rows, int64_t dim, bool accumulate);

void launch_norm_dx(aclrtStream stream, const uint16_t* x, const float* mean, const float* inv, const void* weight, bool f32,
                    const uint16_t* dy, uint16_t* dx, int64_t rows, int64_t dim, const uint16_t* residual);

void launch_permute(aclrtStream stream, const uint16_t* x, uint16_t* out, int64_t n, int64_t outer, int64_t inner, int64_t width);
void launch_exp(aclrtStream stream, const float* x, float* out, int64_t n);
void launch_softmax(aclrtStream stream, const uint16_t* logits, const uint8_t* mask, const uint16_t* grad, uint16_t* out,
                    float scale, int64_t rows, int64_t heads, int64_t keys, int64_t pitch);

}  // namespace flashrt_train::ascend
