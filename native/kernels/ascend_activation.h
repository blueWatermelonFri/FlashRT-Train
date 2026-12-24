// Internal to the Ascend implementation and its device math checks.
#pragma once

#include <cstdint>

namespace flashrt_train::ascend {

// Like exp_f32 for softmax, expose the device transcendental to distinguish
// its approximation from errors in the activation's arithmetic or stores.
void tanh_f32(const float* x, float* out, int64_t n);

void launch_tanh(void* stream, const float* x, float* out, int64_t n);
void launch_scale(void* stream, const uint16_t* x, uint16_t* out, float scale, int64_t n);
void launch_gelu(void* stream, const uint16_t* x, const uint16_t* up, const uint16_t* grad, uint16_t* out, uint16_t* grad_up, int64_t n);
void launch_silu(void* stream, const float* x, const float* grad, float* out, int64_t n);
void launch_silu(void* stream, const uint16_t* x, const uint16_t* grad, uint16_t* out, int64_t n);
void launch_gated(void* stream, const uint16_t* x, const uint16_t* y, const uint16_t* gate, uint16_t* out, int64_t n, int64_t len, int64_t dim);
void launch_gated_backward(void* stream, const uint16_t* grad, const uint16_t* y, const uint16_t* gate, uint16_t* grad_y, uint16_t* grad_gate,
                           int64_t columns, int64_t len, int64_t dim);

}  // namespace flashrt_train::ascend
