// Exact references for adaptive normalization, rotary embedding and grouped
// embedding updates. Check both modulation dtypes and every exposed layout.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "core/cuda_buffer.h"
#include "kernels/kernels.h"

using namespace flashrt_train;

namespace {
using Codes = std::vector<uint16_t>;
std::mt19937 rng(31);

template <typename T>
T encode(float x) {
  if constexpr (std::is_same_v<T, float>) return x;
  else return f32_to_bf16(x);
}

float read(float x) { return x; }
float read(uint16_t x) { return bf16_to_f32(x); }

template <typename T = uint16_t>
std::vector<T> samples(int64_t count, float scale) {
  std::normal_distribution<float> normal(0.f, scale);
  std::vector<T> values(count);
  for (auto& v : values) v = encode<T>(normal(rng));
  return values;
}

template <typename T>
struct Device {
  DeviceBuffer storage;
  T* ptr;
  explicit Device(const std::vector<T>& v) : storage(v.size() * sizeof(T)), ptr(static_cast<T*>(storage.data())) {
    copy_host_to_device(ptr, v.data(), storage.nbytes());
  }
  void check(const char* what, const std::vector<T>& ref) const {
    if (ref.size() * sizeof(T) != storage.nbytes()) throw std::runtime_error("wrong reference size");
    std::vector<T> got(ref.size());
    copy_device_to_host(got.data(), ptr, storage.nbytes());
    for (size_t i = 0; i < ref.size(); ++i) {
      if (!std::memcmp(&got[i], &ref[i], sizeof(T))) continue;
      std::fprintf(stderr, "%s[%zu] got %a expected %a\n", what, i, read(got[i]), read(ref[i]));
      throw std::runtime_error("transformer bit mismatch");
    }
  }
};

template <typename F>
void reject(F call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid operands accepted");
}

template <typename F>
float dot(int64_t dim, F term) {
  float sum = 0;
  for (int64_t first = 0; first < dim; first += kernels::kReduceChunk) {
    float part = 0;
    for (int64_t d = first; d < std::min(dim, first + kernels::kReduceChunk); ++d) part = term(d, part);
    sum += part;
  }
  return sum;
}

template <typename T>
void adaptive(int64_t dim) {
  constexpr int64_t batch = 2, len = 50, rows = batch * len;
  constexpr float eps = 1.e-6f;
  constexpr auto dtype = std::is_same_v<T, float> ? DType::F32 : DType::BF16;
  const int64_t n = rows * dim, channels = batch * dim;
  const auto x = samples(n, 3.f), dy = samples(n, .05f), dg = samples(channels, .2f);
  const auto mod = samples<T>(3 * channels, .4f);
  std::vector<T> dm(mod.size());
  Codes y(n), dx(n), gate(channels);
  std::vector<float> inv(rows);
  size_t early = 0;
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t b = r / len, start = b * 3 * dim;
    auto v = [&](int64_t d) { return read(x[r * dim + d]); };
    auto scale = [&](int64_t d) { return 1.f + read(mod[start + d]); };
    auto g = [&](int64_t d) { return read(dy[r * dim + d]) * scale(d); };
    const float ss = dot(dim, [&](int64_t d, float s) { return std::fma(v(d), v(d), s); });
    const float gx = dot(dim, [&](int64_t d, float s) { return std::fma(g(d), v(d), s); });
    const float a = inv[r] = 1.f / std::sqrt(ss / float(dim) + eps);
    const float coef = a * a * a / float(dim) * gx;
    for (int64_t d = 0; d < dim; ++d) {
      const int64_t i = r * dim + d;
      auto apply = [&](float z) { return f32_to_bf16(std::fma(z, scale(d), read(mod[start + dim + d]))); };
      y[i] = apply(v(d) * a);
      early += y[i] != apply(read(f32_to_bf16(v(d) * a)));
      dx[i] = f32_to_bf16(std::fma(a, g(d), -(coef * v(d))));
    }
  }
  if (!early) throw std::runtime_error("ineffective normalization control");
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t d = 0; d < dim; ++d) {
      const int64_t j = b * 3 * dim + d;
      float ds = 0, db = 0;
      for (int64_t r = b * len; r < (b + 1) * len; ++r) {
        const int64_t i = r * dim + d;
        ds = std::fma(read(dy[i]), read(x[i]) * inv[r], ds);
        db += read(dy[i]);
      }
      gate[b * dim + d] = f32_to_bf16(read(mod[j + 2 * dim]));
      dm[j] = encode<T>(ds);
      dm[j + dim] = encode<T>(db);
      dm[j + 2 * dim] = encode<T>(read(dg[b * dim + d]));
    }
  }
  Device input(x), grad(dy), dgate(dg);
  Device<T> params(mod), dparams(mod);
  Device<float> stats(inv);
  Device<uint16_t> out(x), gates(dg), from_inv(x), other_gate(dg), gx(dy);
  const DTensor m{params.ptr, {batch, 3 * dim}, dtype}, gm{dparams.ptr, m.shape, dtype};
  kernels::ada_rms_norm_bf16(input.ptr, m, out.ptr, gates.ptr, eps, batch, len, dim);
  kernels::ada_rms_norm_from_inv_bf16(input.ptr, stats.ptr, m, from_inv.ptr, other_gate.ptr, batch, len, dim);
  kernels::ada_rms_norm_backward_bf16(input.ptr, stats.ptr, m, grad.ptr, dgate.ptr, gx.ptr, gm, batch, len, dim);
  out.check("AdaRMSNorm", y);
  gates.check("gate", gate);
  from_inv.check("from inv", y);
  other_gate.check("gate from inv", gate);
  gx.check("dx", dx);
  dparams.check("dmod", dm);
  if constexpr (dtype == DType::BF16) {
    Device<uint16_t> dst(x), known(x), tmp(dg), g(dy), dmod(mod);
    kernels::ada_rms_norm_bf16(dst.ptr, params.ptr, dst.ptr, tmp.ptr, eps, batch, len, dim);
    dst.check("in-place AdaRMSNorm", y);
    tmp.check("pointer gate", gate);
    kernels::ada_rms_norm_from_inv_bf16(input.ptr, stats.ptr, params.ptr, known.ptr, tmp.ptr, batch, len, dim);
    known.check("pointer from inv", y);
    kernels::ada_rms_norm_backward_bf16(input.ptr, stats.ptr, params.ptr, g.ptr, dgate.ptr, g.ptr, dmod.ptr, batch, len, dim);
    g.check("in-place dx", dx);
    dmod.check("pointer dmod", dm);
  }
  DTensor bad = m;
  bad.shape = {batch, dim};
  reject([&] { kernels::ada_rms_norm_bf16(input.ptr, bad, out.ptr, gates.ptr, eps, batch, len, dim); });
  reject([&] { kernels::ada_rms_norm_from_inv_bf16(input.ptr, nullptr, m, out.ptr, gates.ptr, batch, len, dim); });
  reject([&] { kernels::ada_rms_norm_from_inv_bf16(input.ptr, stats.ptr, m, out.ptr, out.ptr, batch, len, dim); });
  bad = gm;
  bad.dtype = dtype == DType::F32 ? DType::BF16 : DType::F32;
  reject([&] { kernels::ada_rms_norm_backward_bf16(input.ptr, stats.ptr, m, grad.ptr, dgate.ptr, gx.ptr, bad, batch, len, dim); });
  dparams.check("dmod after rejection", dm);
  std::printf("[PASS] AdaRMSNorm %s dim=%lld output, gate, dx, dmod bitwise, early rounding differs at %zu\n", dtype_name(dtype), (long long)dim, early);
}

void rotary(int64_t heads, int64_t dim) {
  constexpr int64_t batch = 2, len = 29, first = 5, count = 17;
  const int64_t width = heads * dim, n = batch * len * width;
  const auto x = samples(n, .5f);
  // Use independent half tables so a backward that reads sin[d] in place
  // of sin[partner] fails even when the normal table repeats its halves.
  const auto cs = samples(batch * len * dim, .7f), sn = samples(batch * len * dim, .7f);
  const Codes before(n, f32_to_bf16(9.f));
  Codes y(n), dx(n), part = before, slice = before;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t token = i / width, d = i % dim, t = token * dim + d;
    const int64_t offset = d < dim / 2 ? dim / 2 : -dim / 2;
    const float direct = read(x[i]) * read(cs[t]), other = read(x[i + offset]);
    y[i] = f32_to_bf16(direct + (offset > 0 ? -other : other) * read(sn[t]));
    dx[i] = f32_to_bf16(direct + (offset > 0 ? other : -other) * read(sn[t + offset]));
    if (token % len >= first && token % len < first + count) {
      part[i] = dx[i];
      slice[i] = y[i];
    }
  }
  Device input(x), c(cs), s(sn), out(before), adj(before), selected(before);
  kernels::rope_bf16(input.ptr, c.ptr, s.ptr, out.ptr, batch, len, heads, dim);
  kernels::rope_backward_bf16(input.ptr, c.ptr, s.ptr, adj.ptr, batch, len, heads, dim);
  kernels::rope_backward_tokens_bf16(input.ptr, c.ptr, s.ptr, selected.ptr, batch, len, heads, dim, first, count);
  out.check("RoPE", y);
  adj.check("RoPE backward", dx);
  selected.check("RoPE tokens", part);
  reject([&] { kernels::rope_bf16(input.ptr, c.ptr, s.ptr, input.ptr, batch, len, heads, dim); });
  reject([&] { kernels::rope_backward_tokens_bf16(input.ptr, c.ptr, s.ptr, selected.ptr, batch, len, heads, dim, len, 1); });
  selected.check("RoPE tokens after rejection", part);

  const int64_t short_len = count + 2;
  Codes compact(batch * short_len * width, before[0]), compact_grad = compact;
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t src = (b * len + first) * width, dst = (b * short_len + 1) * width;
    std::copy_n(x.begin() + src, count * width, compact.begin() + dst);
    std::copy_n(dx.begin() + src, count * width, compact_grad.begin() + dst);
  }
  Device small(compact), rows(before), drows(Codes(compact.size(), before[0]));
  const bool fwd = kernels::rope_rows_bf16(small.ptr, short_len, 1, c.ptr, s.ptr, rows.ptr, len, first, batch, count, heads, dim);
  const bool bwd = kernels::rope_backward_rows_bf16(input.ptr, len, first, c.ptr, s.ptr, drows.ptr, short_len, 1, batch, count, heads, dim);
  if (fwd != (dim % 16 == 0) || fwd != bwd) throw std::runtime_error("wrong RoPE row dispatch");
  rows.check("RoPE rows", fwd ? slice : before);
  drows.check("RoPE backward rows", bwd ? compact_grad : Codes(compact.size(), before[0]));
  std::printf("[PASS] RoPE heads=%lld dim=%lld forward, transpose, token range, row dispatch and guards\n", (long long)heads, (long long)dim);
}

void embedding() {
  constexpr int64_t vocab = 7, dim = 2048, n = 8;
  const std::vector<int64_t> ids{3, 1, 3, 5, 3, 1, 1, 3}, unique{1, 3, 5}, offsets{0, 3, 7, 8}, order{1, 5, 6, 0, 2, 4, 7, 3};
  const auto values = samples(vocab * dim, .02f);
  Codes expected(n * dim);
  for (int64_t i = 0; i < n; ++i) std::copy_n(values.begin() + ids[i] * dim, dim, expected.begin() + i * dim);
  auto grad = samples(n * dim, .05f), table = samples(vocab * dim, .01f);
  // First group: FP32 accumulation would lose 2^-30. Second group:
  // 1 + 2^-8 + 2^-30 rounds to a BF16 tie only after the FP32 cast.
  table[dim] = table[3 * dim] = 0;
  grad[dim] = grad[0] = f32_to_bf16(1.f);
  grad[5 * dim] = grad[4 * dim] = f32_to_bf16(0x1p-30f);
  grad[6 * dim] = f32_to_bf16(-1.f);
  grad[2 * dim] = f32_to_bf16(0x1p-8f);
  grad[7 * dim] = 0;
  Device weights(values), out(grad), g(grad), dt(table);
  Device index(ids), u(unique), off(offsets), ord(order), count(std::vector<int64_t>{3});
  kernels::embedding_gather_bf16(weights.ptr, index.ptr, out.ptr, n, dim);
  out.check("gather", expected);
  for (int step = 0; step < 2; ++step) {
    for (int64_t id : unique) {
      for (int64_t d = 0; d < dim; ++d) {
        double sum = 0;
        for (int64_t i = 0; i < n; ++i)
          if (ids[i] == id) sum += read(grad[i * dim + d]);
        const int64_t e = id * dim + d;
        table[e] = f32_to_bf16(float(read(table[e]) + sum));
      }
    }
    if (!step && (read(table[dim]) != 0x1p-30f || read(table[3 * dim]) != 1.f)) throw std::runtime_error("embedding rounding control");
    kernels::embedding_backward_accumulate_bf16(g.ptr, u.ptr, off.ptr, ord.ptr, dt.ptr, count.ptr, n, dim);
    dt.check("embedding table gradient", table);
  }
  reject([&] { kernels::embedding_gather_bf16(weights.ptr, index.ptr, weights.ptr, n, dim); });
  reject([&] { kernels::embedding_backward_accumulate_bf16(g.ptr, u.ptr, off.ptr, ord.ptr, dt.ptr, nullptr, n, dim); });
  std::puts("[PASS] embedding gather, ordered FP64 accumulation twice, untouched rows and rounding controls");
}

}  // namespace

int main() {
  try {
    adaptive<float>(1024);
    adaptive<uint16_t>(1024);
    adaptive<float>(67);
    rotary(8, 256);
    rotary(1, 10);
    embedding();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
