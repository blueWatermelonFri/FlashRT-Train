// Exercise the C ABI alone. Compare a continuous second step with a split
// forward/backward + optimizer step in a freshly restored trainer.
#include "api/flashrt_train.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t chunk = size_t(16) << 20;
using Trainer = std::unique_ptr<frt_trainer, decltype(&frt_trainer_destroy)>;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void call(int status) {
  if (status) throw std::runtime_error(frt_last_error());
}
void rejected(int status, const char* message) {
  check(status != 0 && std::strstr(frt_last_error(), message), message);
}

void controls() {
  check(frt_abi_version() == FRT_TRAIN_ABI_VERSION, "wrong ABI version");
  frt_trainer_config c;
  frt_trainer_config_default(&c);
  check(c.cameras == 3 && c.image_frames == 1 && c.text_tokens == 200 && c.suffix_len == 50 && c.optimizer &&
            !std::strcmp(c.profile, "openpi_bf16") && !std::strcmp(c.objective, "flow_matching") && !std::strcmp(c.adamw, "foreach"),
        "wrong trainer defaults");
  frt_trainer* t = nullptr;
  rejected(frt_trainer_create(&c, &t), "model_path");
  c.model_path = "missing.safetensors";
  auto reject = [&](auto field, auto value, const char* message) {
    auto other = c;
    other.*field = value;
    rejected(frt_trainer_create(&other, &t), message);
    check(!t, "failed create returned a trainer");
  };
  reject(&frt_trainer_config::device, 1, "device 0");
  reject(&frt_trainer_config::profile, "all_bf16", "openpi_bf16");
  reject(&frt_trainer_config::adamw, "fused_bf16", "foreach");
  reject(&frt_trainer_config::objective, "policy", "flow_matching");
  reject(&frt_trainer_config::attention_logits, "fp32", "bf16");
  reject(&frt_trainer_config::mlp_gate_up, "fused", "split");
  reject(&frt_trainer_config::key_pitch, "aligned", "packed");
  reject(&frt_trainer_config::cameras, 4, "cameras");
  reject(&frt_trainer_config::beta2, 1.0, "AdamW");
  rejected(frt_policy_release(nullptr), "not built");
  rejected(frt_trainer_set_comm(nullptr, 2, 0, nullptr), "not built");
  std::puts("[PASS] Ascend trainer ABI defaults and unsupported configurations");
}

Trainer create(const char* path, bool automatic) {
  frt_trainer_config config;
  frt_trainer_config_default(&config);
  config.model_path = path;
  constexpr size_t capacity = size_t(16) << 30;
  if (!automatic) config.arena_bytes = capacity;
  frt_trainer* t = nullptr;
  call(frt_trainer_create(&config, &t));
  Trainer handle(t, frt_trainer_destroy);
  check(frt_trainer_param_count(t) == 812 && frt_trainer_prefix_len(t) == 3 * 256 + 200, "unexpected checkpoint layout");
  check(frt_trainer_optimizer_steps(t) == 0 && frt_trainer_comm_world(t) == 1 && frt_trainer_comm_rank(t) == 0, "bad initial state");
  uint64_t actual, peak;
  call(frt_trainer_arena(t, &actual, &peak));
  check(actual == capacity && peak == 0, "unexpected initial activation arena");
  if (automatic) std::puts("[PASS] default activation arena capped at 16 GiB");
  return handle;
}

struct Batch {
  frt_trainer* t;
  frt_step_inputs in{};
  uint8_t masks[200]{}, cameras[3] = {1, 1, 0};
  float time;
  std::vector<void*> owned;

  template <class T>
  T* upload(const std::vector<T>& x) {
    void* p = nullptr;
    call(frt_device_alloc(t, x.size() * sizeof(T), &p));
    owned.push_back(p);
    call(frt_copy(t, p, x.data(), x.size() * sizeof(T)));
    return static_cast<T*>(p);
  }

  Batch(frt_trainer* trainer, bool second) : t(trainer), time(second ? 0.625f : 0.25f) {
    std::mt19937 rng(second ? 1187 : 743);
    // Small signed integers scaled by powers of two are exact BF16 values.
    auto sample = [&] { return std::bit_cast<uint32_t>((int(rng() % 257) - 128) / 128.f) >> 16; };
    in.batch = 1;
    in.time = &time;
    for (auto& image : in.images) {
      std::vector<uint8_t> pixels(3 * 224 * 224);
      for (auto& x : pixels) x = uint8_t(rng());
      auto* src = upload(pixels);
      void* dst = nullptr;
      call(frt_device_alloc(t, pixels.size() * 2, &dst));
      owned.push_back(dst);
      call(frt_images_to_model(t, src, dst, 1, 224, 224));
      image = dst;
    }
    std::vector<int64_t> tokens(200);
    for (int i = 0; i < 157; ++i) {
      tokens[i] = 1 + rng() % 97;  // repeated ids exercise the grouped embedding gradient
      masks[i] = 1;
    }
    in.lang_tokens = upload(tokens);
    in.lang_masks = masks;
    std::normal_distribution<float> normal;
    std::vector<float> noise(50 * 32);
    for (auto& x : noise) x = normal(rng);
    in.noise = upload(noise);
    if (second) {
      std::vector<float> actions(noise.size());
      std::vector<uint16_t> mask(noise.size());
      for (size_t i = 0; i < actions.size(); ++i) {
        actions[i] = normal(rng);
        mask[i] = i % 32 < 13 ? 0x3f80 : 0;  // 650 active, BF16 denominator 648
      }
      in.actions_dtype = FRT_F32;
      in.actions = upload(actions);
      in.loss_mask = upload(mask);
      in.loss_mask_dtype = FRT_BF16;
      in.image_masks = cameras;
    } else {
      std::vector<uint16_t> actions(noise.size());
      for (auto& x : actions) x = sample();
      in.actions_dtype = FRT_BF16;
      in.actions = upload(actions);
    }
  }
  ~Batch() {
    for (void* p : owned) frt_device_free(t, p);
  }
};

frt_param_info info(frt_trainer* t, int64_t index) {
  frt_param_info p;
  call(frt_trainer_param_info(t, index, &p));
  return p;
}
size_t bytes(const frt_param_info& p) { return p.numel * (p.dtype == FRT_F32 ? 4 : 2); }

// Checkpoint through a bounded device staging buffer. Both trainers already
// have the checkpoint's original out-of-graph parameters.
void restore(frt_trainer* src, frt_trainer* dst) {
  void* scratch = nullptr;
  call(frt_device_alloc(src, chunk, &scratch));
  size_t trained = 0, total = 0;
  for (int64_t i = 0; i < frt_trainer_param_count(src); ++i) {
    const auto p = info(src, i), q = info(dst, i);
    check(!std::strcmp(p.name, q.name) && p.dtype == q.dtype && p.numel == q.numel && !p.master && !q.master, "parameter mismatch");
    uint64_t lo = 0, hi = 0;
    call(frt_trainer_state_range(src, i, &lo, &hi));
    const size_t size = bytes(p);
    check(!lo && hi == (p.grad ? size : 0) && frt_trainer_state_bytes(src, i, FRT_STATE_EXP_AVG) == hi &&
              frt_trainer_state_bytes(src, i, FRT_STATE_EXP_AVG_SQ) == hi && !frt_trainer_state_bytes(src, i, FRT_STATE_MASTER),
          "bad optimizer state extent");
    if (!p.grad) {
      check(!p.exp_avg && !p.exp_avg_sq && !q.grad, "state for frozen parameter");
      continue;
    }
    check(p.exp_avg && p.exp_avg_sq && p.state_dtype == p.dtype && q.grad && q.exp_avg && q.exp_avg_sq, "missing foreach state");
    ++trained;
    total += size;
    for (size_t off = 0; off < size; off += chunk) {
      const auto n = std::min(chunk, size - off);
      call(frt_trainer_read_param_bytes(src, i, off, scratch, n));
      call(frt_trainer_write_param_bytes(dst, i, off, scratch, n));
      for (int which : {FRT_STATE_EXP_AVG, FRT_STATE_EXP_AVG_SQ}) {
        call(frt_trainer_read_state(src, i, which, off, scratch, n));
        call(frt_trainer_write_state(dst, i, which, off, scratch, n));
      }
    }
  }
  call(frt_device_free(src, scratch));
  check(trained == 805, "wrong trainable parameter count");
  call(frt_trainer_set_optimizer_steps(dst, frt_trainer_optimizer_steps(src)));
  std::printf("[PASS] restored %zu trainable tensors, %zu bytes each of parameters and two moments\n", trained, total);
}

void compare(frt_trainer* a, frt_trainer* b) {
  std::vector<unsigned char> left(chunk), right(chunk);
  size_t total = 0;
  for (int64_t i = 0; i < frt_trainer_param_count(a); ++i) {
    const auto p = info(a, i), q = info(b, i);
    auto same = [&](const char* field, void* x, void* y) {
      for (size_t off = 0; off < bytes(p); off += chunk) {
        const auto n = std::min(chunk, bytes(p) - off);
        call(frt_copy(a, left.data(), static_cast<char*>(x) + off, n));
        call(frt_copy(b, right.data(), static_cast<char*>(y) + off, n));
        if (std::memcmp(left.data(), right.data(), n)) {
          const auto at = std::mismatch(left.begin(), left.begin() + n, right.begin()).first - left.begin();
          throw std::runtime_error(std::string(p.name) + " " + field + " differs at byte " + std::to_string(off + at));
        }
        total += n;
      }
    };
    same("parameter", p.data, q.data);
    if (!p.grad) continue;
    same("gradient", p.grad, q.grad);
    same("exp_avg", p.exp_avg, q.exp_avg);
    same("exp_avg_sq", p.exp_avg_sq, q.exp_avg_sq);
  }
  std::printf("[PASS] %zu bytes bitwise equal across parameters, gradients and both moments\n", total);
}

void report(frt_trainer* t, const char* label, const frt_step_result& r, int64_t steps) {
  const char* missing = frt_trainer_unproduced_gradients(t);
  if (*missing) throw std::runtime_error(std::string("missing gradients: ") + missing);
  check(r.optimizer_steps == steps && frt_trainer_optimizer_steps(t) == steps && std::isfinite(r.loss_mean) && r.loss_mean > 0 &&
            std::isfinite(r.grad_total_norm) && r.grad_total_norm > 0 && r.clip_coefficient > 0 && r.clip_coefficient <= 1,
        "invalid step result");
  uint64_t capacity, peak;
  call(frt_trainer_arena(t, &capacity, &peak));
  check(peak > 0 && peak <= capacity, "invalid arena high-water mark");
  std::printf("[PASS] %s step=%lld loss=%.17g norm=%.9g clip=%.9g arena_peak=%llu\n", label, (long long)steps, r.loss_mean,
              r.grad_total_norm, r.clip_coefficient, (unsigned long long)peak);
  std::fflush(stdout);
}

void train(const char* path) {
  auto first = create(path, false);
  auto* a = first.get();
  Batch batch1(a, false), batch2(a, true);
  const auto index = frt_trainer_param_index(a, "model.action_out_proj.bias");
  const auto size = bytes(info(a, index));
  check(size == 32 * sizeof(float), "unexpected action dimensions");
  std::vector<float> initial(32), updated(32);
  frt_step_result r{}, split{}, sentinel{17., 3.f, 0.5f, 42};
  auto unchanged = [&] {
    check(sentinel.loss_mean == 17. && sentinel.grad_total_norm == 3.f && sentinel.clip_coefficient == 0.5f &&
              sentinel.optimizer_steps == 42, "failed call overwrote the result");
  };
  auto bad = batch1.in;
  bad.time = nullptr;
  rejected(frt_trainer_step(a, &bad, 1.e-5, &sentinel), "time");
  unchanged();
  rejected(frt_trainer_read_param_bytes(a, index, 1, initial.data(), size), "byte range");
  rejected(frt_trainer_read_state(a, index, FRT_STATE_MASTER, 0, &r, 1), "no such optimizer state");
  rejected(frt_trainer_set_optimizer_steps(a, -1), "nonnegative");
  check(!frt_trainer_optimizer_steps(a), "rejected call moved optimizer");
  call(frt_trainer_read_param_bytes(a, index, 0, initial.data(), size));
  call(frt_trainer_step(a, &batch1.in, 2.5e-5, &r));
  report(a, "continuous", r, 1);
  call(frt_trainer_read_param_bytes(a, index, 0, updated.data(), size));
  check(initial != updated, "action bias did not change");
  auto second = create(path, true);
  auto* b = second.get();
  restore(a, b);
  // Reject an invalid id after one real backward. Its old gradient must
  // never be mistaken for a new one, and a valid retry must still match.
  std::vector<int64_t> invalid(200);
  invalid[0] = -1;
  bad = batch2.in;
  bad.lang_tokens = batch2.upload(invalid);
  rejected(frt_trainer_forward_backward(a, &bad, &sentinel), "outside embedding vocabulary");
  unchanged();
  rejected(frt_trainer_optimizer_step(a, 1.25e-5, &sentinel), "successful backward");
  unchanged();
  rejected(frt_trainer_read_grad(a, index, batch2.upload(initial), size), "successful backward");
  check(frt_trainer_optimizer_steps(a) == 1, "invalid token or stale gradient moved optimizer");
  std::puts("[PASS] invalid token and stale gradients rejected, result and step count preserved");
  call(frt_trainer_step(a, &batch2.in, 1.25e-5, &r));
  report(a, "continuous", r, 2);
  call(frt_trainer_forward_backward(b, &batch2.in, &split));
  check(split.optimizer_steps == 1 && split.loss_mean == r.loss_mean, "resumed loss or step count differs");
  call(frt_trainer_optimizer_step(b, 1.25e-5, &split));
  report(b, "restored split", split, 2);
  check(split.loss_mean == r.loss_mean, "split optimizer step overwrote the loss");
  check(split.grad_total_norm == r.grad_total_norm && split.clip_coefficient == r.clip_coefficient, "resumed clip differs");
  compare(a, b);
  call(frt_trainer_reset_optimizer_state(b));
  check(!frt_trainer_optimizer_steps(b), "optimizer reset failed");
  for (int which : {FRT_STATE_EXP_AVG, FRT_STATE_EXP_AVG_SQ}) {
    call(frt_trainer_read_state(b, index, which, 0, updated.data(), size));
    check(updated == std::vector<float>(32), "moment reset failed");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) return 2;
  try {
    controls();
    if (argc == 2) train(argv[1]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
  return 0;
}
