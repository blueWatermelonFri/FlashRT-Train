// Single-device, synchronous Ascend implementation of the supervised C ABI.
// Step owns the model schedule. FlatAdamW owns the optimizer arithmetic and state.
#include "api/flashrt_train.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

#include "core/ascend.h"
#include "core/optimizer.h"
#include "core/profile.h"
#include "kernels/kernels.h"
#include "models/pi05/flow_matching.h"
#include "models/pi05/step.h"

using namespace flashrt_train;
using namespace flashrt_train::pi05;

namespace {

thread_local char last_error[2048];

int fail(const char* op, const char* message) noexcept {
  std::snprintf(last_error, sizeof(last_error), "%s: %s", op, message);
  return 1;
}

template <class F>
int checked(const char* op, F body) noexcept {
  try {
    body();
    return 0;
  } catch (const std::exception& e) {
    return fail(op, e.what());
  } catch (...) {
    return fail(op, "unknown exception");
  }
}

void require(bool ok, const char* message) {
  if (!ok) throw std::invalid_argument(message);
}

void option(const char* value, const char* expected, const char* message) {
  require(!value || std::string_view(value) == expected, message);
}

void validate(const frt_trainer_config& c) {
  require(c.model_path && *c.model_path, "model_path is required");
  require(c.device == -1 || c.device == 0, "Ascend supports device 0 only");
  option(c.profile, "openpi_bf16", "Ascend requires openpi_bf16");
  option(c.objective, "flow_matching", "Ascend requires flow_matching");
  option(c.adamw, "foreach", "Ascend requires foreach AdamW");
  option(c.mlp_gate_up, "split", "Ascend requires split gate and up projections");
  option(c.key_pitch, "packed", "Ascend requires packed keys");
  option(c.attention_logits, "bf16", "Ascend requires bf16 attention logits");
  require(!c.gemm_algo && c.gemm_reference_width == -1 && !std::getenv("FRT_TRAIN_GEMM_ALGO") &&
              !std::getenv("FRT_TRAIN_GEMM_REFERENCE_WIDTH"),
          "cuBLAS algorithm selection is not built for Ascend");
  require(!c.soft_prompt_tokens && c.image_frames == 1, "Ascend requires a single frame and no soft prompt");
  require(c.mem_attention_every > 0 && c.mem_drop_after >= 0 && c.mem_drop_after <= arch::kVisionLayers, "invalid image history settings");
  require((!c.adapter || !*c.adapter) && (!c.frozen || !*c.frozen), "partial parameter training is not built for Ascend");
  require(c.cameras >= 1 && c.cameras <= arch::kCameras, "cameras must be 1 to 3");
  require(c.text_tokens > 0 && c.suffix_len > 0, "text_tokens and suffix_len must be positive");
  const auto limit = std::numeric_limits<int64_t>::max() / 4;
  require(c.text_tokens <= limit && c.suffix_len <= limit && c.text_bucket <= limit, "sequence length overflow");
  const auto joint = c.text_tokens + c.cameras * arch::kVisionTokens + c.suffix_len;
  require(joint <= limit / joint / arch::kHeads, "attention shape overflow");
  require(c.beta1 >= 0 && c.beta1 < 1 && c.beta2 >= 0 && c.beta2 < 1 && std::isfinite(c.eps) && c.eps >= 0 &&
              std::isfinite(c.weight_decay) && c.weight_decay >= 0 && std::isfinite(c.max_grad_norm),
          "invalid AdamW settings");
}

DType input_dtype(int code) {
  require(code == FRT_BF16 || code == FRT_F32, "actions and loss mask must be FRT_BF16 or FRT_F32");
  return code == FRT_BF16 ? DType::BF16 : DType::F32;
}

template <class Buffer>
using Allocations = std::map<void*, Buffer>;

template <class Buffer>
void allocate(Allocations<Buffer>& buffers, uint64_t size, void** out) {
  require(out, "output address is required");
  *out = nullptr;
  Buffer buffer(std::max<uint64_t>(size, 1));
  void* p = buffer.data();
  buffers.emplace(p, std::move(buffer));
  *out = p;
}

struct PinnedPool {
  std::mutex mutex;
  Allocations<PinnedBuffer> buffers;
};

PinnedPool& pinned() {
  // Construct the process runtime first so that it outlives the allocations.
  ascend::stream();
  static PinnedPool pool;
  return pool;
}

}  // namespace

struct frt_trainer {
  Config config;
  FlowMatchingObjective objective;
  ModelWeights weights;
  Blas blas;
  DeviceBuffer grads, sum;
  std::unique_ptr<FlatAdamW> optimizer;
  std::unique_ptr<Arena> arena;
  std::unique_ptr<Step> step;
  Allocations<DeviceBuffer> allocations;
  std::string unproduced;
  bool accumulate = false, has_sum = false;
  bool gradients_ready = false, needs_rebuild = false;

  explicit frt_trainer(const frt_trainer_config& c) {
    config.text_tokens = c.text_tokens;
    config.suffix_len = c.suffix_len;
    config.cameras = c.cameras;
    weights = ModelWeights::load(c.model_path, out_of_graph, param_dtype_fn(config.profile), 64, shadow_fn(config.profile));
    const auto& action = weights.get("model.action_out_proj.weight");
    require(action.shape.size() == 2 && action.shape[0] > 0 && action.shape[1] == arch::kExpertDim, "invalid action_out_proj shape");
    for (const auto& p : weights.params()) {
      require((p.dtype == DType::BF16 || p.dtype == DType::F32) && p.shape.size() <= 8, "invalid parameter dtype or rank");
    }
    grads = DeviceBuffer(weights.grad_total_bytes());
    zero_device(grads.data(), grads.nbytes());
    if (c.optimizer) {
      AdamWConfig opt;
      opt.beta1 = c.beta1;
      opt.beta2 = c.beta2;
      opt.eps = c.eps;
      opt.weight_decay = c.weight_decay;
      opt.max_grad_norm = c.max_grad_norm;
      optimizer = std::make_unique<FlatAdamW>(weights, opt);
    }
    size_t capacity = c.arena_bytes;
    if (!capacity) {
      const size_t margin = c.arena_margin_bytes ? c.arena_margin_bytes : size_t(1) << 30;
      const auto available = cuda_free_bytes();
      require(available > margin, "not enough free device memory for the activation arena");
      capacity = available - margin;
      // Leave room for CANN workspaces, device inputs and an optional
      // gradient sum. An explicit arena size or free-memory margin wins.
      if (!c.arena_margin_bytes) capacity = std::min(capacity, size_t(16) << 30);
    }
    arena = std::make_unique<Arena>(capacity);
    step = std::make_unique<Step>(weights, blas, *arena, config, objective);
    step->set_activation_budget(c.activation_budget);
    step->set_dynamic_text(c.dynamic_text != 0, c.text_bucket);
  }

  StepInputs inputs(const frt_step_inputs& in) const {
    const int64_t b = in.batch, t = config.text_tokens, s = config.suffix_len, a = weights.get("model.action_out_proj.weight").shape[0];
    const int64_t joint = t + s + config.cameras * arch::kVisionTokens;
    const auto limit = std::numeric_limits<int64_t>::max() / 4;
    require(b > 0 && b <= limit / joint / joint / arch::kHeads && b <= limit / s / a &&
                b <= limit / joint / arch::kVlmMlp && b <= limit / config.cameras / arch::kVisionTokens / arch::kVisionMlp,
            "invalid batch or tensor size overflow");
    require(in.lang_tokens && in.lang_masks && in.actions && in.noise && in.time, "tokens, masks, actions, noise and time are required");
    StepInputs result;
    result.batch = b;
    for (int i = 0; i < config.cameras; ++i) {
      require(in.images[i], "missing camera image");
      result.images[i] = {const_cast<void*>(in.images[i]), {b, 3, arch::kImage, arch::kImage}, DType::BF16};
    }
    result.lang_tokens = {const_cast<int64_t*>(in.lang_tokens), {b, t}, DType::I64};
    result.actions = {const_cast<void*>(in.actions), {b, s, a}, input_dtype(in.actions_dtype)};
    result.noise = {const_cast<float*>(in.noise), {b, s, a}, DType::F32};
    if (in.loss_mask) result.loss_mask = {const_cast<void*>(in.loss_mask), {b, s, a}, input_dtype(in.loss_mask_dtype)};
    result.lang_masks.assign(in.lang_masks, in.lang_masks + b * t);
    if (in.image_masks) result.image_masks.assign(in.image_masks, in.image_masks + b * config.cameras);
    result.time.assign(in.time, in.time + b);
    for (float value : result.time) require(std::isfinite(value), "nonfinite flow matching time");
    return result;
  }

  void require_usable() const {
    require(!needs_rebuild, "device or optimizer failure: recreate the trainer and restore a known checkpoint");
  }

  // prepare() can have asynchronous uploads in flight, including on an
  // exception. Never reuse the arena or staging until they have completed.
  void invalidate(bool updating) {
    gradients_ready = has_sum = false;
    unproduced.clear();
    needs_rebuild = updating;
    try {
      cuda_synchronize();
    } catch (const std::exception& e) {
      needs_rebuild = true;
      throw std::runtime_error(std::string("stream failed, recreate the trainer: ") + e.what());
    }
  }

  DeviceBuffer& gradients() {
    require_usable();
    require(gradients_ready, "a successful backward is required before using gradients");
    require(!accumulate || has_sum, "gradient accumulation needs a backward after zero_gradients");
    return accumulate ? sum : grads;
  }

  void add_gradients() {
    if (!has_sum) {
      copy_device_to_device(sum.data(), grads.data(), grads.nbytes());
    } else {
      for (const auto& p : weights.params()) {
        if (!p.in_graph) continue;
        DTensor a{static_cast<char*>(sum.data()) + p.grad_offset, p.shape, p.dtype};
        DTensor b{static_cast<char*>(grads.data()) + p.grad_offset, p.shape, p.dtype};
        if (p.dtype == DType::BF16) kernels::add_bf16(a.as<uint16_t>(), b.as<uint16_t>(), a.as<uint16_t>(), a.numel());
        else kernels::add_f32(a.as<float>(), b.as<float>(), a.as<float>(), a.numel());
      }
    }
    has_sum = true;
  }

  void run(const frt_step_inputs* in, frt_step_result* out, bool with_update, double lr) {
    require_usable();
    frt_step_result result{};
    const auto mark = arena->mark();
    try {
      require(in && out, "inputs and result are required");
      require(!with_update || !accumulate, "use forward_backward and optimizer_step with gradient accumulation");
      require(!with_update || !optimizer || (lr >= 0 && std::isfinite(lr)), "invalid learning rate");
      const auto batch = inputs(*in);
      StepState state;
      result.loss_mean = step->forward(batch, state).loss_mean;
      require(std::isfinite(result.loss_mean), "nonfinite flow matching loss");
      step->backward(batch, state, grads);
      unproduced.clear();
      for (const auto& name : step->unproduced_gradients()) unproduced += (unproduced.empty() ? "" : "\n") + name;
      if (accumulate) add_gradients();
      cuda_synchronize();
    } catch (...) {
      invalidate(false);
      arena->release(mark);
      throw;
    }
    arena->release(mark);
    gradients_ready = true;
    result.optimizer_steps = optimizer ? optimizer->steps() : 0;
    if (with_update && optimizer) update(lr, result);
    *out = result;
  }

  void update(double lr, frt_step_result& result) {
    require(optimizer != nullptr, "trainer has no optimizer");
    require(optimizer->steps() < std::numeric_limits<int64_t>::max(), "optimizer step overflow");
    auto& g = gradients();
    FlatAdamW::ClipResult clip;
    try {
      clip = optimizer->clip(g);
      require(std::isfinite(clip.total_norm) && std::isfinite(clip.coefficient), "nonfinite gradient norm or clip coefficient");
    } catch (...) {
      invalidate(false);
      throw;
    }
    // The step counter advances before the first range. A launch failure
    // can leave a mixture of old and new parameters and moments.
    try {
      optimizer->step(g, lr);
      cuda_synchronize();
    } catch (const std::exception& e) {
      invalidate(true);
      throw std::runtime_error(std::string("incomplete optimizer step, recreate the trainer: ") + e.what());
    } catch (...) {
      invalidate(true);
      throw;
    }
    // Preserve the loss in the split call and leave gradients available
    // for inspection or another update, just as in the other targets.
    result.grad_total_norm = clip.total_norm;
    result.clip_coefficient = clip.coefficient;
    result.optimizer_steps = optimizer->steps();
  }
};

namespace {

const ParamView* find(const frt_trainer* t, int64_t i) {
  if (!t || i < 0 || size_t(i) >= t->weights.params().size()) return nullptr;
  return &t->weights.params()[i];
}

const ParamView& param(const frt_trainer* t, int64_t i) {
  const auto* p = find(t, i);
  require(p, "trainer and valid parameter index required");
  t->require_usable();
  return *p;
}

void transfer(void* field, size_t size, uint64_t offset, uint64_t n, void* dst, const void* src) {
  require(field && (src || dst), "missing field or transfer buffer");
  require(offset <= size && n <= size - offset, "byte range outside parameter or state");
  if (!n) return;
  auto* ptr = static_cast<char*>(field) + offset;
  if (src) copy_bytes(ptr, src, n);
  else copy_bytes(dst, ptr, n);
}

void transfer_state(const frt_trainer* t, int64_t i, int which, uint64_t offset, uint64_t n, void* dst, const void* src) {
  const auto& p = param(t, i);
  require(t->optimizer && p.in_graph && (which == FRT_STATE_EXP_AVG || which == FRT_STATE_EXP_AVG_SQ), "no such optimizer state");
  transfer(t->optimizer->state_data(which, p, 0), t->optimizer->state_nbytes(p), offset, n, dst, src);
}

}  // namespace

extern "C" {

int frt_abi_version() { return FRT_TRAIN_ABI_VERSION; }
const char* frt_last_error() { return last_error; }

void frt_trainer_config_default(frt_trainer_config* c) {
  if (!c) return;
  *c = {};
  const Config config;
  const AdamWConfig adam;
  c->profile = "openpi_bf16";
  c->objective = "flow_matching";
  c->adamw = "foreach";
  c->text_tokens = config.text_tokens;
  c->suffix_len = config.suffix_len;
  c->cameras = config.cameras;
  c->image_frames = config.image_frames;
  c->mem_attention_every = config.mem_attention_every;
  c->mem_drop_after = config.mem_drop_after;
  c->beta1 = adam.beta1;
  c->beta2 = adam.beta2;
  c->eps = adam.eps;
  c->weight_decay = adam.weight_decay;
  c->max_grad_norm = adam.max_grad_norm;
  c->activation_budget = Step::kAutoBudget;
  c->optimizer = 1;
  c->device = -1;
  c->shard_optimizer = 1;
  c->gemm_reference_width = -1;
}

int frt_trainer_create(const frt_trainer_config* config, frt_trainer** out) {
  if (out) *out = nullptr;
  return checked(__func__, [&] {
    require(out && config, "config and out are required");
    validate(*config);
    auto t = std::make_unique<frt_trainer>(*config);
    cuda_synchronize();
    *out = t.release();
  });
}

void frt_trainer_destroy(frt_trainer* t) { delete t; }

int frt_trainer_set_stream(frt_trainer* t, void* stream) {
  if (!t) return fail(__func__, "trainer is required");
  return stream ? fail(__func__, "external streams are not built for Ascend") : 0;
}

int frt_trainer_step(frt_trainer* t, const frt_step_inputs* in, double lr, frt_step_result* out) {
  if (!t) return fail(__func__, "trainer is required");
  return checked(__func__, [&] { t->run(in, out, true, lr); });
}

int frt_trainer_forward_backward(frt_trainer* t, const frt_step_inputs* in, frt_step_result* out) {
  if (!t) return fail(__func__, "trainer is required");
  return checked(__func__, [&] { t->run(in, out, false, 0); });
}

int frt_trainer_optimizer_step(frt_trainer* t, double lr, frt_step_result* out) {
  return checked(__func__, [&] {
    require(t && out, "trainer and result are required");
    require(lr >= 0 && std::isfinite(lr), "invalid learning rate");
    t->update(lr, *out);
  });
}

int frt_trainer_set_gradient_accumulation(frt_trainer* t, int on) {
  return checked(__func__, [&] {
    require(t, "trainer is required");
    if (on && !t->sum.data()) t->sum = DeviceBuffer(t->grads.nbytes());
    if (!on) t->sum.reset();
    t->accumulate = on != 0;
    t->has_sum = false;
  });
}

int frt_trainer_zero_gradients(frt_trainer* t) {
  if (!t) return fail(__func__, "trainer is required");
  t->has_sum = false;
  return 0;
}

int frt_profile_enabled() { return profile::enabled(); }
void frt_profile_reset() { profile::reset(); }
void frt_profile_report(double per) {
  if (profile::enabled()) checked(__func__, [&] { profile::report(per > 0 ? per : 1); });
}
const char* frt_trainer_unproduced_gradients(frt_trainer* t) { return t ? t->unproduced.c_str() : ""; }
int64_t frt_trainer_param_count(const frt_trainer* t) { return t ? int64_t(t->weights.params().size()) : 0; }

int frt_trainer_param_info(const frt_trainer* t, int64_t i, frt_param_info* out) {
  return checked(__func__, [&] {
    require(out, "param info output is required");
    const auto& p = param(t, i);
    *out = {};
    out->name = p.name.c_str();
    out->dtype = p.dtype == DType::BF16 ? FRT_BF16 : FRT_F32;
    out->ndim = int(p.shape.size());
    std::copy(p.shape.begin(), p.shape.end(), out->shape);
    out->numel = numel(p.shape);
    out->data = t->weights.device_ptr(p);
    if (!p.in_graph) return;
    out->grad = static_cast<char*>(t->grads.data()) + p.grad_offset;
    if (t->optimizer) {
      out->state_dtype = out->dtype;
      out->exp_avg = t->optimizer->state_data(FRT_STATE_EXP_AVG, p, 0);
      out->exp_avg_sq = t->optimizer->state_data(FRT_STATE_EXP_AVG_SQ, p, 0);
    }
  });
}

int64_t frt_trainer_param_index(const frt_trainer* t, const char* name) {
  int64_t index = -1;
  checked(__func__, [&] {
    if (t && name && t->weights.contains(name)) index = &t->weights.get(name) - t->weights.params().data();
  });
  return index;
}

int frt_trainer_read_param(const frt_trainer* t, int64_t i, void* dst, size_t n) {
  return checked(__func__, [&] {
    const auto& p = param(t, i);
    require(dst && n == p.nbytes, "invalid parameter destination or size");
    copy_device_to_device(dst, t->weights.device_ptr(p), n);
  });
}

int frt_trainer_write_param(frt_trainer* t, int64_t i, const void* src, size_t n) {
  return checked(__func__, [&] {
    const auto& p = param(t, i);
    require(src && n == p.nbytes, "invalid parameter source or size");
    copy_device_to_device(t->weights.device_ptr(p), src, n);
  });
}

int frt_trainer_read_param_bytes(const frt_trainer* t, int64_t i, uint64_t offset, void* dst, uint64_t n) {
  return checked(__func__, [&] {
    const auto& p = param(t, i);
    transfer(t->weights.device_ptr(p), p.nbytes, offset, n, dst, nullptr);
  });
}

int frt_trainer_write_param_bytes(frt_trainer* t, int64_t i, uint64_t offset, const void* src, uint64_t n) {
  return checked(__func__, [&] {
    const auto& p = param(t, i);
    transfer(t->weights.device_ptr(p), p.nbytes, offset, n, nullptr, src);
  });
}

size_t frt_trainer_state_bytes(const frt_trainer* t, int64_t i, int which) {
  const auto* p = find(t, i);
  if (!p || !t->optimizer || (which != FRT_STATE_EXP_AVG && which != FRT_STATE_EXP_AVG_SQ)) return 0;
  return t->optimizer->state_nbytes(*p);
}

int frt_trainer_state_range(const frt_trainer* t, int64_t i, uint64_t* begin, uint64_t* end) {
  if (!find(t, i) || !begin || !end) return fail(__func__, "trainer, valid index, begin and end are required");
  *begin = 0;
  *end = frt_trainer_state_bytes(t, i, FRT_STATE_EXP_AVG);
  return 0;
}

int frt_trainer_read_state(const frt_trainer* t, int64_t i, int which, uint64_t offset, void* dst, uint64_t n) {
  return checked(__func__, [&] { transfer_state(t, i, which, offset, n, dst, nullptr); });
}

int frt_trainer_write_state(frt_trainer* t, int64_t i, int which, uint64_t offset, const void* src, uint64_t n) {
  return checked(__func__, [&] { transfer_state(t, i, which, offset, n, nullptr, src); });
}

int64_t frt_trainer_optimizer_steps(const frt_trainer* t) { return t && t->optimizer ? t->optimizer->steps() : 0; }
int frt_trainer_set_optimizer_steps(frt_trainer* t, int64_t steps) {
  if (!t || !t->optimizer || steps < 0) return fail(__func__, "optimizer and nonnegative steps required");
  if (t->needs_rebuild) return fail(__func__, "recreate the trainer before restoring optimizer steps");
  t->optimizer->set_steps(steps);
  return 0;
}

int frt_trainer_reset_optimizer_state(frt_trainer* t) {
  return checked(__func__, [&] {
    require(t && t->optimizer, "trainer has no optimizer");
    t->require_usable();
    t->optimizer->reset_state();
    cuda_synchronize();
  });
}

int frt_trainer_read_grad(const frt_trainer* t, int64_t i, void* dst, size_t n) {
  return checked(__func__, [&] {
    const auto& p = param(t, i);
    require(p.in_graph && dst && n == p.nbytes, "no gradient or invalid gradient destination or size");
    const DeviceBuffer& g = const_cast<frt_trainer*>(t)->gradients();
    copy_device_to_device(dst, static_cast<char*>(g.data()) + p.grad_offset, n);
  });
}

int64_t frt_trainer_prefix_len(const frt_trainer* t) { return t ? t->step->prefix_len() : 0; }
int frt_trainer_synchronize(frt_trainer* t) {
  if (!t) return fail(__func__, "trainer is required");
  return checked(__func__, [] { cuda_synchronize(); });
}

int frt_device_alloc(frt_trainer* t, uint64_t n, void** out) {
  if (!t) return fail(__func__, "trainer is required");
  return checked(__func__, [&] { allocate(t->allocations, n, out); });
}

int frt_device_free(frt_trainer* t, void* ptr) {
  return checked(__func__, [&] {
    require(t, "trainer is required");
    if (ptr) require(t->allocations.erase(ptr) != 0, "device allocation not owned by this trainer");
  });
}

int frt_host_alloc(uint64_t n, void** out) {
  return checked(__func__, [&] {
    require(out, "output address is required");
    auto& pool = pinned();
    std::lock_guard lock(pool.mutex);
    allocate(pool.buffers, n, out);
  });
}
int frt_host_free(void* ptr) {
  if (!ptr) return 0;
  return checked(__func__, [&] {
    auto& pool = pinned();
    std::lock_guard lock(pool.mutex);
    require(pool.buffers.erase(ptr) != 0, "unknown pinned allocation");
  });
}

int frt_device_memory(frt_trainer* t, uint64_t* available, uint64_t* total) {
  return checked(__func__, [&] {
    require(t && available && total, "trainer, free and total bytes required");
    size_t free_bytes = 0, total_bytes = 0;
    ascend::check(aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes), "aclrtGetMemInfo");
    *available = free_bytes;
    *total = total_bytes;
  });
}

int frt_trainer_arena(const frt_trainer* t, uint64_t* capacity, uint64_t* peak) {
  if (!t || !capacity || !peak) return fail(__func__, "trainer, capacity and peak required");
  *capacity = t->arena->capacity();
  *peak = t->arena->peak();
  return 0;
}

int frt_copy(frt_trainer* t, void* dst, const void* src, uint64_t n) {
  if (!t || !dst || !src) return fail(__func__, "trainer and both buffers are required");
  return checked(__func__, [&] { copy_bytes(dst, src, n); });
}
int frt_zero(frt_trainer* t, void* dst, uint64_t n) {
  if (!t || !dst) return fail(__func__, "trainer and destination are required");
  return checked(__func__, [&] { zero_device(dst, n); });
}

int frt_images_to_model(frt_trainer* t, const uint8_t* src, void* dst, int64_t batch, int64_t height, int64_t width) {
  if (!t) return fail(__func__, "trainer is required");
  return checked(__func__, [&] { kernels::images_u8_to_bf16(src, static_cast<uint16_t*>(dst), batch, height, width); });
}

size_t frt_comm_unique_id_size() { return 0; }
int frt_trainer_comm_world(const frt_trainer*) { return 1; }
int frt_trainer_comm_rank(const frt_trainer*) { return 0; }

// Hosts bind the complete ABI at load time. Keep unsupported calls visible
// and reject them before touching inputs or queuing work.
#define FRT_NOT_BUILT(name, ...) int name(__VA_ARGS__) { return fail(__func__, "not built for Ascend"); }
FRT_NOT_BUILT(frt_comm_unique_id, void*)
FRT_NOT_BUILT(frt_trainer_set_comm, frt_trainer*, int, int, const void*)
FRT_NOT_BUILT(frt_policy_prefix, frt_trainer*, const frt_policy_observation*)
FRT_NOT_BUILT(frt_policy_prefix_given, frt_trainer*, int64_t, const void*, const void*, int64_t, const void*, int64_t,
              const uint8_t*, const uint8_t*)
FRT_NOT_BUILT(frt_policy_velocity, frt_trainer*, const float*, const float*, float*)
FRT_NOT_BUILT(frt_policy_sample, frt_trainer*, const float*, int, const float*, const float*, float*, float*, float*)
FRT_NOT_BUILT(frt_policy_sample_schedule, frt_trainer*, const float*, int, const float*, const float*, const float*,
              const float*, const float*, float*, float*, float*)
int64_t frt_policy_feature_dim(const frt_trainer*) { fail(__func__, "not built for Ascend"); return 0; }
FRT_NOT_BUILT(frt_policy_prefix_features, frt_trainer*, float*)
FRT_NOT_BUILT(frt_policy_set_graph, frt_trainer*, int)
FRT_NOT_BUILT(frt_policy_release, frt_trainer*)
int64_t frt_policy_record_bytes(const frt_trainer*) { fail(__func__, "not built for Ascend"); return 0; }
FRT_NOT_BUILT(frt_policy_export_prefix, frt_trainer*, void*)
FRT_NOT_BUILT(frt_policy_import_prefix, frt_trainer*, int64_t, const void*)
FRT_NOT_BUILT(frt_policy_import_rows, frt_trainer*, int64_t, const void*, const int64_t*)
FRT_NOT_BUILT(frt_policy_forward, frt_trainer*, const frt_step_inputs*, float*)
FRT_NOT_BUILT(frt_policy_forward_kept, frt_trainer*, const float*, const float*, float*)
FRT_NOT_BUILT(frt_policy_backward, frt_trainer*, const float*, frt_step_result*)
FRT_NOT_BUILT(frt_gather_rows, frt_trainer*, void*, const void*, const int64_t*, int64_t, uint64_t)
FRT_NOT_BUILT(frt_scatter_rows, frt_trainer*, void*, const void*, const int64_t*, int64_t, uint64_t)
FRT_NOT_BUILT(frt_gather_rows_split, frt_trainer*, void*, const void*, const void*, int64_t, const int64_t*, int64_t, uint64_t)
FRT_NOT_BUILT(frt_flow_log_prob, frt_trainer*, const float*, const float*, const float*, const float*, const int64_t*,
              int64_t, int64_t, int64_t, float*, float*)
FRT_NOT_BUILT(frt_flow_ppo_backward, frt_trainer*, const float*, const float*, const float*, const float*, const float*,
              const float*, const float*, const int64_t*, int64_t, int64_t, int64_t, float, float, float*, float*)
FRT_NOT_BUILT(frt_value_head_create, frt_trainer*, int64_t, const int64_t*, int, const float*, double, double, double,
              double, double, frt_value_head**)
void frt_value_head_destroy(frt_value_head* head) { if (head) fail(__func__, "not built for Ascend"); }
FRT_NOT_BUILT(frt_value_head_values, frt_value_head*, const float*, const int64_t*, int64_t, float*)
FRT_NOT_BUILT(frt_value_head_backward, frt_value_head*, const float*, const float*, const float*, const float*,
              const int64_t*, int64_t, float, float, float, float*)
FRT_NOT_BUILT(frt_value_head_zero_gradients, frt_value_head*)
FRT_NOT_BUILT(frt_value_head_step, frt_value_head*, double, float*)
int64_t frt_value_head_tensors(const frt_value_head*) { fail(__func__, "not built for Ascend"); return 0; }
int64_t frt_value_head_tensor_floats(const frt_value_head*, int64_t) { fail(__func__, "not built for Ascend"); return 0; }
FRT_NOT_BUILT(frt_value_head_read, const frt_value_head*, int, int64_t, void*)
FRT_NOT_BUILT(frt_value_head_write, frt_value_head*, int, int64_t, const void*)
int64_t frt_value_head_steps(const frt_value_head*) { fail(__func__, "not built for Ascend"); return 0; }
FRT_NOT_BUILT(frt_value_head_set_steps, frt_value_head*, int64_t)
#undef FRT_NOT_BUILT

}  // extern "C"
