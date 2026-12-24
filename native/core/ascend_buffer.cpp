#include "core/ascend_ops.h"
#include "targets/target.h"

#include <aclnnop/aclnn_copy.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace flashrt_train {
namespace ascend {

void check(int status, const char* operation) {
  if (status == 0) return;
  const char* detail = aclGetRecentErrMsg();
  throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(status) + ")" + (detail ? std::string(": ") + detail : ""));
}

namespace {
void cleanup(int status, const char* operation) noexcept {
  if (status != 0) std::fprintf(stderr, "%s failed during cleanup (%d)\n", operation, status);
}

// The trainer owns AscendCL on a single device for the process lifetime.
// Hosts must run it separately from other ACL owners.
struct Runtime {
  aclrtStream stream = nullptr;
  int8_t mode = target::kFp32Mode;

  Runtime() {
    if (const char* value = std::getenv("FRT_TRAIN_ASCEND_FP32_MODE")) {
      const std::string_view setting(value);
      if (setting == "0") mode = 0;
      else if (setting == "4") mode = 4;
      else throw std::invalid_argument("FRT_TRAIN_ASCEND_FP32_MODE must be 0 or 4");
    }
    check(aclInit(nullptr), "aclInit");
    bool selected = false;
    try {
      check(aclrtSetDevice(0), "aclrtSetDevice");
      selected = true;
      const char* soc = aclrtGetSocName();
      const std::string_view name(soc ? soc : "");
      if (name != target::kSoc && !name.starts_with(std::string(target::kSoc) + "_")) {
        throw std::runtime_error(std::string(target::kName) + " requires " + target::kSoc + ", got " + (soc ? soc : "unknown"));
      }
      check(aclrtCreateStream(&stream), "aclrtCreateStream");
      std::fprintf(stderr, "Training target=%s device=0 soc=%s fp32_mode=%d bf16_mode=%d\n", target::kName, soc, int(mode), int(target::kBf16Mode));
    } catch (...) {
      if (selected) cleanup(aclrtResetDevice(0), "aclrtResetDevice");
      cleanup(aclFinalize(), "aclFinalize");
      throw;
    }
  }

  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime() {
    cleanup(aclrtDestroyStream(stream), "aclrtDestroyStream");
    cleanup(aclrtResetDevice(0), "aclrtResetDevice");
    cleanup(aclFinalize(), "aclFinalize");
  }
};

Runtime& runtime() {
  static Runtime owner;
  return owner;
}
}  // namespace

aclrtStream stream() { return runtime().stream; }
int8_t fp32_mode() { return runtime().mode; }
}  // namespace ascend

DeviceBuffer::DeviceBuffer(size_t nbytes) : nbytes_(nbytes), device_(0) {
  ascend::stream();
  // Normal pages alone can run out on the second flat allocation even
  // with plenty of free HBM. Let CANN use huge pages for large buffers.
  if (nbytes) {
    const auto policy = nbytes >= (2u << 20) ? ACL_MEM_MALLOC_HUGE_FIRST : ACL_MEM_MALLOC_NORMAL_ONLY;
    const int status = aclrtMalloc(&ptr_, nbytes, policy);
    if (status) ascend::check(status, ("aclrtMalloc bytes=" + std::to_string(nbytes)).c_str());
  }
}
DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept { *this = std::move(other); }
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    ptr_ = std::exchange(other.ptr_, nullptr);
    nbytes_ = std::exchange(other.nbytes_, 0);
    device_ = std::exchange(other.device_, -1);
  }
  return *this;
}
DeviceBuffer::~DeviceBuffer() { reset(); }
void DeviceBuffer::reset() {
  if (ptr_) ascend::cleanup(aclrtFree(ptr_), "aclrtFree");
  ptr_ = nullptr;
  nbytes_ = 0;
  device_ = -1;
}

PinnedBuffer::PinnedBuffer(size_t nbytes) : nbytes_(nbytes) {
  ascend::stream();
  if (nbytes) ascend::check(aclrtMallocHost(&ptr_, nbytes), "aclrtMallocHost");
}
PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept { *this = std::move(other); }
PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    ptr_ = std::exchange(other.ptr_, nullptr);
    nbytes_ = std::exchange(other.nbytes_, 0);
  }
  return *this;
}
PinnedBuffer::~PinnedBuffer() { reset(); }
void PinnedBuffer::reset() {
  if (ptr_) ascend::cleanup(aclrtFreeHost(ptr_), "aclrtFreeHost");
  ptr_ = nullptr;
  nbytes_ = 0;
}

// Keep the existing loader and test entry points. Only a single stream is in use.
size_t cuda_free_bytes() {
  ascend::stream();
  size_t available = 0, total = 0;
  ascend::check(aclrtGetMemInfo(ACL_HBM_MEM, &available, &total), "aclrtGetMemInfo");
  return available;
}
void cuda_synchronize() { ascend::check(aclrtSynchronizeStream(ascend::stream()), "aclrtSynchronizeStream"); }
void zero_device(void* dst, size_t n) {
  if (n) ascend::check(aclrtMemset(dst, n, 0, n), "aclrtMemset");
}
void copy_host_to_device(void* dst, const void* src, size_t n) {
  if (n) ascend::check(aclrtMemcpy(dst, n, src, n, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
}
void copy_device_to_host(void* dst, const void* src, size_t n) {
  if (n) ascend::check(aclrtMemcpy(dst, n, src, n, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy D2H");
}

void copy_device_to_device(void* dst, const void* src, size_t n) {
  if (n) ascend::check(aclrtMemcpy(dst, n, src, n, ACL_MEMCPY_DEVICE_TO_DEVICE), "aclrtMemcpy D2D");
}

void copy_bytes(void* dst, const void* src, size_t n) {
  if (!n) return;
  if (!dst || !src) throw std::invalid_argument("copy_bytes: null operand");
  cuda_synchronize();
  // aclrtMemcpy infers the direction from the two addresses. The kind
  // parameter is reserved in CANN 9.2, and the copy itself has no stream.
  if (dst != src) ascend::check(aclrtMemcpy(dst, n, src, n, ACL_MEMCPY_DEVICE_TO_DEVICE), "aclrtMemcpy");
}

void copy_host_to_device_async(void* dst, const void* src, size_t n) {
  if (n) ascend::check(aclrtMemcpyAsync(dst, n, src, n, ACL_MEMCPY_HOST_TO_DEVICE, ascend::stream()), "aclrtMemcpyAsync H2D");
}
void copy_device_to_host_async(void* dst, const void* src, size_t n) {
  if (n) ascend::check(aclrtMemcpyAsync(dst, n, src, n, ACL_MEMCPY_DEVICE_TO_HOST, ascend::stream()), "aclrtMemcpyAsync D2H");
}

void copy_device_to_device_2d(void* dst, size_t dp, const void* src, size_t sp, size_t width, size_t rows) {
  if (!width || !rows) return;
  if (!dst || !src || width > dp || width > sp) throw std::invalid_argument("invalid device copy pitch or pointer");
  // CANN 9.2.2 rejects synchronous aclrtMemcpy2d with the device-to-device
  // direction. Byte views keep the pitches explicit and leave padding untouched.
  auto view = [&](const void* data, size_t pitch) {
    constexpr size_t limit = std::numeric_limits<int64_t>::max();
    if (pitch > limit || rows - 1 > (limit - width) / pitch) throw std::invalid_argument("device copy size overflow");
    const int64_t shape[] = {int64_t(rows), int64_t(width)}, stride[] = {int64_t(pitch), 1};
    const int64_t storage = int64_t((rows - 1) * pitch + width);
    ascend::Tensor tensor(aclCreateTensor(shape, 2, ACL_UINT8, stride, 0, ACL_FORMAT_ND, &storage, 1, const_cast<void*>(data)), aclDestroyTensor);
    if (!tensor) throw std::runtime_error("aclCreateTensor failed for pitched device copy");
    return tensor;
  };
  auto from = view(src, sp), to = view(dst, dp);
  uint64_t size = 0;
  aclOpExecutor* exec = nullptr;
  ascend::check(aclnnInplaceCopyGetWorkspaceSize(to.get(), from.get(), &size, &exec), "aclnnInplaceCopyGetWorkspaceSize");
  ascend::run(exec, size, aclnnInplaceCopy, "aclnnInplaceCopy");
}

}  // namespace flashrt_train
