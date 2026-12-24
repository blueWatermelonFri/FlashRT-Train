#include "core/ascend.h"
#include "core/cuda_buffer.h"
#include "targets/target.h"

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

// The standalone tests own AscendCL for the process lifetime. A host that
// already owns an ACL context must not link this test-only runtime.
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
      std::fprintf(stderr, "M0 target=%s device=0 soc=%s fp32_mode=%d bf16_mode=%d\n", target::kName, soc, int(mode), int(target::kBf16Mode));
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
  if (nbytes) ascend::check(aclrtMalloc(&ptr_, nbytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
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

}  // namespace flashrt_train
