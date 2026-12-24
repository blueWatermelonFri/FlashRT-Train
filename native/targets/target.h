// The target the engine is built for: a card class, one directory of native/targets/. The build selects it
// (-DFRT_TRAIN_TARGET, by default the target of CMAKE_CUDA_ARCHITECTURES) and defines FRT_TRAIN_TARGET_<NAME>.
#pragma once

#if (defined(FRT_TRAIN_TARGET_CUDA_SM80) + defined(FRT_TRAIN_TARGET_CUDA_SM90) + defined(FRT_TRAIN_TARGET_ASCEND_950PR)) > 1
#error "select exactly one training target"
#endif

#if defined(FRT_TRAIN_TARGET_CUDA_SM80)
#include "targets/cuda_sm80/target.h"
#elif defined(FRT_TRAIN_TARGET_CUDA_SM90)
#include "targets/cuda_sm90/target.h"
#elif defined(FRT_TRAIN_TARGET_ASCEND_950PR)
#include "targets/ascend_950pr/target.h"
#else
#error "no target selected: configure through native/CMakeLists.txt with -DFRT_TRAIN_TARGET=<a directory of native/targets/>"
#endif
