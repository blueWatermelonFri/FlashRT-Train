# This build covers standalone primitives and the checkpoint loader. Avoid
# a partial training library that a host could mistake for the full C ABI.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(FRT_TRAIN_BUILD_TESTS "Build the native tests and benchmarks" ON)
if(NOT FRT_TRAIN_BUILD_TESTS)
  message(FATAL_ERROR "ascend_950pr is an experimental test build. Set FRT_TRAIN_BUILD_TESTS=ON.")
endif()
set(FRT_TRAIN_CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN installation containing include/ and lib64/")
if(NOT FRT_TRAIN_CANN_ROOT)
  message(FATAL_ERROR "For ascend_950pr, source CANN's set_env.sh or set FRT_TRAIN_CANN_ROOT.")
endif()
message(STATUS "Target: ascend_950pr (standalone checks only), CANN: ${FRT_TRAIN_CANN_ROOT}")

foreach(header acl/acl.h aclnnop/aclnn_matmul.h aclnnop/aclnn_add.h aclnnop/aclnn_mm.h aclnnop/aclnn_cast.h
               aclnnop/aclnn_copy.h aclnnop/aclnn_mul.h aclnnop/aclnn_sub.h aclnnop/aclnn_div.h aclnnop/aclnn_clamp.h aclnnop/aclnn_reduce_sum.h)
  if(NOT EXISTS "${FRT_TRAIN_CANN_ROOT}/include/${header}")
    message(FATAL_ERROR "Missing ${header} under FRT_TRAIN_CANN_ROOT/include")
  endif()
endforeach()

# Compile the device translation units with BiSheng. Let its driver
# supply the Ascend C kernel registration and runtime link dependencies.
find_program(FRT_TRAIN_BISHENG bisheng HINTS "${FRT_TRAIN_CANN_ROOT}/bin" "${FRT_TRAIN_CANN_ROOT}/compiler/ccec_compiler/bin" REQUIRED)
set(simt "${CMAKE_CURRENT_BINARY_DIR}/libflashrt_train_simt${CMAKE_SHARED_LIBRARY_SUFFIX}")
add_custom_command(OUTPUT "${simt}"
  COMMAND "${FRT_TRAIN_BISHENG}" -shared -fPIC -O2 -std=c++17 --enable-simt --npu-arch=dav-3510
          --cce-ftz=false -ffp-contract=off "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ascend_optimizer.asc"
          "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ascend_rows.asc" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ascend_softmax.asc" -o "${simt}"
  DEPENDS kernels/ascend_math.h kernels/ascend_optimizer.asc kernels/ascend_optimizer.h kernels/ascend_rows.asc kernels/ascend_rows.h kernels/ascend_softmax.asc
  VERBATIM)
add_custom_target(ascend_simt DEPENDS "${simt}")

add_library(flashrt_train_ops STATIC
  core/tensor.cpp core/safetensors.cpp core/weights.cpp core/adapter.cpp core/optimizer.cpp
  core/ascend_buffer.cpp core/ascend_blas.cpp kernels/ascend_shadows.cpp
  kernels/ascend_training.cpp kernels/ascend_optimizer.cpp kernels/ascend_rows.cpp models/pi05/flow_matching.cpp)
add_dependencies(flashrt_train_ops ascend_simt)
target_link_libraries(flashrt_train_ops PRIVATE "${simt}")
target_include_directories(flashrt_train_ops PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(flashrt_train_ops SYSTEM PRIVATE "${FRT_TRAIN_CANN_ROOT}/include"
  "${FRT_TRAIN_CANN_ROOT}/include/aclnnop" "${FRT_TRAIN_CANN_ROOT}/include/aclnnop/level2")
target_compile_definitions(flashrt_train_ops PUBLIC FRT_TRAIN_TARGET_ASCEND_950PR=1)
target_compile_options(flashrt_train_ops PRIVATE -Wall -Wextra)

# CANN may split the operator and runtime entry points into additional libraries.
foreach(lib opapi opapi_nn opapi_math nnopbase ascendcl acl_rt)
  unset(cann_lib)
  find_library(cann_lib NAMES ${lib} PATHS "${FRT_TRAIN_CANN_ROOT}/lib64" NO_DEFAULT_PATH NO_CACHE)
  if(cann_lib)
    target_link_libraries(flashrt_train_ops PRIVATE "${cann_lib}")
  elseif(lib STREQUAL "opapi" OR lib STREQUAL "nnopbase" OR lib STREQUAL "ascendcl")
    message(FATAL_ERROR "Missing lib${lib} under FRT_TRAIN_CANN_ROOT/lib64")
  endif()
endforeach()

set(tests "${CMAKE_CURRENT_SOURCE_DIR}/../tests/native")
add_executable(test_weights_load "${tests}/pi05/test_m0_load.cpp")
enable_testing()
add_executable(test_reduction_order "${tests}/kernels/test_reduction_order.cpp")
add_test(NAME ascend_reduction_order COMMAND test_reduction_order)
set_tests_properties(ascend_reduction_order PROPERTIES RUN_SERIAL TRUE)
set(ascend_checks test_reduction_order)
foreach(check optimizer rows layer_norm softmax matmul)
  add_executable(test_ascend_${check} "${tests}/kernels/test_ascend_${check}.cpp")
  list(APPEND ascend_checks test_ascend_${check})
endforeach()
foreach(check linear action_head patch vision_attention)
  add_executable(test_ascend_${check} "${tests}/pi05/test_ascend_${check}.cpp")
  list(APPEND ascend_checks test_ascend_${check})
endforeach()
target_sources(test_ascend_patch PRIVATE "${tests}/pi05/ascend_patch_checkpoint.cpp")
foreach(test test_weights_load ${ascend_checks})
  if(NOT test STREQUAL "test_weights_load")
    target_compile_options(${test} PRIVATE -Wall -Wextra)
  endif()
  target_link_libraries(${test} PRIVATE flashrt_train_ops)
  set_target_properties(${test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests")
endforeach()
set(FRT_TRAIN_PI05_CHECKPOINT "" CACHE FILEPATH "Optional public pi05_base model.safetensors for M0 and the patch checks")
if(FRT_TRAIN_PI05_CHECKPOINT)
  if(NOT EXISTS "${FRT_TRAIN_PI05_CHECKPOINT}" OR IS_DIRECTORY "${FRT_TRAIN_PI05_CHECKPOINT}")
    message(FATAL_ERROR "FRT_TRAIN_PI05_CHECKPOINT must point to a model.safetensors file")
  endif()
  set(patch_args "${FRT_TRAIN_PI05_CHECKPOINT}")
else()
  message(STATUS "No FRT_TRAIN_PI05_CHECKPOINT: CTest will only run the synthetic checks")
endif()

# These checks use no FP32 products, so cubeMathType has no effect.
foreach(check optimizer rows layer_norm softmax vision_attention)
  add_test(NAME ascend_${check} COMMAND test_ascend_${check})
  set_tests_properties(ascend_${check} PROPERTIES RUN_SERIAL TRUE)
endforeach()
foreach(mode 0 4)
  add_test(NAME ascend_patch_${mode} COMMAND test_ascend_patch ${patch_args})
  set_tests_properties(ascend_patch_${mode} PROPERTIES ENVIRONMENT "FRT_TRAIN_ASCEND_FP32_MODE=${mode}" RUN_SERIAL TRUE)
  foreach(check linear matmul action_head)
    add_test(NAME ascend_${check}_${mode} COMMAND test_ascend_${check})
    set_tests_properties(ascend_${check}_${mode} PROPERTIES ENVIRONMENT "FRT_TRAIN_ASCEND_FP32_MODE=${mode}" RUN_SERIAL TRUE)
  endforeach()
  if(FRT_TRAIN_PI05_CHECKPOINT)
    add_test(NAME ascend_weights_${mode} COMMAND test_weights_load "${FRT_TRAIN_PI05_CHECKPOINT}")
    set_tests_properties(ascend_weights_${mode} PROPERTIES ENVIRONMENT "FRT_TRAIN_ASCEND_FP32_MODE=${mode}" RUN_SERIAL TRUE)
  endif()
endforeach()
