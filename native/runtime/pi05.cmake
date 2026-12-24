# The framework-free runtime and one executable per model built from it (apps/train_<model>): they reach the engine
# through the C ABI of the shared library alone, like any other host.
find_package(Threads REQUIRED)
add_library(flashrt_train_runtime STATIC runtime/json.cpp runtime/batches.cpp runtime/state.cpp)
target_include_directories(flashrt_train_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flashrt_train_runtime PUBLIC flashrt_train Threads::Threads)
target_compile_options(flashrt_train_runtime PRIVATE -Wall -Wextra)
set_target_properties(flashrt_train_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_executable(train_pi05 ${CMAKE_CURRENT_SOURCE_DIR}/../apps/train_pi05/main.cpp)
target_link_libraries(train_pi05 PRIVATE flashrt_train_runtime)
target_compile_options(train_pi05 PRIVATE -Wall -Wextra)
