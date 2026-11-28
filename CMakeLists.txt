cmake_minimum_required(VERSION 3.21)
project(cuda_rmsnorm LANGUAGES CXX)

option(RMSNORM_ENABLE_CUDA "Build the CUDA/LibTorch benchmark" ON)
option(RMSNORM_TEST_GPU "Run CTest correctness checks on an NVIDIA GPU" OFF)
include(CTest)

if(RMSNORM_TEST_GPU AND NOT RMSNORM_ENABLE_CUDA)
    message(FATAL_ERROR "RMSNORM_TEST_GPU requires RMSNORM_ENABLE_CUDA")
endif()

if(RMSNORM_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(Torch REQUIRED)
    find_package(Git QUIET)

    set(build_revision "unknown")
    if(Git_FOUND)
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            RESULT_VARIABLE revision_result
            OUTPUT_VARIABLE git_revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(revision_result STREQUAL "0")
            set(build_revision "${git_revision}")
            execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                RESULT_VARIABLE status_result
                OUTPUT_VARIABLE git_status OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(NOT status_result STREQUAL "0" OR NOT git_status STREQUAL "")
                string(APPEND build_revision "-dirty")
            endif()
        endif()
    endif()

    add_executable(rmsnorm_bench benchmark.cpp rmsnorm.cu)
    target_compile_features(rmsnorm_bench PRIVATE cxx_std_20 cuda_std_17)
    target_link_libraries(rmsnorm_bench PRIVATE CUDA::cudart "${TORCH_LIBRARIES}")
    string(JOIN "," build_cuda_architectures ${CMAKE_CUDA_ARCHITECTURES})
    target_compile_definitions(rmsnorm_bench PRIVATE
        RMSNORM_BUILD_REVISION="${build_revision}"
        RMSNORM_CUDA_COMPILER="${CMAKE_CUDA_COMPILER_ID}-${CMAKE_CUDA_COMPILER_VERSION}"
        RMSNORM_CUDA_ARCHITECTURES="${build_cuda_architectures}")
    separate_arguments(TORCH_OPTIONS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    foreach(option IN LISTS TORCH_OPTIONS)
        target_compile_options(rmsnorm_bench PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${option}>")
    endforeach()
    target_compile_options(rmsnorm_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()

add_library(ncu_profile STATIC ncu_profile.cpp)
target_compile_features(ncu_profile PUBLIC cxx_std_20)
add_executable(ncu_metrics ncu_metrics.cpp)
target_link_libraries(ncu_metrics PRIVATE ncu_profile)
target_compile_features(ncu_metrics PRIVATE cxx_std_20)
add_executable(sweep_report sweep_report.cpp)
target_link_libraries(sweep_report PRIVATE ncu_profile)
target_compile_features(sweep_report PRIVATE cxx_std_20)

if(BUILD_TESTING)
    foreach(suite ncu sweep)
        add_test(NAME evidence_${suite}
            COMMAND "${CMAKE_COMMAND}"
                -DNCU=$<TARGET_FILE:ncu_metrics>
                -DREPORT=$<TARGET_FILE:sweep_report>
                -DSUITE=${suite}
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/test-evidence-${suite}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/evidence.cmake")
    endforeach()
    if(RMSNORM_TEST_GPU)
        add_test(NAME rmsnorm_gpu_correctness COMMAND rmsnorm_bench verify)
        set_tests_properties(rmsnorm_gpu_correctness PROPERTIES LABELS gpu TIMEOUT 180)
    endif()
endif()
