cmake_minimum_required(VERSION 3.21)

# Run with -DGPU_ARCH=90 -DTORCH_PREFIX=/path/to/libtorch -DOUT=/new/path -P capture.cmake.
if(NOT DEFINED GPU_ARCH OR NOT GPU_ARCH MATCHES "^[0-9]+[a-z]?$")
    message(FATAL_ERROR "Set GPU_ARCH to the CUDA architecture of the GPU, such as 90 for H100.")
endif()
if(NOT DEFINED TORCH_PREFIX OR NOT IS_DIRECTORY "${TORCH_PREFIX}")
    message(FATAL_ERROR "Set TORCH_PREFIX to the CUDA LibTorch installation prefix.")
endif()
if(NOT DEFINED OUT OR OUT STREQUAL "")
    message(FATAL_ERROR "Set OUT to a new directory for capture artifacts.")
endif()
if(NOT DEFINED DEVICE)
    set(DEVICE 0)
endif()
if(NOT DEVICE MATCHES "^[0-9]+$")
    message(FATAL_ERROR "Set DEVICE to a CUDA device ordinal, or omit it for ordinal 0.")
endif()
get_filename_component(TORCH_PREFIX "${TORCH_PREFIX}" ABSOLUTE)
get_filename_component(OUT "${OUT}" ABSOLUTE)
if(EXISTS "${OUT}")
    message(FATAL_ERROR "Capture destination already exists: ${OUT}")
endif()

find_program(NCU NAMES ncu REQUIRED)
find_program(NVIDIA_SMI NAMES nvidia-smi REQUIRED)
find_program(GIT NAMES git REQUIRED)
find_program(LDD NAMES ldd)
set(ENV{LC_ALL} "C")
file(MAKE_DIRECTORY "${OUT}")
file(WRITE "${OUT}/INCOMPLETE" "The capture has not finished. Inspect the command logs.\n")

function(record filename)
    execute_process(
        COMMAND ${ARGN}
        WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
        RESULT_VARIABLE result
        OUTPUT_FILE "${OUT}/${filename}"
        ERROR_FILE "${OUT}/${filename}.stderr"
        TIMEOUT 900
    )
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "${filename} failed (${result}). See ${OUT}/${filename}.stderr and its accompanying output.")
    endif()
endfunction()

function(nonempty filename)
    if(NOT EXISTS "${OUT}/${filename}")
        message(FATAL_ERROR "Missing capture artifact: ${filename}")
    endif()
    file(SIZE "${OUT}/${filename}" bytes)
    if(bytes EQUAL 0)
        message(FATAL_ERROR "Empty capture artifact: ${filename}")
    endif()
endfunction()

function(require_rows filename expected)
    nonempty("${filename}")
    file(STRINGS "${OUT}/${filename}" rows REGEX "^(bf16|fp16),")
    list(LENGTH rows actual)
    if(NOT actual EQUAL expected)
        message(FATAL_ERROR "${filename}: expected ${expected} result rows, found ${actual}.")
    endif()
endfunction()

function(profile dtype rows width impl)
    set(name "${dtype}-r${rows}-w${width}-${impl}")
    message(STATUS "Profiling ${name}")
    record("${name}.ncu.log" "${NCU}"
        --config-file off
        --profile-from-start off
        --replay-mode application
        --cache-control none
        --clock-control none
        --section LaunchStats
        --section Occupancy
        --section MemoryWorkloadAnalysis
        --section SpeedOfLight_RooflineChart
        --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum
        --export "${OUT}/${name}.ncu-rep"
        "${BENCH}" profile --device "${DEVICE}" --dtype "${dtype}" --rows "${rows}" --width "${width}" --impl "${impl}"
    )
    nonempty("${name}.ncu-rep")
    record("${name}.ncu.csv" "${NCU}" --config-file off --import "${OUT}/${name}.ncu-rep"
        --page raw --csv --print-units base --print-kernel-base function)
    nonempty("${name}.ncu.csv")
    record("${name}.metrics.csv" "${build_dir}/ncu_metrics" "${OUT}/${name}.ncu.csv" "${impl}")
endfunction()

record("source-revision.txt" "${GIT}" rev-parse HEAD)
record("source-status.txt" "${GIT}" status --porcelain --untracked-files=no)
file(SIZE "${OUT}/source-status.txt" status_bytes)
if(NOT status_bytes EQUAL 0)
    message(FATAL_ERROR "Commit source changes before recording a benchmark run.")
endif()
set(build_dir "${OUT}/.build")
set(BENCH "${build_dir}/rmsnorm_bench")
record("configure.log" "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${build_dir}"
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=${GPU_ARCH}" "-DCMAKE_PREFIX_PATH=${TORCH_PREFIX}"
    "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=${build_dir}")
record("build.log" "${CMAKE_COMMAND}" --build "${build_dir}" --config Release --parallel)
record("device.txt" "${BENCH}" info --device "${DEVICE}")
file(READ "${OUT}/source-revision.txt" recorded_revision)
string(STRIP "${recorded_revision}" recorded_revision)
file(STRINGS "${OUT}/device.txt" binary_revision REGEX "^source_revision=")
if(NOT binary_revision STREQUAL "source_revision=${recorded_revision}")
    message(FATAL_ERROR "The benchmark was built from a different revision. Reconfigure and rebuild from this clean checkout.")
endif()
file(STRINGS "${OUT}/device.txt" compute_capability REGEX "^compute_capability=")
string(REGEX REPLACE "^compute_capability=([0-9]+)\\.([0-9]+)$" "\\1\\2" device_arch "${compute_capability}")
string(REGEX REPLACE "[a-z]$" "" compiled_arch "${GPU_ARCH}")
if(NOT device_arch STREQUAL compiled_arch)
    message(FATAL_ERROR "GPU_ARCH ${GPU_ARCH} does not match the selected device (${compute_capability}).")
endif()
file(SHA256 "${BENCH}" binary_sha)
file(WRITE "${OUT}/executable-sha256.txt" "${binary_sha}  rmsnorm_bench\n")
if(LDD)
    record("dynamic-libraries.txt" "${LDD}" "${BENCH}")
endif()
record("ncu-version.txt" "${NCU}" --version)
set(smi_args
    --query-gpu=index,pci.bus_id,name,driver_version,memory.total,pstate,clocks.current.sm,clocks.current.memory,power.limit
    --format=csv
)
record("gpu-before.csv" "${NVIDIA_SMI}" ${smi_args})

# Probe access to performance counters before spending time on the full sweep.
profile(bf16 1 4096 tiled)
record("correctness.csv" "${BENCH}" verify --device "${DEVICE}")
require_rows("correctness.csv" 114)
record("timings.csv" "${BENCH}" sweep --device "${DEVICE}")
require_rows("timings.csv" 840)

# Decode, batched decode, and prefill isolates. Each PyTorch report captures
# the full add + RMSNorm range, which can contain several CUDA kernels.
foreach(dtype IN ITEMS bf16 fp16)
    foreach(rows IN ITEMS 1 128 4096)
        if(rows EQUAL 4096)
            set(width 8192)
        else()
            set(width 4096)
        endif()
        foreach(impl IN ITEMS shared tiled pytorch)
            if(dtype STREQUAL "bf16" AND rows EQUAL 1 AND impl STREQUAL "tiled")
                continue()
            endif()
            profile("${dtype}" "${rows}" "${width}" "${impl}")
        endforeach()
    endforeach()
endforeach()

record("gpu-after.csv" "${NVIDIA_SMI}" ${smi_args})
record("source-revision-after.txt" "${GIT}" rev-parse HEAD)
record("source-status-after.txt" "${GIT}" status --porcelain --untracked-files=no)
file(READ "${OUT}/source-revision-after.txt" final_revision)
string(STRIP "${final_revision}" final_revision)
file(SIZE "${OUT}/source-status-after.txt" final_status_bytes)
file(SHA256 "${BENCH}" final_binary_sha)
if(NOT final_revision STREQUAL recorded_revision OR NOT final_status_bytes EQUAL 0
   OR NOT final_binary_sha STREQUAL binary_sha)
    message(FATAL_ERROR "The source or benchmark executable changed during capture.")
endif()
# Re-read the correctness grid and derive profile values from the raw Nsight exports
# before marking the capture complete.
record("summary.csv" "${build_dir}/sweep_report" --validate-in-progress "${OUT}")
file(WRITE "${OUT}/CAPTURED" "GPU timing, correctness, and 18 Nsight Compute reports collected.\n")
file(REMOVE "${OUT}/INCOMPLETE")
message(STATUS "Capture complete: ${OUT}")
