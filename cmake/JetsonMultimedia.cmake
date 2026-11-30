set(TEGRA_MMAPI_ROOT "" CACHE PATH "Path to the Jetson Multimedia API samples")
set(TEGRA_NVJPEG_HEADERS "" CACHE PATH "Path to NVIDIA's accelerated libjpeg headers")

function(resolve_tegra_sdk_path variable pattern)
  if(NOT ${variable})
    file(GLOB candidates "${CMAKE_SYSROOT}/usr/src/debug/${pattern}")
    list(LENGTH candidates candidate_count)
    if(NOT candidate_count EQUAL 1)
      message(FATAL_ERROR
        "Expected one SDK path matching ${pattern}, found ${candidate_count}. "
        "Set ${variable} to the appropriate SDK directory.")
    endif()
    get_filename_component(directory "${candidates}" DIRECTORY)
    set(${variable} "${directory}" PARENT_SCOPE)
  endif()
endfunction()

resolve_tegra_sdk_path(TEGRA_MMAPI_ROOT "tegra-mmapi-samples/*/include")
resolve_tegra_sdk_path(TEGRA_NVJPEG_HEADERS "gstreamer1.0-plugins-nvjpeg/*/nv_headers/jpeglib.h")

set(TEGRA_LIBJPEG_SHIM "${CMAKE_CURRENT_BINARY_DIR}/nvjpeg-headers/libjpeg-9f")
file(MAKE_DIRECTORY "${TEGRA_LIBJPEG_SHIM}")
foreach(header jpeglib.h jmorecfg.h jerror.h)
  configure_file(
    "${TEGRA_NVJPEG_HEADERS}/${header}"
    "${TEGRA_LIBJPEG_SHIM}/${header}"
    COPYONLY
  )
endforeach()
configure_file(
  "${PROJECT_SOURCE_DIR}/third_party/tegra-mmapi/libjpeg-9f/jconfig.h"
  "${TEGRA_LIBJPEG_SHIM}/jconfig.h"
  COPYONLY
)

find_package(Threads REQUIRED)
find_library(NVMM_JPEG_LIBRARY NAMES nvmm_jpeg REQUIRED)
find_library(NVBUF_SURFACE_LIBRARY NAMES nvbufsurface REQUIRED)
find_library(NVBUF_TRANSFORM_LIBRARY NAMES nvbufsurftransform REQUIRED)

add_library(cos.jetson_jpeg_headers INTERFACE)
add_library(cos::jetson_jpeg_headers ALIAS cos.jetson_jpeg_headers)
target_include_directories(cos.jetson_jpeg_headers INTERFACE
  "${CMAKE_CURRENT_BINARY_DIR}/nvjpeg-headers"
)
target_compile_definitions(cos.jetson_jpeg_headers INTERFACE TEGRA_ACCELERATE)

add_library(cos.jetson_mmjpeg STATIC)
add_library(cos::jetson_mmjpeg ALIAS cos.jetson_mmjpeg)
target_sources(cos.jetson_mmjpeg PRIVATE
  "${TEGRA_MMAPI_ROOT}/samples/common/classes/NvElement.cpp"
  "${TEGRA_MMAPI_ROOT}/samples/common/classes/NvElementProfiler.cpp"
  "${TEGRA_MMAPI_ROOT}/samples/common/classes/NvBufSurface.cpp"
  "${TEGRA_MMAPI_ROOT}/samples/common/classes/NvBuffer.cpp"
  "${TEGRA_MMAPI_ROOT}/samples/common/classes/NvLogging.cpp"
)
target_include_directories(cos.jetson_mmjpeg SYSTEM
  PUBLIC
    "${TEGRA_MMAPI_ROOT}/include"
)
target_compile_options(cos.jetson_mmjpeg PRIVATE -Wno-unused-parameter -Wno-extra)
target_link_libraries(cos.jetson_mmjpeg
  PUBLIC
    ${NVMM_JPEG_LIBRARY}
    ${NVBUF_SURFACE_LIBRARY}
    ${NVBUF_TRANSFORM_LIBRARY}
    CUDA::cuda_driver
    Threads::Threads
  PRIVATE
    cos::jetson_jpeg_headers
)
