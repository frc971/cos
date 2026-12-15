cmake_minimum_required(VERSION 3.23)
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)

# Use the source-built WPILib targets instead of the legacy COS SDK project hook.
project(cos CXX C CUDA)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

enable_testing()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)


set(CMAKE_BUILD_RPATH "$ORIGIN/../lib")
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(cmake/Clangd.cmake)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -g0")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -g0")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -Xcompiler=-g0")
add_compile_options($<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-psabi>)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 87)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

add_compile_options(-march=armv8-a+simd)

list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_SYSROOT}/opt/nvidia/vpi4")

find_package(CUDAToolkit REQUIRED)
find_package(JPEG REQUIRED)
find_package(OpenCV REQUIRED)
find_package(vpi REQUIRED)
find_package(libuvc REQUIRED)

add_subdirectory(third_party)

include(FetchContent)

function(add_wpilib)
    set(BUILD_SHARED_LIBS OFF)
    set(WPILIB_WITH_CSCORE OFF)
    set(WPILIB_WITH_FIELDS ON)
    set(WPILIB_WITH_SIMULATION_MODULES OFF)
    set(WPILIB_NO_WERROR ON)

    set(wpilib_version 2027.0.0-alpha-8)
    FetchContent_Declare(wpilib
        URL https://codeload.github.com/wpilibsuite/allwpilib/tar.gz/4817543253e343afcf2b630537e995d74d21db62
        URL_HASH SHA256=3311da8b3e5601729c1ce0f14916d6bccca0be68f0a7f8b59da8d4b66f1c7658
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(wpilib)
endfunction()

add_wpilib()

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(googletest)

FetchContent_Declare(
  ixwebsocket
  GIT_REPOSITORY https://github.com/machinezone/IXWebSocket.git
  GIT_TAG v12.0.1
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(ixwebsocket)
target_compile_options(ixwebsocket PRIVATE
    -Wno-array-bounds
)


include(cmake/DevOrin.cmake)
include(cmake/LidarOrin.cmake)
include(cmake/VisionBot.cmake)
include(cmake/SecondBot.cmake)
include(cmake/Tensorrt.cmake)

add_subdirectory(src)
