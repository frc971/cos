add_subdirectory(abseil-cpp)
target_compile_options(absl_cord PRIVATE -Wno-maybe-uninitialized)
add_subdirectory(cpp-mjpeg-streamer)
add_subdirectory(json)
add_subdirectory(l2_lidar_sdk)

function(add_small_gicp)
  set(BUILD_SHARED_LIBS OFF)
  # Preserve the local OpenMP override when small_gicp initializes its cache.
  set(CMAKE_POLICY_DEFAULT_CMP0126 NEW)
  set(BUILD_WITH_OPENMP OFF)
  add_subdirectory(small_gicp EXCLUDE_FROM_ALL)
  target_include_directories(small_gicp SYSTEM PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/small_gicp/include>
  )
  target_compile_options(small_gicp PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wno-unknown-pragmas>
  )
endfunction()
add_small_gicp()

find_path(MCAP_LZ4_INCLUDE_DIR NAMES lz4frame.h REQUIRED)
find_path(MCAP_ZSTD_INCLUDE_DIR NAMES zstd.h REQUIRED)
find_library(MCAP_LZ4_LIBRARY NAMES lz4 REQUIRED)
find_library(MCAP_ZSTD_LIBRARY NAMES zstd REQUIRED)

add_library(mcap STATIC mcap_impl.cc)
add_library(mcap::mcap ALIAS mcap)
target_include_directories(mcap SYSTEM
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/mcap/cpp/mcap/include"
  PRIVATE "${MCAP_LZ4_INCLUDE_DIR}" "${MCAP_ZSTD_INCLUDE_DIR}"
)
target_link_libraries(mcap PRIVATE "${MCAP_LZ4_LIBRARY}" "${MCAP_ZSTD_LIBRARY}")
