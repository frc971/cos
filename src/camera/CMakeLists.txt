add_library(cos.uvc_camera_node)
add_library(cos::uvc_camera_node ALIAS cos.uvc_camera_node)
target_sources(cos.uvc_camera_node
  PRIVATE
    uvc_camera_config.cc
    uvc_camera_node.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      jpeg_buffer.h
      uvc_camera_config.h
      uvc_camera_node.h
)
target_link_libraries(cos.uvc_camera_node
  PUBLIC
    cos::logging_types
  PRIVATE
    uvc
    absl::log
    nlohmann_json::nlohmann_json
    wpilibc
    cos::rio_clock
)

include(${PROJECT_SOURCE_DIR}/cmake/JetsonMultimedia.cmake)

add_library(cos.nvjpeg_decode_node)
add_library(cos::nvjpeg_decode_node ALIAS cos.nvjpeg_decode_node)
target_sources(cos.nvjpeg_decode_node
  PRIVATE
    nvjpeg_decode_node.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      jpeg_buffer.h
      nvjpeg_decode_node.h
)
target_compile_options(cos.nvjpeg_decode_node PRIVATE
  $<$<CXX_COMPILER_ID:GNU>:-Wno-array-bounds>
)
target_link_libraries(cos.nvjpeg_decode_node
  PUBLIC
    cos::logging_types
    CUDA::cudart
    CUDA::nvjpeg
    cos::cuda_utils
    absl::log
  PRIVATE
    cos::timer
)

add_library(cos.nvjpeg_fd_decode_node)
add_library(cos::nvjpeg_fd_decode_node ALIAS cos.nvjpeg_fd_decode_node)
target_sources(cos.nvjpeg_fd_decode_node
  PRIVATE
    nvjpeg_fd_decode_node.cc
    safe_nvjpeg_decoder.c
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      jpeg_buffer.h
      nvjpeg_fd_decode_node.h
)
target_link_libraries(cos.nvjpeg_fd_decode_node
  PUBLIC
    cos::logging_types
    cos::jetson_mmjpeg
    absl::log
  PRIVATE
    cos::jetson_jpeg_headers
    cos::timer
)

add_library(cos.cpu_decode_node)
add_library(cos::cpu_decode_node ALIAS cos.cpu_decode_node)
target_sources(cos.cpu_decode_node
  PRIVATE
    cpu_decode_node.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      cpu_decode_node.h
      jpeg_buffer.h
)
target_link_libraries(cos.cpu_decode_node PUBLIC
  cos::logging_types
  JPEG::JPEG
  absl::log
)

add_library(cos.camera_config)
add_library(cos::camera_config ALIAS cos.camera_config)
target_sources(cos.camera_config
  PRIVATE
    camera_config.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      camera_config.h
)
target_link_libraries(cos.camera_config PUBLIC
  opencv_core
  wpimath
  cos::cv_geometry_utils
  absl::check
)
target_link_libraries(cos.camera_config PRIVATE
  nlohmann_json::nlohmann_json
)

add_library(cos.uvc_disk_camera_node)
add_library(cos::uvc_disk_camera_node ALIAS cos.uvc_disk_camera_node)
target_sources(cos.uvc_disk_camera_node
  PRIVATE
    uvc_disk_camera_node.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      jpeg_buffer.h
      uvc_disk_camera_node.h
)
target_link_libraries(cos.uvc_disk_camera_node
  PUBLIC
    cos::logging_types
  PRIVATE
    absl::log
    cos::control_loop
    cos::rio_clock
    cos::stop
    ntcore
)

add_library(cos.get_earliest_timestamp)
add_library(cos::get_earliest_timestamp ALIAS cos.get_earliest_timestamp)
target_sources(cos.get_earliest_timestamp
  PRIVATE
    get_earliest_timestamp.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      get_earliest_timestamp.h
)
