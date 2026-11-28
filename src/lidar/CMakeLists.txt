add_library(cos.l2_lidar_node)
add_library(cos::l2_lidar_node ALIAS cos.l2_lidar_node)
target_sources(cos.l2_lidar_node
  PRIVATE
    l2_lidar_node.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      l2_lidar_node.h
)
target_link_libraries(cos.l2_lidar_node
  PUBLIC
    unilidar_sdk2
  PRIVATE
    absl::check
)

