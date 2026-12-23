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
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
  PRIVATE
    wpiutil
    absl::check
    absl::log
)

add_library(cos.l2_aggregate_node)
add_library(cos::l2_aggregate_node ALIAS cos.l2_aggregate_node)
target_sources(cos.l2_aggregate_node
  PRIVATE
    l2_aggregate_node.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      l2_aggregate_node.h
)
target_link_libraries(cos.l2_aggregate_node
  PUBLIC
    small_gicp
    cos::control_loop
  PRIVATE
    cos::l2_lidar_node
)

add_library(cos.lidar_mcap_writer_node)
add_library(cos::lidar_mcap_writer_node ALIAS cos.lidar_mcap_writer_node)
target_sources(cos.lidar_mcap_writer_node
  PRIVATE
    lidar_mcap_writer_node.cc
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
      lidar_mcap_writer_node.h
)
target_link_libraries(cos.lidar_mcap_writer_node
  PRIVATE
    cos::l2_lidar_node
    absl::strings
    mcap::mcap
    nlohmann_json::nlohmann_json
)


add_library(cos.l2_deskew_node l2_deskew_node.cc)
add_library(cos::l2_deskew_node ALIAS cos.l2_deskew_node)
target_link_libraries(cos.l2_deskew_node PUBLIC cos::l2_lidar_node)

add_library(cos.robot_velocity_receiver robot_velocity_receiver.cc)
add_library(cos::robot_velocity_receiver ALIAS cos.robot_velocity_receiver)
target_link_libraries(cos.robot_velocity_receiver PUBLIC
  cos::l2_deskew_node ntcore wpimath
)
