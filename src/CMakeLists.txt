include_directories(SYSTEM
  ${PROJECT_SOURCE_DIR}/third_party/json/include
)

add_library(cos.logging_types INTERFACE)
add_library(cos::logging_types ALIAS cos.logging_types)
target_link_libraries(cos.logging_types INTERFACE
  wpiutil
  wpimath
  ntcore
  datalog
)

add_subdirectory(utils)
add_subdirectory(logging)
add_subdirectory(control_loop)
add_subdirectory(apriltag)
add_subdirectory(lidar)
add_subdirectory(camera)
add_subdirectory(gamepiece)
add_subdirectory(streamer)
add_subdirectory(pathing)
add_subdirectory(localization)
add_subdirectory(tools)
add_subdirectory(simulation)
add_subdirectory(tests)
add_subdirectory(main)
add_subdirectory(examples)
