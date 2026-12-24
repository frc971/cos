#pragma once

#include <cstddef>
#include <cstdint>

#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/kinematics/ChassisVelocities.hpp>

#include "control_loop/message.h"

namespace pathing {

class PathingInputMessage final : public control_loop::IMessage {
 public:
  enum class Status : std::uint8_t { Unavailable, Available };

  auto GetType() -> const std::type_info& override {
    return typeid(PathingInputMessage);
  }
  auto GetSize() -> size_t override { return sizeof(*this); }
  Status status = Status::Unavailable;
  wpi::math::Pose2d pose;
  wpi::math::Pose2d goal;
  wpi::math::ChassisVelocities
      velocity;  // Robot-relative, captured on the roboRIO.
  std::int64_t velocity_local_us = 0;
  std::int64_t snapshot_local_us = 0;
  std::int64_t pose_local_us = 0;
  std::int64_t goal_local_us = 0;
  std::int64_t pose_server_us = 0;
  std::int64_t goal_server_us = 0;
};

}  // namespace pathing
