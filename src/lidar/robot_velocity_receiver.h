#pragma once

#include <mutex>

#include <wpi/math/kinematics/struct/ChassisVelocitiesStruct.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StructTopic.hpp>

#include "lidar/l2_deskew_node.h"

namespace lidar {

// Drain queued odometry only when a scan arrives. The subscriber buffers
// samples between scans, including repeated speeds while driving straight.
class RobotVelocityReceiver {
 public:
  explicit RobotVelocityReceiver(wpi::nt::NetworkTableInstance instance);
  auto Read() -> std::vector<VelocitySample>;

 private:
  wpi::nt::NetworkTableInstance instance_;
  wpi::nt::StructSubscriber<wpi::math::ChassisVelocities> speeds_;
  std::mutex mutex_;
  std::vector<VelocitySample> history_;
};

}  // namespace lidar
