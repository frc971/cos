#pragma once

#include <mutex>

#include <frc/kinematics/struct/ChassisSpeedsStruct.h>
#include <networktables/NetworkTableInstance.h>
#include <networktables/StructTopic.h>

#include "lidar/l2_deskew_node.h"

namespace lidar {

// Drain queued odometry only when a scan arrives. The subscriber buffers
// samples between scans, including repeated speeds while driving straight.
class RobotVelocityReceiver {
 public:
  explicit RobotVelocityReceiver(nt::NetworkTableInstance instance);
  auto Read() -> std::vector<VelocitySample>;

 private:
  nt::NetworkTableInstance instance_;
  nt::StructSubscriber<frc::ChassisSpeeds> speeds_;
  std::mutex mutex_;
  std::vector<VelocitySample> history_;
};

}  // namespace lidar
