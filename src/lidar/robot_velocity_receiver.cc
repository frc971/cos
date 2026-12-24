#include "lidar/robot_velocity_receiver.h"

#include <algorithm>

#include "control_loop/rio_velocity.h"

namespace lidar {

RobotVelocityReceiver::RobotVelocityReceiver(
    wpi::nt::NetworkTableInstance instance)
    : instance_(instance),
      speeds_(control_loop::SubscribeRioVelocity(instance, "/DriveState/Speeds",
                                                 {.pollStorage = 256,
                                                  .periodic = 0.01,
                                                  .sendAll = true,
                                                  .keepDuplicates = true})) {}

auto RobotVelocityReceiver::Read() -> std::vector<VelocitySample> {
  std::scoped_lock lock(mutex_);
  const auto updates = speeds_.ReadQueue();
  if (!instance_.IsConnected() || !instance_.GetServerTimeOffset() ||
      !speeds_.GetTopic().Exists()) {
    history_.clear();
    return {};
  }
  for (const auto& update : updates) {
    // NT converts the publisher's FPGA capture timestamp to local wpi::util::Now().
    const double stamp = update.time * 1e-9;
    const Eigen::Vector2d velocity{update.value.vx.value(),
                                   update.value.vy.value()};
    if (update.time <= 0 || !velocity.allFinite()) {
      history_.clear();
      continue;
    }
    if (!history_.empty() && stamp <= history_.back().stamp)
      history_.clear();
    history_.push_back({stamp, velocity});
  }
  if (!history_.empty()) {
    const double cutoff = history_.back().stamp - 1.0;
    std::erase_if(history_, [cutoff](const VelocitySample& sample) {
      return sample.stamp < cutoff;
    });
  }
  return history_;
}

}  // namespace lidar
