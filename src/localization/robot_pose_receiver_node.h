#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <vector>

#include <frc/geometry/struct/Pose2dStruct.h>
#include <networktables/NetworkTableInstance.h>
#include <networktables/StructTopic.h>

#include "control_loop/node.h"

namespace localization {

// A pose sample and its NetworkTables timestamps, in microseconds.
class RobotPoseMessage final : public control_loop::IMessage {
 public:
  RobotPoseMessage(frc::Pose2d pose, std::int64_t local_us,
                   std::int64_t server_us, bool available)
      : pose(pose),
        local_us(local_us),
        server_us(server_us),
        available(available) {}

  auto GetType() -> const std::type_info& override {
    return typeid(RobotPoseMessage);
  }
  auto GetSize() -> size_t override { return sizeof(*this); }

  frc::Pose2d pose;
  std::int64_t local_us;
  std::int64_t server_us;
  bool available;
};

// Reads one pose topic from NetworkTables.
class RobotPoseReceiverNode final : public control_loop::INode {
 public:
  RobotPoseReceiverNode(nt::NetworkTableInstance instance,
                        std::string_view pose_topic,
                        std::string_view output_channel,
                        std::chrono::milliseconds period);

  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  [[nodiscard]] auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  [[nodiscard]] auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(
      const std::function<void(const control_loop::Context&)>& callback) override;

 private:
  std::vector<control_loop::MessageDescriptor> publications_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
  std::mutex mutex_;
  nt::StructSubscriber<frc::Pose2d> pose_;
};

}  // namespace localization
