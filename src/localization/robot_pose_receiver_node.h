#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <vector>

#include <wpi/math/geometry/struct/Pose2dStruct.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StructTopic.hpp>

#include "control_loop/node.h"

namespace localization {

// A pose sample and its NetworkTables timestamps, in microseconds.
class RobotPoseMessage final : public control_loop::IMessage {
 public:
  RobotPoseMessage(wpi::math::Pose2d pose, std::int64_t local_us,
                   std::int64_t server_us, bool available)
      : pose(pose),
        local_us(local_us),
        server_us(server_us),
        available(available) {}

  auto GetType() -> const std::type_info& override {
    return typeid(RobotPoseMessage);
  }
  auto GetSize() -> size_t override { return sizeof(*this); }

  wpi::math::Pose2d pose;
  std::int64_t local_us;
  std::int64_t server_us;
  bool available;
};

// Reads one pose topic from NetworkTables.
class RobotPoseReceiverNode final : public control_loop::INode {
 public:
  RobotPoseReceiverNode(wpi::nt::NetworkTableInstance instance,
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
  wpi::nt::StructSubscriber<wpi::math::Pose2d> pose_;
};

}  // namespace localization
