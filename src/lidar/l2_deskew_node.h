#pragma once

#include "lidar/l2_lidar_node.h"

namespace lidar {

// Compensates rotation about the IMU origin and publishes in robot axes at
// scan start. Input must include the bracketing gyro samples from L2LidarNode.
class L2DeskewNode final : public control_loop::INode {
 public:
  L2DeskewNode(std::string_view input_channel, std::string_view output_channel);

  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(
      const std::function<void(const control_loop::Context&)>& callback) override;

 private:
  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
};

}  // namespace lidar
