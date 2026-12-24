#pragma once

#include <span>

#include "lidar/l2_lidar_node.h"

namespace lidar {

struct VelocitySample {
  double stamp;              // Seconds on the local NT clock.
  Eigen::Vector2d velocity;  // Robot-relative m/s at the drivetrain origin.
};

// Returns points in robot axes at scan start. Without continuous velocity
// coverage, the entire scan falls back to rotation about the IMU origin.
auto Deskew(const L2LidarMessage& input,
            std::span<const VelocitySample> velocities = {})
    -> std::shared_ptr<L2LidarMessage>;

class L2DeskewNode final : public control_loop::INode {
 public:
  using VelocitySource = std::function<std::vector<VelocitySample>()>;
  L2DeskewNode(std::string_view input_channel, std::string_view output_channel,
               VelocitySource velocity_source = {});

  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(const std::function<void(const control_loop::Context&)>&
                            callback) override;

 private:
  VelocitySource velocity_source_;
  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
};

}  // namespace lidar
