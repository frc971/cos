#pragma once

#include <optional>

#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/nt/DoubleArrayTopic.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StructTopic.hpp>
#include "control_loop/node.h"

namespace streamer {

class PositionEstimateRioStreamerNode final : public control_loop::INode {
 public:
  PositionEstimateRioStreamerNode(std::string_view input_path,
                                  std::string_view networktable_path);
  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  [[nodiscard]] auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  [[nodiscard]] auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(const std::function<void(const control_loop::Context&)>&
                            callback) override;
  void AddCameraTimestamp(std::string_view jpeg_channel);

 private:
  auto GetTimestamp(const control_loop::Context& context)
      -> std::optional<double>;

 private:
  std::string input_path_;
  std::string networktable_path_;
  wpi::nt::NetworkTableInstance instance_;
  wpi::nt::DoubleArrayPublisher position_estimate_publisher_;
  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
  std::vector<std::string> camera_timestamp_channels_;
};

}  // namespace streamer
