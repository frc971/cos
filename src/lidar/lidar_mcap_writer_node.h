#pragma once

#include <initializer_list>
#include <memory>
#include <string_view>

#include "control_loop/node.h"

namespace lidar {

class LidarMcapWriterNode final : public control_loop::INode {
 public:
  LidarMcapWriterNode(std::string_view input_channel,
                     std::string_view output_path);
  LidarMcapWriterNode(std::initializer_list<std::string_view> input_channels,
                     std::string_view output_path,
                     std::string_view imu_channel = {});
  ~LidarMcapWriterNode() override;

  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  [[nodiscard]] auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  [[nodiscard]] auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(const std::function<void(const control_loop::Context&)>&
                            callback) override;

 private:
  struct Recording;

  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::unique_ptr<Recording> recording_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
};

}  // namespace lidar
