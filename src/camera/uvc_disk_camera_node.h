#pragma once

#include <chrono>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "camera/jpeg_buffer.h"
#include "control_loop/node.h"

namespace camera {

class UVCDiskCameraNode final : public control_loop::INode {
 public:
  // Subtract the earliest timestamp across the replay cameras from filenames.
  // With replay_start, schedule frames on the COS clock and stamp them on the
  // RIO clock.
  UVCDiskCameraNode(
      std::string_view log_path, std::string_view output_path, double offset,
      std::optional<std::chrono::nanoseconds> replay_start = std::nullopt);
  ~UVCDiskCameraNode() override;
  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  void Callback(const control_loop::Context& context);
  [[nodiscard]] auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  [[nodiscard]] auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(const std::function<void(const control_loop::Context&)>&
                            callback) override;

 private:
  std::vector<std::pair<std::filesystem::path, double>> file_paths_;
  std::jthread thread_;
  std::mutex mutex_;
  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
  std::string output_path_;
  std::unique_ptr<JpegBuffer> buffer_ = nullptr;
  bool playback_complete_ = false;
};
}  // namespace camera
