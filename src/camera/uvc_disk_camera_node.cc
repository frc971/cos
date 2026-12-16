#include "camera/uvc_disk_camera_node.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include "absl/log/log.h"
#include "utils/stop.h"

namespace camera {

UVCDiskCameraNode::UVCDiskCameraNode(
    std::string_view log_path, std::string_view output_path,
    double earliest_timestamp,
    std::chrono::steady_clock::time_point playback_start,
    std::optional<double> server_start)
    : publications_({control_loop::MessageDescriptor::Publication<JpegBuffer>(
          output_path)}),
      output_path_(output_path) {
  for (const auto& entry : std::filesystem::directory_iterator(log_path)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    std::string extension = entry.path().extension().string();
    std::ranges::transform(extension, extension.begin(),
                           [](unsigned char character) -> char {
                             return static_cast<char>(std::tolower(character));
                           });
    if (extension != ".jpg" && extension != ".jpeg") {
      continue;
    }
    try {
      std::size_t parsed_characters = 0;
      const std::string stem = entry.path().stem().string();
      const double timestamp = std::stod(stem, &parsed_characters);
      if (parsed_characters == stem.size() && std::isfinite(timestamp)) {
        file_paths_.emplace_back(entry.path(), timestamp);
      }
    } catch (const std::invalid_argument&) {
    } catch (const std::out_of_range&) {}
  }
  std::ranges::sort(file_paths_, {},
                    [](const auto& file) -> auto { return file.second; });

  thread_ = std::jthread([this, earliest_timestamp, playback_start, server_start](
                             const std::stop_token& stop_token) -> void {
    for (const auto& [path, recorded_timestamp] : file_paths_) {
      const std::chrono::duration<double> elapsed{
          recorded_timestamp - earliest_timestamp};
      while (!stop_token.stop_requested() &&
             std::chrono::steady_clock::now() - playback_start < elapsed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      if (stop_token.stop_requested()) {
        return;
      }
      std::ifstream file(path, std::ios::binary | std::ios::ate);
      if (!file) {
        LOG(WARNING) << "Failed to read file: " << path;
        continue;
      }
      const auto size = file.tellg();
      file.seekg(0);
      const double timestamp =
          server_start ? *server_start + elapsed.count() : recorded_timestamp;
      auto buffer = std::make_unique<JpegBuffer>(size, timestamp);
      file.read(reinterpret_cast<char*>(buffer->ptr), size);
      if (!file) {
        LOG(WARNING) << "Failed to read file: " << path;
        continue;
      }
      {
        std::scoped_lock<std::mutex> lock(mutex_);
        buffer_ = std::move(buffer);
      }
    }
    std::scoped_lock<std::mutex> lock(mutex_);
    playback_complete_ = true;
  });
}

UVCDiskCameraNode::~UVCDiskCameraNode() {
  thread_.request_stop();
  if (thread_.joinable()) {
    thread_.join();
  }
}

auto UVCDiskCameraNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    bool request_stop = false;
    {
      std::scoped_lock<std::mutex> lock(mutex_);
      if (buffer_ == nullptr) {
        context->include_in_perfomance_metrics = false;
        context->SetMessage(output_path_, nullptr);
        request_stop = playback_complete_;
      } else {
        context->SetMessage(output_path_, std::move(buffer_));
      }
    }
    for (const auto& callback : callbacks_) {
      callback(context);
    }
    if (request_stop) {
      stop::RequestStop();
    }
  };
}

[[nodiscard]] auto UVCDiskCameraNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}
[[nodiscard]] auto UVCDiskCameraNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}
void UVCDiskCameraNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.push_back(callback);
}

}  // namespace camera
