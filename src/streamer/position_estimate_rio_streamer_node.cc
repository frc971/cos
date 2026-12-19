#include "streamer/position_estimate_rio_streamer_node.h"

#include <array>
#include <cmath>

#include "camera/jpeg_buffer.h"
#include "localization/position.h"

namespace {
constexpr wpi::nt::PubSubOptions publish_options = {.pollStorage = 200,
                                                    .sendAll = true,
                                                    .keepDuplicates = true};
}

namespace streamer {
PositionEstimateRioStreamerNode::PositionEstimateRioStreamerNode(
    std::string_view input_path, std::string_view networktable_path)
    : input_path_(input_path),
      networktable_path_(networktable_path),
      instance_(wpi::nt::NetworkTableInstance::GetDefault()),
      dependencies_(
          {{input_path_, typeid(localization::PositionEstimateMessage)}}),
      publications_() {
  std::shared_ptr<wpi::nt::NetworkTable> table =
      instance_.GetTable(networktable_path_);

  wpi::nt::DoubleArrayTopic position_estimate_topic =
      table->GetDoubleArrayTopic("PositionEstimate");

  position_estimate_publisher_ =
      position_estimate_topic.Publish(publish_options);
}

auto PositionEstimateRioStreamerNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}

auto PositionEstimateRioStreamerNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}

auto PositionEstimateRioStreamerNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    if (!context->Exists(input_path_)) {
      for (const auto& callback : callbacks_) {
        callback(context);
      }
      return;
    }
    auto position_estimate_message =
        context->GetMessage<localization::PositionEstimateMessage>(input_path_);
    if (position_estimate_message == nullptr) {
      for (const auto& callback : callbacks_) {
        callback(context);
      }
      return;
    }

    const auto& pose = position_estimate_message->pose;
    if (const auto timestamp = GetTimestamp(context)) {
      position_estimate_publisher_.Set(std::array<double, 5>{
          pose.X().value(), pose.Y().value(),
          pose.Rotation().ToRotation2d().Radians().value(),
          position_estimate_message->variance, *timestamp});
    }
    instance_.Flush();

    for (const auto& callback : callbacks_) {
      callback(context);
    }
  };
}

void PositionEstimateRioStreamerNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.emplace_back(callback);
}

void PositionEstimateRioStreamerNode::AddCameraTimestamp(
    std::string_view jpeg_channel) {
  camera_timestamp_channels_.emplace_back(jpeg_channel);
}

auto PositionEstimateRioStreamerNode::GetTimestamp(
    const control_loop::Context& context) -> std::optional<double> {
  double total_timestamp = 0;
  int num_timestamps = 0;
  for (const auto& channel : camera_timestamp_channels_) {
    const auto* frame = context->GetMessage<camera::JpegBuffer>(channel);
    if (frame != nullptr && std::isfinite(frame->timestamp)) {
      total_timestamp += frame->timestamp;
      ++num_timestamps;
    }
  }
  if (num_timestamps == 0) {
    return std::nullopt;
  }

  return total_timestamp / num_timestamps;
}

}  // namespace streamer
