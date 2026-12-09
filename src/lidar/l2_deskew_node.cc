#include "lidar/l2_deskew_node.h"

#include <algorithm>
#include <cmath>

namespace lidar {
namespace {

auto Integrate(const Eigen::Vector3d& average_rate, double seconds)
    -> Eigen::Quaterniond {
  const double speed = average_rate.norm();
  if (speed == 0) {
    return Eigen::Quaterniond::Identity();
  }
  return Eigen::Quaterniond(
      Eigen::AngleAxisd(speed * seconds, average_rate / speed));
}

auto Deskew(const L2LidarMessage& input) -> std::shared_ptr<L2LidarMessage> {
  const auto& samples = input.imu_samples;
  if (samples.empty() || input.cloud.points.empty() ||
      !std::isfinite(input.device_stamp) ||
      input.device_stamp < samples.front().stamp ||
      input.device_stamp > samples.back().stamp) {
    return nullptr;
  }

  std::vector<Eigen::Quaterniond> orientations;
  orientations.reserve(samples.size());
  orientations.push_back(Eigen::Quaterniond::Identity());
  for (std::size_t i = 1; i < samples.size(); ++i) {
    const auto& previous = samples[i - 1];
    const auto& sample = samples[i];
    const double dt = sample.stamp - previous.stamp;
    if (!(dt > 0 && dt <= 0.025)) {
      return nullptr;
    }
    orientations.push_back(
        (orientations.back() *
         Integrate((previous.angular_velocity + sample.angular_velocity) * 0.5,
                   dt)).normalized());
  }

  const auto orientation_at = [&](double stamp) -> Eigen::Quaterniond {
    const auto upper = std::upper_bound(
        samples.begin(), samples.end(), stamp,
        [](double time, const L2ImuSample& sample) { return time < sample.stamp; });
    if (upper == samples.end()) {
      return orientations.back();
    }
    const std::size_t i = upper - samples.begin() - 1;
    const auto& from = samples[i];
    const auto& to = samples[i + 1];
    const double dt = stamp - from.stamp;
    const auto rate_at_stamp = from.angular_velocity +
        (to.angular_velocity - from.angular_velocity) *
            (dt / (to.stamp - from.stamp));
    return orientations[i] *
           Integrate((from.angular_velocity + rate_at_stamp) * 0.5, dt);
  };

  const auto start_inverse = orientation_at(input.device_stamp).conjugate();
  auto output = std::make_shared<L2LidarMessage>(input);
  for (auto& point : output->cloud.points) {
    const double stamp = input.device_stamp + point.time;
    if (!std::isfinite(stamp) || stamp < input.device_stamp ||
        stamp > samples.back().stamp) {
      return nullptr;
    }
    const Eigen::Vector3d position{point.x, point.y, point.z};
    const Eigen::Vector3d corrected = input.imu_origin +
        (start_inverse * orientation_at(stamp)) * (position - input.imu_origin);
    point.x = static_cast<float>(corrected.x());
    point.y = static_cast<float>(corrected.y());
    point.z = static_cast<float>(corrected.z());
  }
  return output;
}

}  // namespace

L2DeskewNode::L2DeskewNode(std::string_view input_channel,
                           std::string_view output_channel)
    : dependencies_{{input_channel, typeid(L2LidarMessage)}},
      publications_{{output_channel, typeid(L2LidarMessage)}} {}

auto L2DeskewNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) {
    const auto* input =
        context->GetMessage<L2LidarMessage>(dependencies_.front().GetChannel());
    context->SetMessage(publications_.front().GetChannel(),
                        input ? Deskew(*input) : nullptr);
    for (const auto& callback : callbacks_) {
      callback(context);
    }
  };
}

auto L2DeskewNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}

auto L2DeskewNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}

void L2DeskewNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.push_back(callback);
}

}  // namespace lidar
