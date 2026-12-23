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

struct Motion {
  double time;  // Seconds since the first return.
  Eigen::Vector3d velocity;
  Eigen::Vector3d displacement;
};

// Integrate in scan-start axes. Keep the cumulative displacement at each
// velocity sample so point order doesn't matter.
auto BuildMotion(double start, double duration,
                 std::span<const VelocitySample> velocities,
                 const auto& rotation_at) -> std::vector<Motion> {
  constexpr double kMaxGap = 0.025;
  if (velocities.empty() || !std::isfinite(start) || start <= 0)
    return {};

  std::vector<Motion> motion;
  const auto append = [&](double time, const Eigen::Vector2d& speed) {
    const Eigen::Vector3d velocity =
        rotation_at(time) * Eigen::Vector3d{speed.x(), speed.y(), 0};
    Eigen::Vector3d displacement = Eigen::Vector3d::Zero();
    if (!motion.empty()) {
      const auto& last = motion.back();
      displacement = last.displacement +
                     (last.velocity + velocity) * (0.5 * (time - last.time));
    }
    motion.push_back({time, velocity, displacement});
  };

  const VelocitySample* previous = nullptr;
  for (const auto& sample : velocities) {
    if (!std::isfinite(sample.stamp) || !sample.velocity.allFinite() ||
        (previous && sample.stamp <= previous->stamp))
      return {};
    const double time = sample.stamp - start;
    if (time > 0) {
      if (!previous || sample.stamp - previous->stamp > kMaxGap)
        return {};
      const auto interpolate = [&](double t) -> Eigen::Vector2d {
        const double fraction =
            (t - (previous->stamp - start)) / (sample.stamp - previous->stamp);
        return previous->velocity +
               fraction * (sample.velocity - previous->velocity);
      };
      if (motion.empty())
        append(0, interpolate(0));
      if (time >= duration) {
        append(duration, interpolate(duration));
        return motion;
      }
      append(time, sample.velocity);
    }
    previous = &sample;
  }
  // A packet may still be in flight. Hold the last speed for at most one
  // gap, without delaying the LiDAR callback waiting for the network.
  if (!previous || duration - (previous->stamp - start) > kMaxGap)
    return {};
  if (motion.empty())
    append(0, previous->velocity);
  append(duration, previous->velocity);
  return motion;
}

auto DisplacementAt(const std::vector<Motion>& motion, double time)
    -> Eigen::Vector3d {
  const auto next = std::upper_bound(
      motion.begin(), motion.end(), time,
      [](double t, const Motion& sample) { return t < sample.time; });
  if (next == motion.end())
    return motion.back().displacement;
  const auto& from = *std::prev(next);
  const double dt = time - from.time;
  const double fraction = dt / (next->time - from.time);
  return from.displacement +
         dt * (from.velocity +
               0.5 * fraction * (next->velocity - from.velocity));
}

}  // namespace

auto Deskew(const L2LidarMessage& input,
            std::span<const VelocitySample> velocities)
    -> std::shared_ptr<L2LidarMessage> {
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
                   dt))
            .normalized());
  }

  const auto orientation_at = [&](double stamp) -> Eigen::Quaterniond {
    const auto upper =
        std::upper_bound(samples.begin(), samples.end(), stamp,
                         [](double time, const L2ImuSample& sample) {
                           return time < sample.stamp;
                         });
    if (upper == samples.end()) {
      return orientations.back();
    }
    const std::size_t i = upper - samples.begin() - 1;
    const auto& from = samples[i];
    const auto& to = samples[i + 1];
    const double dt = stamp - from.stamp;
    const auto rate_at_stamp =
        from.angular_velocity + (to.angular_velocity - from.angular_velocity) *
                                    (dt / (to.stamp - from.stamp));
    return orientations[i] *
           Integrate((from.angular_velocity + rate_at_stamp) * 0.5, dt);
  };

  const auto start_inverse = orientation_at(input.device_stamp).conjugate();
  const auto rotation_at = [&](double time) {
    return start_inverse * orientation_at(input.device_stamp + time);
  };
  double duration = 0;
  for (const auto& point : input.cloud.points) {
    if (!std::isfinite(point.time) || point.time < 0 ||
        input.device_stamp + point.time > samples.back().stamp)
      return nullptr;
    duration = std::max(duration, static_cast<double>(point.time));
  }
  const auto motion =
      BuildMotion(input.local_stamp, duration, velocities, rotation_at);
  auto output = std::make_shared<L2LidarMessage>(input);
  output->translation_deskewed = !motion.empty();
  for (auto& point : output->cloud.points) {
    const Eigen::Vector3d position{point.x, point.y, point.z};
    const auto rotation = rotation_at(point.time);
    Eigen::Vector3d corrected;
    if (motion.empty()) {
      corrected = input.imu_origin + rotation * (position - input.imu_origin);
    } else {
      // Points and chassis speeds share the robot origin. The mount offset
      // was already applied by L2LidarNode.
      corrected = rotation * position + DisplacementAt(motion, point.time);
    }
    point.x = static_cast<float>(corrected.x());
    point.y = static_cast<float>(corrected.y());
    point.z = static_cast<float>(corrected.z());
  }
  return output;
}

L2DeskewNode::L2DeskewNode(std::string_view input_channel,
                           std::string_view output_channel,
                           VelocitySource velocity_source)
    : velocity_source_(std::move(velocity_source)),
      dependencies_{{input_channel, typeid(L2LidarMessage)}},
      publications_{{output_channel, typeid(L2LidarMessage)}} {}

auto L2DeskewNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) {
    const auto* input =
        context->GetMessage<L2LidarMessage>(dependencies_.front().GetChannel());
    std::shared_ptr<L2LidarMessage> output;
    if (input) {
      output = velocity_source_ ? Deskew(*input, velocity_source_())
                                : Deskew(*input);
    }
    context->SetMessage(publications_.front().GetChannel(), std::move(output));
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
