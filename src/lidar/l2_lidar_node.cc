#include "lidar/l2_lidar_node.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "nlohmann/json.hpp"
#include "unitree_lidar_sdk.h"

namespace lidar {
namespace {

constexpr std::uint16_t kCloudScanNum = 24;
constexpr auto kImuWait = std::chrono::milliseconds(25);
constexpr double kImuHistorySeconds = 1.0;
// Unitree L2 IMU origin relative to the LiDAR cloud origin.
const Eigen::Vector3d kImuOriginInLidar{-0.007698, -0.014655, 0.00667};

void TransformImu(unilidar_sdk2::LidarImuData& imu,
                  const Eigen::Quaterniond& lidar_to_robot) {
  const auto rotate = [&](float (&values)[3]) {
    const Eigen::Vector3d rotated =
        lidar_to_robot * Eigen::Vector3d{values[0], values[1], values[2]};
    for (int i = 0; i < 3; ++i) {
      values[i] = static_cast<float>(rotated[i]);
    }
  };
  rotate(imu.angular_velocity);
  rotate(imu.linear_acceleration);

  // Unitree's IMU message stores the sensor orientation as [x, y, z, w].
  const Eigen::Quaterniond world_from_imu{imu.quaternion[3], imu.quaternion[0],
                                        imu.quaternion[1], imu.quaternion[2]};
  // Change the body frame to robot axes while keeping the IMU's world reference.
  const Eigen::Quaterniond world_from_robot =
      world_from_imu * lidar_to_robot.conjugate();
  for (int i = 0; i < 4; ++i) {
    imu.quaternion[i] = static_cast<float>(world_from_robot.coeffs()[i]);
  }
}

auto ReadPort(const nlohmann::json& json, const char* name) -> unsigned short {
  const auto& port = json.at(name);
  if (!port.is_number_integer()) {
    throw std::invalid_argument(std::string(name) + " must be an integer");
  }
  const auto value = port.get<std::uint64_t>();
  if (value > std::numeric_limits<unsigned short>::max()) {
    throw std::out_of_range(std::string(name) + " must be between 0 and 65535");
  }
  return static_cast<unsigned short>(value);
}

auto ReadExtrinsics(const nlohmann::json& json) -> Eigen::Isometry3d {
  // The mount pose is expressed in robot coordinates, in meters and degrees.
  const Eigen::Vector3d translation{json.at("translation_x").get<double>(),
                                    json.at("translation_y").get<double>(),
                                    json.at("translation_z").get<double>()};
  const Eigen::Vector3d degrees{json.at("rotation_x").get<double>(),
                                json.at("rotation_y").get<double>(),
                                json.at("rotation_z").get<double>()};
  if (!translation.allFinite() || !degrees.allFinite()) {
    throw std::invalid_argument("LiDAR extrinsics must be finite");
  }
  const Eigen::Vector3d radians = degrees * (std::numbers::pi / 180.0);
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.translation() = translation;
  transform.linear() =
      (Eigen::AngleAxisd(radians.z(), Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(radians.y(), Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(radians.x(), Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  return transform;
}

}  // namespace

auto L2LidarConfig::FromJson(const nlohmann::json& json) -> L2LidarConfig {
  return {
      .lidar_ip = json.at("lidar_ip").get<std::string>(),
      .local_ip = json.at("local_ip").get<std::string>(),
      .lidar_port = ReadPort(json, "lidar_port"),
      .local_port = ReadPort(json, "local_port"),
      .lidar_to_robot = json.contains("extrinsics")
                            ? ReadExtrinsics(json.at("extrinsics"))
                            : Eigen::Isometry3d::Identity(),
  };
}

auto L2LidarConfig::Load(const std::string& path) -> L2LidarConfig {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Failed to open LiDAR config " + path);
  }
  try {
    return FromJson(nlohmann::json::parse(file));
  } catch (const std::exception& error) {
    throw std::runtime_error("Invalid LiDAR config " + path + ": " +
                             error.what());
  }
}

L2LidarNode::L2LidarNode(const L2LidarConfig& config,
                         std::string_view output_channel,
                         std::string_view imu_aligned_channel,
                         std::string_view imu_channel)
    : dependencies_({{}}),
      publications_({{output_channel, typeid(L2LidarMessage)}}),
      output_channel_(output_channel),
      imu_aligned_channel_(imu_aligned_channel),
      imu_channel_(imu_channel),
      lidar_to_robot_(config.lidar_to_robot),
      reader_(unilidar_sdk2::createUnitreeLidarReader()) {
  if (!imu_aligned_channel_.empty()) {
    publications_.emplace_back(imu_aligned_channel_, typeid(L2LidarMessage));
  }
  if (!imu_channel_.empty()) {
    publications_.emplace_back(imu_channel_, typeid(L2ImuMessage));
  }
  PCHECK(!reader_->initializeUDP(config.lidar_port, config.lidar_ip,
                                 config.local_port, config.local_ip,
                                 kCloudScanNum, /*use_system_timestamp=*/false))
      << "Failed to initialize lidar";
}

void L2LidarNode::Start() {
  std::jthread thread([this](const std::stop_token& stop) {
    using Clock = std::chrono::steady_clock;
    struct WaitingScan {
      std::shared_ptr<const L2LidarMessage> message;
      double end_stamp;
      Clock::time_point deadline;
    };
    const Eigen::Quaterniond lidar_to_robot_rotation(lidar_to_robot_.linear());
    std::deque<L2ImuSample> imu_history;
    std::deque<WaitingScan> waiting;
    std::optional<std::pair<std::uint32_t, double>> last_scan;
    std::size_t dropped_scans = 0;
    while (!stop.stop_requested()) {
      const int packet_type = reader_->runParse();
      const auto now = Clock::now();
      while (!waiting.empty() && now >= waiting.front().deadline) {
        waiting.pop_front();
        ++dropped_scans;
      }
      if (packet_type == LIDAR_IMU_DATA_PACKET_TYPE) {
        if (imu_channel_.empty() && imu_aligned_channel_.empty()) {
          continue;
        }
        const auto received = std::chrono::system_clock::now();
        auto imu = reader_->getLidarImuDataPacket().data;
        TransformImu(imu, lidar_to_robot_rotation);
        if (!imu_channel_.empty()) {
          std::scoped_lock lock(mutex_);
          pending_imu_samples_.push_back({imu, received});
        }
        if (imu_aligned_channel_.empty()) {
          continue;
        }
        const double stamp = imu.info.stamp.sec + imu.info.stamp.nsec * 1e-9;
        const Eigen::Vector3d rate{imu.angular_velocity[0],
                                   imu.angular_velocity[1],
                                   imu.angular_velocity[2]};
        if (!imu_history.empty() &&
            stamp < imu_history.back().stamp - kImuHistorySeconds) {
          imu_history.clear();
          waiting.clear();
          last_scan.reset();
        }
        if (rate.allFinite() &&
            (imu_history.empty() || stamp > imu_history.back().stamp)) {
          imu_history.push_back({stamp, rate});
          while (imu_history.front().stamp < stamp - kImuHistorySeconds) {
            imu_history.pop_front();
          }
        }
      } else if (packet_type == LIDAR_POINT_DATA_PACKET_TYPE) {
        unilidar_sdk2::PointCloudUnitree cloud;
        if (reader_->getPointCloud(cloud) && !cloud.points.empty() &&
            std::isfinite(cloud.stamp)) {
          const auto identity = std::pair{cloud.id, cloud.stamp};
          if (identity != last_scan) {
            last_scan = identity;
            double last_offset = 0;
            for (auto& point : cloud.points) {
              last_offset =
                  std::max(last_offset, static_cast<double>(point.time));
              const Eigen::Vector3d position =
                  lidar_to_robot_ * Eigen::Vector3d{point.x, point.y, point.z};
              point.x = static_cast<float>(position.x());
              point.y = static_cast<float>(position.y());
              point.z = static_cast<float>(position.z());
            }
            const double device_stamp = cloud.stamp;
            // Preserve a host-clock scan start for existing consumers and MCAP.
            cloud.stamp = unilidar_sdk2::getSystemTimeStamp() - last_offset;
            auto message = std::make_shared<L2LidarMessage>(std::move(cloud));
            message->device_stamp = device_stamp;
            message->imu_origin = lidar_to_robot_ * kImuOriginInLidar;
            if (!imu_aligned_channel_.empty()) {
              waiting.push_back({message, device_stamp + last_offset,
                                 now + kImuWait});
            }
            std::scoped_lock lock(mutex_);
            pending_raw_scan_ = std::move(message);
          }
        }
      }

      while (!waiting.empty() && !imu_history.empty() &&
             imu_history.back().stamp >= waiting.front().end_stamp) {
        auto scan = std::move(waiting.front());
        waiting.pop_front();
        const auto start = std::upper_bound(
            imu_history.begin(), imu_history.end(), scan.message->device_stamp,
            [](double stamp, const L2ImuSample& sample) {
              return stamp < sample.stamp;
            });
        if (start == imu_history.begin()) {
          ++dropped_scans;
          continue;
        }
        const auto first = std::prev(start);
        const auto last = std::lower_bound(
            first, imu_history.end(), scan.end_stamp,
            [](const L2ImuSample& sample, double stamp) -> bool {
              return sample.stamp < stamp;
            });
        auto aligned = std::make_shared<L2LidarMessage>(*scan.message);
        aligned->imu_samples.assign(first, std::next(last));
        std::scoped_lock lock(mutex_);
        pending_imu_aligned_scan_ = std::move(aligned);
      }
    }
    if (dropped_scans != 0) {
      LOG(WARNING) << "Dropped " << dropped_scans
                   << " LiDAR scans without bracketing IMU samples";
    }
  });
  thread_ = std::move(thread);
}

auto L2LidarNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    std::shared_ptr<L2LidarMessage> raw_scan;
    std::shared_ptr<L2LidarMessage> aligned_scan;
    std::vector<L2ImuMessage::Sample> imu_samples;
    {
      std::scoped_lock lock(mutex_);
      raw_scan = std::move(pending_raw_scan_);
      aligned_scan = std::move(pending_imu_aligned_scan_);
      imu_samples.swap(pending_imu_samples_);
    }
    context->SetMessage(output_channel_, std::move(raw_scan));
    if (!imu_aligned_channel_.empty()) {
      context->SetMessage(imu_aligned_channel_, std::move(aligned_scan));
    }
    if (!imu_channel_.empty()) {
      std::shared_ptr<L2ImuMessage> imu;
      if (!imu_samples.empty()) {
        imu = std::make_shared<L2ImuMessage>();
        imu->samples = std::move(imu_samples);
      }
      context->SetMessage(imu_channel_, std::move(imu));
    }
    for (const auto& callback : callbacks_) {
      callback(context);
    }
  };
}

auto L2LidarNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}

auto L2LidarNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}

void L2LidarNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.emplace_back(callback);
}

L2LidarNode::~L2LidarNode() {
  if (thread_.joinable()) {
    thread_.request_stop();
    thread_.join();
  }
  // The bundled Unitree SDK's closeUDP() enters a recursive UDPHandler
  // destructor. The LiDAR tools keep this node for the process lifetime,
  // so let the OS release the socket when the process exits.
}
}  // namespace lidar
