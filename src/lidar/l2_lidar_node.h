#pragma once

#include <Eigen/Geometry>
#include <unitree_lidar_sdk.h>
#include <nlohmann/json_fwd.hpp>
#include <chrono>
#include <thread>

#include <utility>
#include "control_loop/node.h"

namespace lidar {

struct L2ImuSample {
  double stamp;  // Device clock, seconds.
  Eigen::Vector3d angular_velocity;  // Robot axes, radians per second.
};

// IMU samples received since the previous tick, expressed in robot axes.
class L2ImuMessage final : public control_loop::IMessage {
 public:
  struct Sample {
    unilidar_sdk2::LidarImuData data;
    std::chrono::system_clock::time_point received;
  };

  auto GetType() -> const std::type_info& override { return typeid(L2ImuMessage); }
  auto GetSize() -> std::size_t override {
    return sizeof(*this) + samples.size() * sizeof(Sample);
  }
  std::vector<Sample> samples;
};

class L2LidarMessage final : public control_loop::IMessage {
 public:
  L2LidarMessage(unilidar_sdk2::PointCloudUnitree cloud)
      : cloud(std::move(cloud)) {}
  auto GetType() -> const std::type_info& override {
    return typeid(L2LidarMessage);
  }
  auto GetSize() -> std::size_t override { return sizeof(int); }
  unilidar_sdk2::PointCloudUnitree cloud;
  double device_stamp = 0;  // Scan start on the IMU clock.
  std::vector<L2ImuSample> imu_samples;
  Eigen::Vector3d imu_origin = Eigen::Vector3d::Zero();  // Robot coordinates.

};

struct L2LidarConfig {
  static auto FromJson(const nlohmann::json& json) -> L2LidarConfig;
  static auto Load(const std::string& path) -> L2LidarConfig;

  std::string lidar_ip;
  std::string local_ip;
  unsigned short lidar_port = 6101;
  unsigned short local_port = 6201;
  // Maps LiDAR-local coordinates into the robot frame.
  Eigen::Isometry3d lidar_to_robot = Eigen::Isometry3d::Identity();
};

class L2LidarNode final : public control_loop::INode {
 public:
  L2LidarNode(const L2LidarNode&) = delete;
  L2LidarNode(L2LidarNode&&) = delete;
  // The optional second channel publishes scans with bracketing IMU samples.
  L2LidarNode(const L2LidarConfig& config, std::string_view output_channel,
              std::string_view imu_aligned_channel = {},
              std::string_view imu_channel = {});
  ~L2LidarNode() override;
  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  void Callback(const control_loop::Context& context);
  [[nodiscard]] auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  [[nodiscard]] auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(const std::function<void(const control_loop::Context&)>&
                            callback) override;
  void Start();

 private:
  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::string output_channel_;
  std::string imu_aligned_channel_;
  std::string imu_channel_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
  const Eigen::Isometry3d lidar_to_robot_;
  unilidar_sdk2::UnitreeLidarReader* reader_;
  std::shared_ptr<L2LidarMessage> pending_raw_scan_;
  std::shared_ptr<L2LidarMessage> pending_imu_aligned_scan_;
  std::vector<L2ImuMessage::Sample> pending_imu_samples_;
  std::mutex mutex_;
  std::jthread thread_;
};
}  // namespace lidar
