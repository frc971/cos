#include "lidar/l2_lidar_node.h"
#include <cstdint>
#include <fstream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include "absl/log/check.h"
#include "nlohmann/json.hpp"
#include "unitree_lidar_sdk.h"

namespace lidar {
namespace {

constexpr std::uint16_t kCloudScanNum = 24;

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
                         std::string_view output_channel)
    : dependencies_({{}}),
      publications_({{output_channel, typeid(L2LidarMessage)}}),
      output_channel_(output_channel),
      lidar_to_robot_(config.lidar_to_robot),
      reader_(unilidar_sdk2::createUnitreeLidarReader()) {
  PCHECK(!reader_->initializeUDP(config.lidar_port, config.lidar_ip,
                                 config.local_port, config.local_ip,
                                 kCloudScanNum))
      << "Failed to initialize lidar";
}

void L2LidarNode::Start() {
  std::jthread thread([this](const std::stop_token& stop) -> void {
    while (!stop.stop_requested()) {
      switch (reader_->runParse()) {
        case LIDAR_IMU_DATA_PACKET_TYPE:
          break;
        case LIDAR_POINT_DATA_PACKET_TYPE: {
          unilidar_sdk2::PointCloudUnitree cloud;
          if (reader_->getPointCloud(cloud) && !cloud.points.empty()) {
            auto message = std::make_shared<L2LidarMessage>(std::move(cloud));
            std::scoped_lock lock(mutex_);
            pending_scan_ = std::move(message);
          }
        } break;
        default:
          break;
      }
    }
  });
  thread_ = std::move(thread);
}

auto L2LidarNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    std::shared_ptr<L2LidarMessage> scan;
    {
      std::scoped_lock lock(mutex_);
      scan = std::move(pending_scan_);
    }
    if (scan) {
      for (auto& point : scan->cloud.points) {
        const Eigen::Vector3d position =
            lidar_to_robot_ * Eigen::Vector3d{point.x, point.y, point.z};
        point.x = static_cast<float>(position.x());
        point.y = static_cast<float>(position.y());
        point.z = static_cast<float>(position.z());
      }
    }
    context->SetMessage(output_channel_, std::move(scan));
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
