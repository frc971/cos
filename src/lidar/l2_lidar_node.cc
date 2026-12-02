#include "lidar/l2_lidar_node.h"
#include <cstdint>
#include <stop_token>
#include <thread>
#include "absl/log/check.h"
#include "unitree_lidar_sdk.h"

namespace lidar {
namespace {

constexpr std::uint16_t kCloudScanNum = 24;

}  // namespace

L2LidarNode::L2LidarNode(const L2LidarConfig& config,
                         std::string_view output_channel)
    : dependencies_({{}}),
      publications_({{output_channel, typeid(L2LidarMessage)}}),
      output_channel_(output_channel),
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
