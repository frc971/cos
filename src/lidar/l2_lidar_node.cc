#include "lidar/l2_lidar_node.h"
#include <stop_token>
#include <thread>
#include "absl/log/check.h"
#include "unitree_lidar_sdk.h"

namespace lidar {

L2LidarNode::L2LidarNode(const L2LidarConfig& config,
                         std::string_view output_channel)
    : dependencies_({{}}),
      publications_({{output_channel, typeid(L2LidarMessage)}}),
      output_channel_(output_channel),
      reader_(unilidar_sdk2::createUnitreeLidarReader()) {
  PCHECK(!reader_->initializeUDP(config.lidar_port, config.lidar_ip,
                                 config.local_port, config.local_ip))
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
            L2LidarMessage message(cloud);
            mutex_.lock();
            cloud_ = cloud;
            mutex_.unlock();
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
    mutex_.lock();
    if (cloud_.has_value()) {
      context->SetMessage(output_channel_,
                          std::make_unique<L2LidarMessage>(cloud_.value()));
    }
    mutex_.unlock();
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
  reader_->closeUDP();
};
}  // namespace lidar
