#pragma once

#include <deque>
#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/registration_helper.hpp>
#include <utility>

#include "control_loop/node.h"
namespace lidar {

class AggregateCloudMessage final : public control_loop::IMessage {
 public:
  AggregateCloudMessage(std::vector<Eigen::Vector4f> aggregated_cloud)
      : aggregated_cloud(std::move(aggregated_cloud)) {}
  auto GetType() -> const std::type_info& override {
    return typeid(AggregateCloudMessage);
  }
  auto GetSize() -> std::size_t override { return sizeof(int); }
  std::vector<Eigen::Vector4f> aggregated_cloud;
};

class L2AggregateNode final : public control_loop::INode {
 public:
  L2AggregateNode(std::string_view input_channel,
                  std::string_view output_channel, size_t aggregate_size);
  ~L2AggregateNode() override;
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
  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
  size_t aggregate_size_;
  std::deque<std::pair<small_gicp::PointCloud::Ptr,
                       small_gicp::KdTree<small_gicp::PointCloud>::Ptr>>
      clouds_;
  std::string input_channel_;
  std::string output_channel_;
};
}  // namespace lidar
