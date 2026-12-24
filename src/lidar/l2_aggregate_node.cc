#include "lidar/l2_aggregate_node.h"
#include "lidar/l2_lidar_node.h"

namespace lidar {

L2AggregateNode::L2AggregateNode(std::string_view input_channel,
                                 std::string_view output_channel,
                                 size_t aggregate_size)
    : dependencies_({{input_channel, typeid(lidar::L2LidarMessage)}}),
      publications_({{output_channel, typeid(AggregateCloudMessage)}}),
      aggregate_size_(aggregate_size),
      input_channel_(input_channel),
      output_channel_(output_channel) {}

L2AggregateNode::~L2AggregateNode() = default;

auto L2AggregateNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    if (context->IsReady(dependencies_)) {
      const lidar::L2LidarMessage* l2_cloud =
          context->GetMessage<lidar::L2LidarMessage>(input_channel_);
      if (l2_cloud != nullptr) {
        std::vector<Eigen::Vector4f> points_vector;
        {
          points_vector.reserve(l2_cloud->cloud.points.size());
          for (const auto& point : l2_cloud->cloud.points) {
            points_vector.emplace_back(point.x, point.y, point.z, 1);
          }
        }
        std::pair<small_gicp::PointCloud::Ptr,
                  std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>>>
            target_cloud =
                small_gicp::preprocess_points(points_vector, 0.25, 10, 1);

        std::vector<Eigen::Vector4f> aggregated_cloud =
            std::move(points_vector);
        for (const auto& past_cloud : clouds_) {
          small_gicp::RegistrationSetting setting;
          setting.num_threads = 1;
          setting.max_correspondence_distance = 1.0;
          Eigen::Isometry3d init_T_target_source =
              Eigen::Isometry3d::Identity();
          small_gicp::RegistrationResult result = small_gicp::align(
              *target_cloud.first, *past_cloud.first, *target_cloud.second,
              init_T_target_source, setting);
          if (result.converged) {
            for (const auto& past_point : past_cloud.first->points) {
              auto new_point = result.T_target_source * past_point;
              aggregated_cloud.emplace_back(new_point.cast<float>());
            }
          }
        }
        clouds_.push_back(std::move(target_cloud));
        if (clouds_.size() > aggregate_size_) {
          clouds_.pop_front();
        }
        context->SetMessage(output_channel_,
                            std::make_shared<AggregateCloudMessage>(
                                std::move(aggregated_cloud)));
      } else {
        context->SetMessage(output_channel_, nullptr);
      }
      for (const auto& callback : callbacks_) {
        callback(context);
      }
    };
  };
}

auto L2AggregateNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}

auto L2AggregateNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}

void L2AggregateNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.emplace_back(callback);
}
}  // namespace lidar
