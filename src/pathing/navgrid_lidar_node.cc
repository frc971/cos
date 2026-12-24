#include "pathing/navgrid_lidar_node.h"

namespace pathing {
NavgridLidarNode::NavgridLidarNode(std::string_view navgrid_path,
                                   std::string_view output_channel,
                                   std::string_view l2_lidar_channel,
                                   std::string_view robot_pose_channel)
    : dependencies_({{l2_lidar_channel, typeid(lidar::L2LidarMessage)},
                     {robot_pose_channel, typeid(PoseMessage)}}),
      publications_({{output_channel, typeid(streamer::NavgridMessage)}}),
      output_channel_(output_channel),
      l2_lidar_channel_(l2_lidar_channel),
      robot_pose_channel_(robot_pose_channel),
      navgrid_(streamer::NavgridMessage::Load(navgrid_path)) {}

NavgridLidarNode::~NavgridLidarNode() = default;

auto NavgridLidarNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    if (context->IsReady(dependencies_)) {
      const auto& robot_pose_message =
          context->GetMessage<PoseMessage>(robot_pose_channel_);
      auto cloud =
          context->GetSharedMessage<lidar::L2LidarMessage>(l2_lidar_channel_);
      if (cloud && robot_pose_message) {
        scans_.push_back({
            .cloud = std::move(cloud),
            .robot_pose = robot_pose_message->pose,
        });
        if (scans_.size() > 5) {
          scans_.pop_front();
        }
      }
      std::shared_ptr<streamer::NavgridMessage> navgrid;
      if (!scans_.empty()) {
        navgrid = std::make_shared<streamer::NavgridMessage>(navgrid_);
        navgrid->Clear();
        for (const auto& [cloud, robot_pose] : scans_) {
          for (const unilidar_sdk2::PointUnitree& point : cloud->cloud.points) {
            if (point.z > 0.1 && point.z < 0.2) {
              wpi::math::Transform2d transform(
                  {wpi::units::meter_t{point.x}, wpi::units::meter_t{point.y}},
                  {});
              navgrid->SetBlocked(robot_pose.TransformBy(transform));
            }
          }
        }
      }
      context->SetMessage(output_channel_, std::move(navgrid));
      for (const auto& callback : callbacks_) {
        callback(context);
      }
    }
  };
}

auto NavgridLidarNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}

auto NavgridLidarNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}

void NavgridLidarNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.emplace_back(callback);
}
}  // namespace pathing
