#pragma once

#include <deque>
#include "control_loop/node.h"
#include "lidar/l2_lidar_node.h"
#include "pathing/pose_message.h"
#include "streamer/navgrid_message.h"

namespace pathing {

// Takes in L2LidarMessage and Gives a navgrid message
class NavgridLidarNode final : public control_loop::INode {
 public:
  NavgridLidarNode(std::string_view navgrid_path,
                   std::string_view output_channel,
                   std::string_view l2_lidar_channel,
                   std::string_view robot_pose_channel);
  ~NavgridLidarNode() override;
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
  struct Scan {
    std::shared_ptr<lidar::L2LidarMessage> cloud;
    wpi::math::Pose2d robot_pose;
  };

  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::string output_channel_;
  std::string l2_lidar_channel_;
  std::string robot_pose_channel_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
  streamer::NavgridMessage navgrid_;
  std::deque<Scan> scans_;
};
}  // namespace pathing
