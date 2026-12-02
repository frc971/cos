#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/initialize.h"
#include "control_loop/control_loop.h"
#include "lidar/l2_lidar_node.h"
#include "lidar/lidar_mcap_writer_node.h"
#include "pathing/navgrid_lidar_node.h"
#include "pathing/pose_message.h"
#include "streamer/navgrid_streamer_node.h"
#include "utils/stop.h"

ABSL_FLAG(std::string, lidar_ip, "192.168.199.110", "LiDAR IPv4 address");
ABSL_FLAG(std::string, local_ip, "192.168.199.135", "Host IPv4 bind address");
ABSL_FLAG(std::string, lidar_mcap, "", "Output path for LiDAR MCAP recording");
ABSL_FLAG(std::string, navgrid, "constants/assets/navgrid.json",
          "Path to the base PathPlanner navgrid");
ABSL_FLAG(std::string, field_image, "constants/assets/field.png",
          "Path to the field background image");
ABSL_FLAG(int, stream_port, 4975, "HTTP port for the /navgrid MJPEG stream");
ABSL_FLAG(double, pose_x, 2.0, "Fixed LiDAR field X in meters");
ABSL_FLAG(double, pose_y, 4.0, "Fixed LiDAR field Y in meters");
ABSL_FLAG(double, pose_heading, 0.0, "Fixed LiDAR field heading in degrees");

namespace {

constexpr char kPoseChannel[] = "example:pose";
constexpr char kCloudChannel[] = "example:cloud";
constexpr char kNavgridChannel[] = "example:navgrid";

class FixedPoseNode final : public control_loop::INode {
 public:
  explicit FixedPoseNode(const frc::Pose2d& pose)
      : pose_(std::make_shared<pathing::PoseMessage>(pose)) {}

  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override {
    return [this](const control_loop::Context& context) {
      context->SetMessage(kPoseChannel, pose_);
      for (const auto& callback : callbacks_) {
        callback(context);
      }
    };
  }

  auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override {
    static const std::vector<control_loop::MessageDescriptor> dependencies;
    return dependencies;
  }

  auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override {
    static const std::vector<control_loop::MessageDescriptor> publications{
        {kPoseChannel, typeid(pathing::PoseMessage)}};
    return publications;
  }

  void RegisterCallback(
      const std::function<void(const control_loop::Context&)>& callback)
      override {
    callbacks_.push_back(callback);
  }

 private:
  std::shared_ptr<pathing::PoseMessage> pose_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
};

}  // namespace

auto main(int argc, char** argv) -> int {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();

  const int port = absl::GetFlag(FLAGS_stream_port);
  if (port < 1 || port > 65535) {
    std::cerr << "--stream_port must be between 1 and 65535\n";
    return 1;
  }

  const double x = absl::GetFlag(FLAGS_pose_x);
  const double y = absl::GetFlag(FLAGS_pose_y);
  const double heading = absl::GetFlag(FLAGS_pose_heading);
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(heading)) {
    std::cerr << "Pose coordinates and heading must be finite\n";
    return 1;
  }

  try {
    const lidar::L2LidarConfig lidar_config{
        .lidar_ip = absl::GetFlag(FLAGS_lidar_ip),
        .local_ip = absl::GetFlag(FLAGS_local_ip),
    };
    auto navgrid = std::make_shared<pathing::NavgridLidarNode>(
        absl::GetFlag(FLAGS_navgrid), kNavgridChannel, kCloudChannel,
        kPoseChannel);
    auto lidar_node =
        std::make_shared<lidar::L2LidarNode>(lidar_config, kCloudChannel);
    auto stream = std::make_shared<streamer::NavgridStreamerNode>(
        "/navgrid", port, absl::GetFlag(FLAGS_field_image));
    stream->AddNavgrid(kNavgridChannel);

    const frc::Pose2d pose{units::meter_t{x}, units::meter_t{y},
                           frc::Rotation2d{units::degree_t{heading}}};
    control_loop::ControlLoop loop(std::chrono::milliseconds{100});
    loop.RegisterDependencyNode(std::make_shared<FixedPoseNode>(pose));
    loop.RegisterDependencyNode(lidar_node);
    loop.RegisterNode(navgrid);
    loop.RegisterNode(stream);
    const auto mcap_path = absl::GetFlag(FLAGS_lidar_mcap);
    if (!mcap_path.empty()) {
      loop.RegisterNode(
          std::make_shared<lidar::LidarMcapWriterNode>(kCloudChannel, mcap_path));
    }

    stop::RegisterHandler();
    lidar_node->Start();
    loop.Start();
    stop::WaitUntilStop();
    loop.Stop();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
