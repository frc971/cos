#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/initialize.h"
#include "control_loop/control_loop.h"
#include "lidar/l2_deskew_node.h"
#include "lidar/l2_lidar_node.h"
#include "lidar/lidar_mcap_writer_node.h"
#include "lidar/robot_velocity_receiver.h"
#include "utils/stop.h"

ABSL_FLAG(std::string, lidar_config, "/root/constants/lidar-orin/lidar.json",
          "Path to the LiDAR configuration JSON");
ABSL_FLAG(int, team, 971, "NetworkTables team for translation deskew (0 disables)");
ABSL_FLAG(std::string, output, "", "Path to write the MCAP recording");

namespace {

constexpr char kImuAlignedChannel[] = "lidar_imu_aligned";
constexpr char kDeskewedChannel[] = "lidar_deskewed";

}  // namespace

auto main(int argc, char** argv) -> int {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();

  const auto output = absl::GetFlag(FLAGS_output);
  if (output.empty()) {
    std::cerr << "Specify an MCAP output path with --output\n";
    return 1;
  }

  try {
    const auto config =
        lidar::L2LidarConfig::Load(absl::GetFlag(FLAGS_lidar_config));
    auto lidar_node = std::make_shared<lidar::L2LidarNode>(
        config, kImuAlignedChannel);
    // Recording must still start when the roboRIO is offline.
    lidar::L2DeskewNode::VelocitySource velocities;
    const int team = absl::GetFlag(FLAGS_team);
    if (team > 0) {
      auto instance = wpi::nt::NetworkTableInstance::GetDefault();
      instance.StartClient("lidar_mcap_logger");
      instance.SetServerTeam(std::to_string(team));
      auto receiver = std::make_shared<lidar::RobotVelocityReceiver>(instance);
      velocities = [receiver] { return receiver->Read(); };
    }
    std::size_t translated = 0;
    std::size_t rotation_only = 0;
    control_loop::ControlLoop loop(std::chrono::milliseconds{1});
    loop.RegisterDependencyNode(lidar_node);
    loop.RegisterNode(std::make_shared<lidar::L2DeskewNode>(
        kImuAlignedChannel, kDeskewedChannel, std::move(velocities)));
    loop.RegisterNode(std::make_shared<lidar::LidarMcapWriterNode>(
        kDeskewedChannel, output));

    loop.RegisterCallback([&](const control_loop::Context& context) {
      if (const auto* scan =
              context->GetMessage<lidar::L2LidarMessage>(kDeskewedChannel)) {
        if (scan->translation_deskewed)
          ++translated;
        else
          ++rotation_only;
      }
    });

    stop::RegisterHandler();
    lidar_node->Start();
    loop.Start();
    stop::WaitUntilStop();
    loop.Stop();
    std::cerr << "Deskewed " << translated << " scans with translation, "
              << rotation_only << " with rotation only.\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
