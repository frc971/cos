#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <string>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/initialize.h"
#include "control_loop/control_loop.h"
#include "lidar/l2_deskew_node.h"
#include "lidar/l2_lidar_node.h"
#include "lidar/lidar_mcap_writer_node.h"
#include "utils/stop.h"

ABSL_FLAG(std::string, lidar_config, "/root/constants/lidar-orin/lidar.json",
          "Path to the LiDAR configuration JSON");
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
    control_loop::ControlLoop loop(std::chrono::milliseconds{1});
    loop.RegisterDependencyNode(lidar_node);
    loop.RegisterNode(std::make_shared<lidar::L2DeskewNode>(kImuAlignedChannel,
                                                            kDeskewedChannel));
    loop.RegisterNode(std::make_shared<lidar::LidarMcapWriterNode>(
        kDeskewedChannel, output));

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
