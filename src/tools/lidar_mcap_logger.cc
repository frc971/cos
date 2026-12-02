#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <string>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/initialize.h"
#include "control_loop/control_loop.h"
#include "lidar/l2_lidar_node.h"
#include "lidar/lidar_mcap_writer_node.h"
#include "utils/stop.h"

ABSL_FLAG(std::string, lidar_ip, "192.168.199.110", "LiDAR IPv4 address");
ABSL_FLAG(std::string, local_ip, "192.168.199.135", "Host IPv4 bind address");
ABSL_FLAG(std::string, output, "", "Path to write the MCAP recording");

namespace {

constexpr char kCloudChannel[] = "lidar";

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
    const lidar::L2LidarConfig config{
        .lidar_ip = absl::GetFlag(FLAGS_lidar_ip),
        .local_ip = absl::GetFlag(FLAGS_local_ip),
    };
    auto lidar_node =
        std::make_shared<lidar::L2LidarNode>(config, kCloudChannel);
    control_loop::ControlLoop loop(std::chrono::milliseconds{1});
    loop.RegisterDependencyNode(lidar_node);
    loop.RegisterNode(
        std::make_shared<lidar::LidarMcapWriterNode>(kCloudChannel, output));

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
