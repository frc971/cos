#include "localization/unambiguous_solver_node.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <wpi/datalog/DataLogReader.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/util/MemoryBuffer.hpp>
#include <nlohmann/json.hpp>

#include "absl/base/log_severity.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "apriltag/nvidia_apriltag_detector_node.h"
#include "camera/get_earliest_timestamp.h"
#include "camera/nvjpeg_decode_node.h"
#include "camera/uvc_disk_camera_node.h"
#include "control_loop/control_loop.h"
#include "control_loop/rio_clock.h"
#include "control_loop/thread_pool.h"
#include "localization/variance_calculator_node.h"
#include "logging/wpilog_writer.h"
#include "simulation/simulation_position_sender_node.h"
#include "streamer/jpeg_buffer_streamer_node.h"
#include "streamer/position_estimate_rio_streamer_node.h"
#include "utils/stop.h"

using namespace std::chrono_literals;

ABSL_FLAG(bool, reject_far_tags, true,                            // NOLINT
          "Reject tags and estimates that fail sanity checks.");  // NOLINT
ABSL_FLAG(std::string, wpilog_path,                     // NOLINT
          "/root/unambiguous_solver_node_test.wpilog",  // NOLINT
          "Where to save the replay's WPILOG.");        // NOLINT
ABSL_FLAG(  // NOLINT
    std::string, log_path, "/cos-logs/second_bot/chezychamps",       // NOLINT
    "Directory containing front, left, and right camera replays.");  // NOLINT
ABSL_FLAG(std::string, nt_server, "",  // NOLINT
          "Optional hostname of the robot simulation's NetworkTables server.");
ABSL_FLAG(unsigned int, nt_port, wpi::nt::NetworkTableInstance::DEFAULT_PORT,
          "NetworkTables server port used with --nt_server.");

auto main(int argc, char** argv) -> int {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kInfo);
  stop::RegisterHandler();
  const auto nt_server = absl::GetFlag(FLAGS_nt_server);
  if (!nt_server.empty()) {
    auto instance = wpi::nt::NetworkTableInstance::GetDefault();
    instance.SetServer(nt_server, absl::GetFlag(FLAGS_nt_port));
    instance.StartClient("cos_localization_replay");
  }

  control_loop::ControlLoop control_loop(1ms);
  const std::string wpilog_path = absl::GetFlag(FLAGS_wpilog_path);
  control_loop::ThreadPool thread_pool;
  control_loop.SetMaxContext(1);
  control_loop.EnableLatencyLog();

  const std::filesystem::path replay_root = absl::GetFlag(FLAGS_log_path);
  const std::vector<std::string> replay_paths = {
      (replay_root / "front").string(), (replay_root / "left").string(),
      (replay_root / "right").string()};
  const double replay_offset = camera::GetEarliestTimestamp(replay_paths);
  auto solver_node =
      std::make_shared<localization::UnambiguousSolverNode>("pose");
  solver_node->SetRejectFarTags(absl::GetFlag(FLAGS_reject_far_tags));
  solver_node->RegisterCallback(
      [](const control_loop::Context& context) -> void {
        auto pose =
            context->GetMessage<localization::PositionEstimateMessage>("pose");
        if (pose != nullptr) {
          LOG(INFO) << *pose;
        }
      });
  control_loop.RegisterNode(solver_node);

  std::shared_ptr<streamer::PositionEstimateRioStreamerNode> rio_sender;
  if (!nt_server.empty()) {
    control_loop.RegisterNode(
        std::make_shared<localization::VarianceCalculatorNode>(
            "pose", "pose_with_variance"));
    rio_sender = std::make_shared<streamer::PositionEstimateRioStreamerNode>(
        "pose_with_variance", "/COS");
    control_loop.RegisterNode(rio_sender);
  }

  const std::array<std::string_view, 3> camera_names = {"front", "left",
                                                        "right"};
  auto playback_start = std::chrono::steady_clock::now();
  std::optional<double> server_start;
  if (!nt_server.empty()) {
    LOG(INFO) << "Waiting for NetworkTables clock synchronization with "
              << nt_server;
    while (!stop::StopRequested()) {
      playback_start = std::chrono::steady_clock::now();
      const double time = control_loop::RioClock::GetTime();
      if (std::isfinite(time)) {
        server_start = time;
        break;
      }
      std::this_thread::sleep_for(20ms);
    }
    if (stop::StopRequested()) {
      return EXIT_SUCCESS;
    }
  }
  for (std::size_t i = 0; i < camera_names.size(); ++i) {
    const std::string name(camera_names[i]);
    const std::string prefix = "second_bot_" + name;
    const std::string jpeg_channel = prefix + "/jpeg_buffer";
    const std::string decoded_channel = prefix + "/hardware_decoded_image";
    const std::string detections_channel =
        prefix + "/hardware_apriltag_detections";
    const std::string config_path =
        "/root/constants/second_bot/" + name + "_camera.json";

    auto disk_camera_node = std::make_shared<camera::UVCDiskCameraNode>(
        replay_paths[i], jpeg_channel, replay_offset, playback_start,
        server_start);
    control_loop.RegisterDependencyNode(disk_camera_node);

    auto jpeg_buffer_streamer_node =
        std::make_shared<streamer::JpegBufferStreamerNode>(
            jpeg_channel, "/stream", 4971 + static_cast<int>(i));
    control_loop.RegisterNode(jpeg_buffer_streamer_node);

    auto gpu_decode_node = std::make_shared<camera::NvjpegDecodeNode>(
        jpeg_channel, decoded_channel, NVJPEG_OUTPUT_Y, thread_pool);
    control_loop.RegisterNode(gpu_decode_node);
    gpu_decode_node->EnableTiming(prefix + "/hardware_decoded_image:latency");

    auto gpu_apriltag_detector_node =
        std::make_shared<apriltag::NvidiaApriltagDetectorNode>(
            decoded_channel, detections_channel, config_path, thread_pool);
    control_loop.RegisterNode(gpu_apriltag_detector_node);
    gpu_apriltag_detector_node->EnableTiming(
        prefix + "/hardware_apriltag_detections:latency");

    solver_node->AddCameraTimestamp(jpeg_channel);
    if (rio_sender) {
      rio_sender->AddCameraTimestamp(jpeg_channel);
    }
    solver_node->AddCamera(detections_channel, camera::Intrinsics{config_path},
                           camera::Extrinsics{config_path}, control_loop);
  }

  auto simulation_position_sender_node =
      std::make_shared<simulation::SimulationPositionSenderNode>("pose");
  control_loop.RegisterNode(simulation_position_sender_node);

  auto wpilog_writer = std::make_shared<logging::WPILogWriter>(
      wpilog_path, control_loop.GetLogPublications());
  control_loop.EnableWPILog(wpilog_writer);
  control_loop.Start();

  stop::WaitUntilStop();

  control_loop.Stop();
  thread_pool.Shutdown();
  wpilog_writer->Flush();

  std::fflush(nullptr);
  std::_Exit(EXIT_SUCCESS);
}
