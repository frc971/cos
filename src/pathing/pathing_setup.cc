#include "pathing/pathing_setup.h"

#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StructTopic.hpp>

#include "control_loop/control_loop.h"
#include "control_loop/rio_velocity.h"
#include "localization/robot_pose_receiver_node.h"
#include "pathing/navgrid_source_node.h"
#include "pathing/pathing_input_message.h"
#include "pathing/pose_message.h"
#include "streamer/navgrid_streamer_node.h"
#include "streamer/networktables_command_streamer_node.h"
#include "utils/json.h"

namespace pathing {
namespace {
using localization::RobotPoseMessage;
using localization::RobotPoseReceiverNode;

constexpr char kPoseSample[] = "pathing:pose_sample";
constexpr char kGoalSample[] = "pathing:goal_sample";
constexpr char kPose[] = "pathing:pose";
constexpr char kGoal[] = "pathing:goal";
constexpr char kInput[] = "pathing:input";
constexpr char kSpline[] = "pathing:spline";
constexpr char kCommand[] = "pathing:command";
constexpr char kSplineOverlay[] = "pathing:spline_overlay";

class PathingInputNode final : public control_loop::INode {
 public:
  PathingInputNode(wpi::nt::NetworkTableInstance instance,
                   std::string_view topic)
      : speeds_(control_loop::SubscribeRioVelocity(
            instance, topic, {.periodic = 0.01, .keepDuplicates = true})) {}

  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override {
    return [this](const control_loop::Context& context) {
      {
        std::scoped_lock lock(mutex_);
        if (context->Exists(kInput) || !context->IsReady(GetDependencies()))
          return;

        const auto* pose = context->GetMessage<RobotPoseMessage>(kPoseSample);
        const auto* goal = context->GetMessage<RobotPoseMessage>(kGoalSample);
        auto input = std::make_shared<PathingInputMessage>();
        const auto velocity = speeds_.GetAtomic();
        input->snapshot_local_us = wpi::nt::Now() / 1000;
        input->velocity = velocity.value;
        input->velocity_local_us =
            speeds_.GetTopic().Exists() ? velocity.time / 1000 : 0;
        input->pose = pose->pose;
        input->goal = goal->pose;
        input->pose_local_us = pose->local_us;
        input->goal_local_us = goal->local_us;
        input->pose_server_us = pose->server_us;
        input->goal_server_us = goal->server_us;
        if (pose->available && goal->available) {
          input->status = PathingInputMessage::Status::Available;
          context->SetMessage(kPose, std::make_shared<PoseMessage>(pose->pose));
          context->SetMessage(kGoal, std::make_shared<PoseMessage>(goal->pose));
        } else {
          context->SetMessage(kPose, nullptr);
          context->SetMessage(kGoal, nullptr);
        }
        context->SetMessage(kInput, std::move(input));
      }
      for (const auto& callback : callbacks_)
        callback(context);
    };
  }

  auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override {
    static const std::vector<control_loop::MessageDescriptor> dependencies{
        {kPoseSample, typeid(RobotPoseMessage)},
        {kGoalSample, typeid(RobotPoseMessage)}};
    return dependencies;
  }

  auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override {
    static const std::vector<control_loop::MessageDescriptor> publications{
        {kPose, typeid(PoseMessage)},
        {kGoal, typeid(PoseMessage)},
        {kInput, typeid(PathingInputMessage)}};
    return publications;
  }

  void RegisterCallback(const std::function<void(const control_loop::Context&)>&
                            callback) override {
    callbacks_.push_back(callback);
  }

 private:
  wpi::nt::StructSubscriber<wpi::math::ChassisVelocities> speeds_;
  std::mutex mutex_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
};

auto ReadInt(const nlohmann::json& object, const char* key) -> int {
  const auto& value = object.at(key);
  if (!value.is_number_integer())
    throw std::invalid_argument(std::string(key) + " must be an integer");
  const auto number = value.get<double>();
  if (number < std::numeric_limits<int>::min() ||
      number > std::numeric_limits<int>::max())
    throw std::invalid_argument(std::string(key) + " is out of range");
  return static_cast<int>(number);
}

}  // namespace

auto LoadPathingConfig(const std::filesystem::path& path) -> PathingConfig {
  const auto json = utils::ReadJson(path.string());
  const auto& topics = json.at("topics");
  const auto& streamer = json.at("streamer");

  PathingConfig config{
      .period = std::chrono::milliseconds(ReadInt(json, "period_ms")),
      .navgrid_path = json.at("navgrid").get<std::string>(),
      .pose_topic = topics.at("pose").get<std::string>(),
      .goal_topic = topics.at("goal").get<std::string>(),
      .velocity_topic = topics.value("velocity", "/DriveState/Speeds"),
      .command_topic = topics.at("command").get<std::string>(),
      .stream_navgrid = streamer.at("enabled").get<bool>(),
      .streamer_port = ReadInt(streamer, "port"),
      .field_image_path = streamer.at("field_image").get<std::string>(),
      .spline = {},
      .command = {}};
  config.spline.robot_radius_meters = json.at("robot_radius_m").get<double>();
  config.spline.turn_penalty = json.at("turn_penalty").get<double>();
  config.spline.preferred_clearance_meters = json.value(
      "preferred_clearance_m", config.spline.preferred_clearance_meters);
  config.spline.clearance_weight =
      json.value("clearance_weight", config.spline.clearance_weight);
  auto& motion = config.command.motion;
  motion.max_acceleration =
      json.value("max_acceleration_mps2", motion.max_acceleration);
  motion.max_deceleration =
      json.value("max_deceleration_mps2", motion.max_deceleration);
  motion.max_lateral_acceleration = json.value("max_lateral_acceleration_mps2",
                                               motion.max_lateral_acceleration);
  config.command.period = config.period;
  if (json.contains("velocity_timeout_ms"))
    config.command.velocity_timeout =
        std::chrono::milliseconds(ReadInt(json, "velocity_timeout_ms"));
  config.command.command_timeout =
      std::chrono::milliseconds(ReadInt(json, "command_timeout_ms"));
  config.command.lookahead =
      wpi::units::meter_t{json.at("lookahead_m").get<double>()};
  config.command.motion.max_translation = wpi::units::meters_per_second_t{
      json.at("max_translation_mps").get<double>()};
  config.command.motion.max_rotation = wpi::units::radians_per_second_t{
      json.at("max_rotation_radps").get<double>()};
  return config;
}

auto ConfigurePathing(control_loop::ControlLoop& loop,
                      const PathingConfig& config)
    -> std::shared_ptr<streamer::NetworkTablesCommandStreamerNode> {
  const auto period = config.period;
  const auto& pose_topic = config.pose_topic;
  const auto& goal_topic = config.goal_topic;
  const auto& command_topic = config.command_topic;
  const int port = config.streamer_port;
  if (config.stream_navgrid && (port < 1 || port > 65535))
    throw std::invalid_argument(
        "Navgrid streamer port must be between 1 and 65535");
  if (period.count() <= 0 || period > config.command.command_timeout ||
      !config.command.IsValid())
    throw std::invalid_argument("Invalid NetworkTables pathing settings");
  if (!config.velocity_topic.starts_with('/') ||
      config.velocity_topic == pose_topic ||
      config.velocity_topic == goal_topic ||
      config.velocity_topic == command_topic)
    throw std::invalid_argument("Invalid velocity topic");
  if (pose_topic.empty() || goal_topic.empty() || command_topic.empty() ||
      pose_topic.front() != '/' || goal_topic.front() != '/' ||
      command_topic.front() != '/' || pose_topic == goal_topic ||
      command_topic == pose_topic || command_topic == goal_topic)
    throw std::invalid_argument(
        "Pathing NT topics must be absolute and distinct");

  const auto navgrid = streamer::NavgridMessage::Load(config.navgrid_path);
  const auto instance = wpi::nt::NetworkTableInstance::GetDefault();
  auto spline = std::make_shared<DijkstraSplineNode>(
      kInput, NavgridSourceNode::kNavgrid, kCommand, config.spline,
      config.command);
  auto output = std::make_shared<streamer::NetworkTablesCommandStreamerNode>(
      kCommand, command_topic, period, instance);

  loop.SetMaxContext(1);
  loop.RegisterDependencyNode(std::make_shared<NavgridSourceNode>(navgrid));
  loop.RegisterDependencyNode(std::make_shared<RobotPoseReceiverNode>(
      instance, pose_topic, kPoseSample, period));
  loop.RegisterDependencyNode(std::make_shared<RobotPoseReceiverNode>(
      instance, goal_topic, kGoalSample, period));
  loop.RegisterNode(
      std::make_shared<PathingInputNode>(instance, config.velocity_topic));
  loop.RegisterNode(spline);
  loop.RegisterNode(output);
  if (config.stream_navgrid) {
    spline->EnableSplineDebug(kSpline, kSplineOverlay);
    auto navgrid_streamer = std::make_shared<streamer::NavgridStreamerNode>(
        "/navgrid", port, config.field_image_path);
    navgrid_streamer->AddPathingInputs(NavgridSourceNode::kNavgrid, kSpline,
                                       kInput, kPose, kCommand);
    navgrid_streamer->AddPolyline(kSplineOverlay);
    loop.RegisterNode(navgrid_streamer);
  }
  return output;
}

}  // namespace pathing
