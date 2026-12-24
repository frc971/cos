#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <wpi/units/angle.hpp>
#include <wpi/units/angular_velocity.hpp>
#include <wpi/units/length.hpp>
#include <wpi/units/velocity.hpp>

#include "control_loop/node.h"
#include "pathing/dijkstra_planner.h"
#include "pathing/spline_path_message.h"

namespace pathing {

class CommandMessage;
class PathingInputMessage;

// Footprint, search cost, and limits on spline refinement and sampling.
struct SplineSettings {
  double robot_radius_meters = 0;
  double turn_penalty = 0.3;  // meters/radian
  double preferred_clearance_meters = 0.30;
  double clearance_weight = 3.0;
  size_t max_refinement_passes = 32;
  size_t max_control_points = 4096;
  wpi::units::meter_t sample_spacing{0.02};
};

struct MotionSettings {
  // Linear acceleration limits in m/s^2.
  double max_acceleration = 1.5;
  double max_deceleration = 1.5;
  double max_lateral_acceleration = 1.5;
  wpi::units::meters_per_second_t max_translation{1};
  wpi::units::radians_per_second_t max_rotation{2};
  double heading_gain = 2;  // 1/s
  wpi::units::meter_t position_tolerance{0.05};
  wpi::units::radian_t heading_tolerance{0.05235987755982989};  // 3 degrees
};

struct SplineCommandSettings {
  MotionSettings motion;
  std::chrono::milliseconds period{20};
  std::chrono::milliseconds velocity_timeout{100};
  wpi::units::meter_t lookahead{0.5};
  std::chrono::milliseconds command_timeout{250};

  [[nodiscard]] auto IsValid() const -> bool;
};

// Fits a collision-checked spline and publishes the requested velocity.
class DijkstraSplineNode final : public control_loop::INode {
 public:
  DijkstraSplineNode(std::string_view input_channel,
                     std::string_view navgrid_channel,
                     std::string_view command_channel,
                     SplineSettings settings = {},
                     SplineCommandSettings command_settings = {});
  // Publish the fitted spline and an overlay with samples and waypoint markers.
  // Call before registering with the control loop.
  void EnableSplineDebug(std::string_view spline_channel,
                         std::string_view polyline_channel);
  auto CreateCallback()
      -> std::function<void(const control_loop::Context&)> override;
  [[nodiscard]] auto GetDependencies() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  [[nodiscard]] auto GetPublications() const
      -> const std::vector<control_loop::MessageDescriptor>& override;
  void RegisterCallback(const std::function<void(const control_loop::Context&)>&
                            callback) override;

 private:
  auto Calculate(const wpi::math::Pose2d& start, const wpi::math::Pose2d& end,
                 const DijkstraPlanner& planner) const -> SplinePathMessage;
  void CalculateCommand(const PathingInputMessage& input,
                        const DijkstraPlanner& planner,
                        SplinePathMessage& spline, CommandMessage& command,
                        std::chrono::steady_clock::time_point now);

  struct PreviousCommand {
    double vx, vy;
    std::chrono::steady_clock::time_point time;
  };
  std::optional<PreviousCommand> previous_;

  std::string input_channel_;
  std::string navgrid_channel_;
  std::string command_channel_;
  std::string spline_debug_channel_;
  std::string polyline_debug_channel_;
  std::shared_ptr<const streamer::NavgridMessage> navgrid_;
  std::unique_ptr<const DijkstraPlanner> planner_;
  SplineSettings settings_;
  SplineCommandSettings command_settings_;
  std::mutex mutex_;
  std::vector<control_loop::MessageDescriptor> dependencies_;
  std::vector<control_loop::MessageDescriptor> publications_;
  std::vector<std::function<void(const control_loop::Context&)>> callbacks_;
};

}  // namespace pathing
