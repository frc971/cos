#pragma once

#include <chrono>
#include <cstddef>
#include <vector>

#include <wpi/math/geometry/Translation2d.hpp>
#include <wpi/math/spline/CubicHermiteSpline.hpp>

#include "control_loop/message.h"

namespace pathing {

// Field-relative route geometry. Only Ready indicates a usable fit.
class SplinePathMessage final : public control_loop::IMessage {
 public:
  enum class Status { Ready, InvalidInput, NoPath, FitFailed };

  auto GetType() -> const std::type_info& override {
    return typeid(SplinePathMessage);
  }
  auto GetSize() -> size_t override {
    return sizeof(*this) +
           (raw_route.size() + waypoints.size() + samples.size()) *
               sizeof(wpi::math::Translation2d) +
           (curvature.size() + target_velocity.size()) * sizeof(double) +
           splines.size() * sizeof(wpi::math::CubicHermiteSpline);
  }

  Status status = Status::InvalidInput;
  // Grid route before visibility simplification. Retained if fitting fails.
  std::vector<wpi::math::Translation2d> raw_route;
  // Interpolation knots, including any points inserted during refinement.
  std::vector<wpi::math::Translation2d> waypoints;
  // Evaluate segment i at t in [0, 1]; rotations are travel tangents.
  // Joins are C2 in cumulative waypoint-chord length, not segment index.
  std::vector<wpi::math::CubicHermiteSpline> splines;
  // Ordered points along the fitted curve for rendering.
  std::vector<wpi::math::Translation2d> samples;
  // One unsigned curvature (1/m) and speed (m/s) per sample.
  std::vector<double> curvature;
  std::vector<double> target_velocity;
  size_t expanded_states = 0;
  double route_cost = 0;
  std::chrono::nanoseconds search_time{};
  std::chrono::nanoseconds fit_time{};
  std::chrono::nanoseconds planning_time{};
  size_t refinement_passes = 0;
};

}  // namespace pathing
