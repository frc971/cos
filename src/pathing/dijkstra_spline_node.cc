#include "pathing/dijkstra_spline_node.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "pathing/command_message.h"
#include "pathing/pathing_input_message.h"
#include "streamer/polyline_message.h"

namespace pathing {
namespace {
using CommandStatus = CommandMessage::Status;
using SplineStatus = SplinePathMessage::Status;
using Bezier = std::array<cv::Point2d, 4>;
constexpr int kCollisionDepth = 16;
constexpr size_t kMaxSamples = 100000;

struct Knot {
  wpi::math::Translation2d point;
  double along;
};

auto Point(const wpi::math::Translation2d& point) -> cv::Point2d {
  return {point.X().value(), point.Y().value()};
}

auto Translation(cv::Point2d point) -> wpi::math::Translation2d {
  return {wpi::units::meter_t{point.x}, wpi::units::meter_t{point.y}};
}

auto Controls(const wpi::math::CubicHermiteSpline& spline) -> Bezier {
  const auto& a = spline.GetInitialControlVector();
  const auto& b = spline.GetFinalControlVector();
  return {cv::Point2d{a.x[0], a.y[0]},
          cv::Point2d{a.x[0] + a.x[1] / 3, a.y[0] + a.y[1] / 3},
          cv::Point2d{b.x[0] - b.x[1] / 3, b.y[0] - b.y[1] / 3},
          cv::Point2d{b.x[0], b.y[0]}};
}

auto Split(const Bezier& b) -> std::pair<Bezier, Bezier> {
  const auto p01 = (b[0] + b[1]) * 0.5;
  const auto p12 = (b[1] + b[2]) * 0.5;
  const auto p23 = (b[2] + b[3]) * 0.5;
  const auto p012 = (p01 + p12) * 0.5;
  const auto p123 = (p12 + p23) * 0.5;
  const auto middle = (p012 + p123) * 0.5;
  return {Bezier{b[0], p01, p012, middle}, Bezier{middle, p123, p23, b[3]}};
}

// The entire curve lies inside its control hull. A free bounding box certifies
// clearance; ambiguous hulls must be subdivided, never accepted by sampling.
auto IsClear(const DijkstraPlanner& planner, const Bezier& b,
             std::span<const DijkstraPlanner::Cell> cleared, int depth = 0)
    -> bool {
  double min_x = b[0].x, max_x = b[0].x;
  double min_y = b[0].y, max_y = b[0].y;
  for (const auto& p : b) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
      return false;
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
  }
  if (planner.IsBoxFree(min_x, min_y, max_x, max_y, cleared))
    return true;
  if (depth == kCollisionDepth)
    return false;
  const auto [left, right] = Split(b);
  return IsClear(planner, left, cleared, depth + 1) &&
         IsClear(planner, right, cleared, depth + 1);
}

// Control-polygon length bounds arc length, so emitted points are at most the
// requested arc distance apart. Keep independent depth and allocation bounds.
auto Sample(const Bezier& b, double spacing,
            std::vector<wpi::math::Translation2d>& samples, int depth = 0)
    -> bool {
  double length = 0;
  for (size_t i = 1; i < b.size(); ++i)
    length += cv::norm(b[i] - b[i - 1]);
  if (!std::isfinite(length) || samples.size() >= kMaxSamples)
    return false;
  if (length <= spacing) {
    samples.push_back(Translation(b.back()));
    return true;
  }
  if (depth == 24)
    return false;
  const auto [left, right] = Split(b);
  return Sample(left, spacing, samples, depth + 1) &&
         Sample(right, spacing, samples, depth + 1);
}

// Solve a clamped cubic spline in chord-length parameter. Refinement creates
// uneven knot spacing; treating every interval as equal can keep producing
// overshoot even as points are inserted. Scale Hermite derivatives back to each
// segment's local [0, 1] parameter after solving for shared dP/ds derivatives.
auto Fit(const std::vector<Knot>& knots)
    -> std::vector<wpi::math::CubicHermiteSpline> {
  const size_t count = knots.size();
  std::vector<double> h;
  for (size_t i = 1; i < count; ++i)
    h.push_back(knots[i].point.Distance(knots[i - 1].point).value());
  std::vector<double> lower(count, 0), diagonal(count, 1), upper(count, 0);
  std::vector<cv::Point2d> rhs(count), derivative(count);
  rhs.front() = (Point(knots[1].point) - Point(knots[0].point)) * (1.2 / h[0]);
  rhs.back() = (Point(knots.back().point) - Point(knots[count - 2].point)) *
               (1.2 / h.back());
  for (size_t i = 1; i + 1 < count; ++i) {
    lower[i] = h[i];
    diagonal[i] = 2 * (h[i - 1] + h[i]);
    upper[i] = h[i - 1];
    rhs[i] = ((Point(knots[i].point) - Point(knots[i - 1].point)) *
                  (h[i] / h[i - 1]) +
              (Point(knots[i + 1].point) - Point(knots[i].point)) *
                  (h[i - 1] / h[i])) *
             3;
  }
  for (size_t i = 1; i < count; ++i) {
    const double factor = lower[i] / diagonal[i - 1];
    diagonal[i] -= factor * upper[i - 1];
    rhs[i] -= rhs[i - 1] * factor;
  }
  derivative.back() = rhs.back() / diagonal.back();
  for (size_t i = count - 1; i-- > 0;)
    derivative[i] = (rhs[i] - derivative[i + 1] * upper[i]) / diagonal[i];
  std::vector<wpi::math::CubicHermiteSpline> splines;
  for (size_t i = 0; i + 1 < count; ++i) {
    const auto a = Point(knots[i].point), b = Point(knots[i + 1].point);
    const auto da = derivative[i] * h[i], db = derivative[i + 1] * h[i];
    splines.emplace_back(wpi::util::array<double, 2>{a.x, da.x},
                         wpi::util::array<double, 2>{b.x, db.x},
                         wpi::util::array<double, 2>{a.y, da.y},
                         wpi::util::array<double, 2>{b.y, db.y});
  }
  return splines;
}

// Insert a previously omitted raw vertex, or bisect along the original route.
// Knots retain source arc positions even when the fitted curve takes shortcuts.
auto Refine(const Knot& a, const Knot& b,
            const std::vector<wpi::math::Translation2d>& raw,
            const std::vector<double>& along) -> Knot {
  const double middle = (a.along + b.along) / 2;
  size_t best = raw.size();
  double distance = std::numeric_limits<double>::infinity();
  for (size_t i = 1; i + 1 < raw.size(); ++i) {
    if (along[i] > a.along && along[i] < b.along &&
        std::abs(along[i] - middle) < distance) {
      best = i;
      distance = std::abs(along[i] - middle);
    }
  }
  if (best != raw.size())
    return {.point = raw[best], .along = along[best]};
  auto upper = std::ranges::upper_bound(along, middle);
  const size_t i =
      std::min(static_cast<size_t>(upper - along.begin()), raw.size() - 1);
  const double fraction = (middle - along[i - 1]) / (along[i] - along[i - 1]);
  return {.point = raw[i - 1] + (raw[i] - raw[i - 1]) * fraction,
          .along = middle};
}
auto SampleFit(const DijkstraPlanner& planner, double spacing,
               const std::vector<wpi::math::CubicHermiteSpline>& curves,
               std::vector<wpi::math::Translation2d>& points,
               std::vector<double>& costs) -> bool {
  points.push_back(Translation(Controls(curves.front()).front()));
  for (const auto& curve : curves) {
    const size_t first = points.size() - 1;
    if (!Sample(Controls(curve), spacing, points)) {
      points.clear();
      return false;
    }
    double cost = 0;
    for (size_t j = first + 1; j < points.size(); ++j)
      cost += planner.SegmentCost(points[j - 1], points[j]);
    costs.push_back(cost);
  }
  return true;
}

// A curve can bow toward an obstacle even when its chord is clear. Try one
// extra refinement, retaining the safe original unless the total cost falls.
void ImproveClearance(const DijkstraPlanner& planner,
                      const SplineSettings& settings,
                      std::span<const DijkstraPlanner::Cell> cleared,
                      const std::vector<Knot>& knots,
                      const std::vector<double>& along,
                      const std::vector<double>& costs,
                      SplinePathMessage& output) {
  std::vector<Knot> refined{knots.front()};
  for (size_t i = 0; i < costs.size(); ++i) {
    const auto& a = knots[i];
    const auto& b = knots[i + 1];
    if (costs[i] > planner.SegmentCost(a.point, b.point) + 0.001) {
      const auto middle = Refine(a, b, output.raw_route, along);
      if (middle.point != a.point && middle.point != b.point)
        refined.push_back(middle);
    }
    refined.push_back(b);
  }
  if (refined.size() == knots.size() ||
      refined.size() > settings.max_control_points)
    return;
  auto curves = Fit(refined);
  for (const auto& curve : curves)
    if (!IsClear(planner, Controls(curve), cleared))
      return;
  std::vector<wpi::math::Translation2d> points;
  std::vector<double> candidate;
  if (!SampleFit(planner, settings.sample_spacing.value(), curves, points,
                 candidate) ||
      std::accumulate(candidate.begin(), candidate.end(), 0.0) >=
          std::accumulate(costs.begin(), costs.end(), 0.0))
    return;
  output.samples = std::move(points);
  output.splines = std::move(curves);
  output.waypoints.clear();
  for (const auto& knot : refined)
    output.waypoints.push_back(knot.point);
  ++output.refinement_passes;
}

// Speed bounds along the sampled curve. The backward pass anticipates
// upcoming bends and the final stop, the forward pass starts at the measured
// along-track speed. Return the speed reachable one control interval ahead.
auto Profile(SplinePathMessage& path, const MotionSettings& motion,
             cv::Point2d measured, double dt, double hold_seconds) -> double {
  const auto& points = path.samples;
  const size_t n = points.size();
  auto& speed = path.target_velocity;
  speed.assign(n, motion.max_translation.value());
  path.curvature.assign(n, 0);
  speed.back() = 0;
  if (n == 1)
    return 0;

  std::vector<double> ds(n);
  for (size_t i = 1; i < n; ++i)
    ds[i] = points[i].Distance(points[i - 1]).value();
  for (size_t i = 1; i + 1 < n; ++i) {
    const auto a = Point(points[i]) - Point(points[i - 1]);
    const auto b = Point(points[i + 1]) - Point(points[i]);
    // Reciprocal circumradius of three consecutive samples.
    const double denom = ds[i] * ds[i + 1] * cv::norm(a + b);
    if (denom == 0) {
      speed[i] = 0;
      continue;
    }
    const double curvature = 2 * std::abs(a.cross(b)) / denom;
    path.curvature[i] = curvature;
    if (curvature > 0)
      speed[i] = std::min(
          speed[i], std::sqrt(motion.max_lateral_acceleration / curvature));
  }
  // Anticipate the command hold cap near the goal. Applying it only at
  // the current pose would require a sudden speed drop late in braking.
  double remaining = 0;
  for (size_t i = n - 1; i > 0; --i) {
    remaining += ds[i];
    speed[i - 1] = std::min(
        {speed[i - 1], remaining / (hold_seconds + dt),
         std::sqrt(speed[i] * speed[i] + 2 * motion.max_deceleration * ds[i])});
  }
  const double cap = speed.front();
  const auto tangent = Point(points[1]) - Point(points[0]);
  const double initial =
      ds[1] > 0 ? std::max(0.0, measured.dot(tangent) / ds[1]) : 0;
  speed.front() = std::min(cap, initial);
  for (size_t i = 1; i < n; ++i)
    speed[i] =
        std::min(speed[i], std::sqrt(speed[i - 1] * speed[i - 1] +
                                     2 * motion.max_acceleration * ds[i]));

  // Interpolate in time, including the first step from rest.
  for (size_t i = 1; i < n; ++i) {
    if (ds[i] == 0)
      continue;
    const double sum = speed[i - 1] + speed[i];
    if (sum == 0)
      return std::min(cap, motion.max_acceleration * dt);
    const double seconds = 2 * ds[i] / sum;
    if (dt <= seconds)
      return std::min(cap, std::lerp(speed[i - 1], speed[i], dt / seconds));
    dt -= seconds;
  }
  return 0;
}

}  // namespace

auto SplineCommandSettings::IsValid() const -> bool {
  const auto positive = [](double value) {
    return std::isfinite(value) && value > 0;
  };
  return period.count() > 0 && period <= command_timeout &&
         velocity_timeout.count() > 0 && positive(motion.max_acceleration) &&
         positive(motion.max_deceleration) &&
         positive(motion.max_lateral_acceleration) &&
         command_timeout.count() > 0 && positive(lookahead.value()) &&
         positive(motion.max_translation.value()) &&
         std::isfinite(motion.max_rotation.value()) &&
         motion.max_rotation.value() >= 0 && positive(motion.heading_gain) &&
         positive(motion.position_tolerance.value()) &&
         positive(motion.heading_tolerance.value());
}

DijkstraSplineNode::DijkstraSplineNode(std::string_view input_channel,
                                       std::string_view navgrid_channel,
                                       std::string_view command_channel,
                                       SplineSettings settings,
                                       SplineCommandSettings command_settings)
    : input_channel_(input_channel),
      navgrid_channel_(navgrid_channel),
      command_channel_(command_channel),
      settings_(settings),
      command_settings_(command_settings),
      dependencies_{{input_channel_, typeid(PathingInputMessage)},
                    {navgrid_channel_, typeid(streamer::NavgridMessage)}},
      publications_{{command_channel_, typeid(CommandMessage)}} {
  if (input_channel_.empty() || navgrid_channel_.empty() ||
      command_channel_.empty() || input_channel_ == navgrid_channel_ ||
      command_channel_ == input_channel_ ||
      command_channel_ == navgrid_channel_)
    throw std::invalid_argument(
        "Pathing channels must be nonempty and distinct");
  if (!command_settings_.IsValid())
    throw std::invalid_argument("Invalid spline command settings");
  if (!std::isfinite(settings.robot_radius_meters) ||
      settings.robot_radius_meters < 0 ||
      !std::isfinite(settings.preferred_clearance_meters) ||
      settings.preferred_clearance_meters < 0 ||
      !std::isfinite(settings.clearance_weight) ||
      settings.clearance_weight < 0 || !std::isfinite(settings.turn_penalty) ||
      settings.turn_penalty < 0 || settings.max_control_points < 2 ||
      !std::isfinite(settings.sample_spacing.value()) ||
      settings.sample_spacing.value() <= 0) {
    throw std::invalid_argument("Invalid spline fitting settings");
  }
}

void DijkstraSplineNode::EnableSplineDebug(std::string_view spline_channel,
                                           std::string_view polyline_channel) {
  std::scoped_lock lock(mutex_);
  const auto conflicts = [&](std::string_view channel) {
    return channel.empty() || channel == input_channel_ ||
           channel == navgrid_channel_ || channel == command_channel_;
  };
  if (conflicts(spline_channel) || conflicts(polyline_channel) ||
      spline_channel == polyline_channel)
    throw std::invalid_argument(
        "Spline debug channels must be nonempty and distinct");
  if (!spline_debug_channel_.empty()) {
    if (spline_debug_channel_ == spline_channel &&
        polyline_debug_channel_ == polyline_channel)
      return;
    throw std::logic_error("Spline debug channels are already configured");
  }
  spline_debug_channel_ = spline_channel;
  polyline_debug_channel_ = polyline_channel;
  publications_.emplace_back(spline_debug_channel_, typeid(SplinePathMessage));
  publications_.emplace_back(polyline_debug_channel_,
                             typeid(streamer::PolylineMessage));
}

auto DijkstraSplineNode::Calculate(const wpi::math::Pose2d& start,
                                   const wpi::math::Pose2d& end,
                                   const DijkstraPlanner& planner) const
    -> SplinePathMessage {
  SplinePathMessage output;
  const auto cleared = planner.BlockedStartCells(start);
  if (!planner.IsValidStartPose(start, cleared) ||
      !planner.IsValidPose(end, cleared))
    return output;
  const auto start_cell = planner.CellFor(start);
  DijkstraPlanner::SearchStats stats;
  const auto route = planner.FindPath(start_cell, planner.CellFor(end), cleared,
                                      start.Translation(), &stats);
  output.expanded_states = stats.expanded;
  output.route_cost = stats.cost;
  output.search_time = stats.elapsed;
  output.status = SplineStatus::NoPath;
  if (route.empty())
    return output;
  const auto append = [&](const wpi::math::Translation2d& point) -> void {
    if (output.raw_route.empty() ||
        point.Distance(output.raw_route.back()).value() != 0)
      output.raw_route.push_back(point);
  };
  append(start.Translation());
  // Same-cell paths need no detour through the center.
  if (route.size() > 1) {
    const size_t first = planner.IsFree(start_cell, cleared) ? 0 : 1;
    for (size_t i = first; i < route.size(); ++i)
      append(planner.Center(route[i]));
  }
  append(end.Translation());
  output.status = SplineStatus::FitFailed;
  if (output.raw_route.size() == 1) {
    const auto p = Point(output.raw_route.front());
    if (planner.IsBoxFree(p.x, p.y, p.x, p.y, cleared)) {
      output.status = SplineStatus::Ready;
      output.samples = output.waypoints = output.raw_route;
    }
    return output;
  }
  std::vector<double> along{0};
  for (size_t i = 1; i < output.raw_route.size(); ++i)
    along.push_back(
        along.back() +
        output.raw_route[i].Distance(output.raw_route[i - 1]).value());
  std::vector<double> costs{0};
  for (size_t i = 1; i < output.raw_route.size(); ++i)
    costs.push_back(costs.back() + planner.SegmentCost(output.raw_route[i - 1],
                                                       output.raw_route[i]));
  std::vector<Knot> knots{{.point = output.raw_route.front(), .along = 0}};
  for (size_t i = 0; i + 1 < output.raw_route.size();) {
    size_t next = output.raw_route.size() - 1;
    const auto a = Point(output.raw_route[i]);
    while (next > i) {
      const auto b = Point(output.raw_route[next]);
      if (planner.IsVisible(a.x, a.y, b.x, b.y, cleared) &&
          planner.SegmentCost(output.raw_route[i], output.raw_route[next]) <=
              costs[next] - costs[i] + 1e-9)
        break;
      --next;
    }
    if (next == i || knots.size() == settings_.max_control_points)
      return output;
    knots.push_back({.point = output.raw_route[next], .along = along[next]});
    i = next;
  }
  for (;;) {
    output.waypoints.clear();
    for (const auto& knot : knots)
      output.waypoints.push_back(knot.point);
    auto splines = Fit(knots);
    std::vector<bool> unsafe;
    bool clear = true;
    for (const auto& spline : splines) {
      const bool collides = !IsClear(planner, Controls(spline), cleared);
      unsafe.push_back(collides);
      clear &= !collides;
    }
    if (clear) {
      output.splines = std::move(splines);
      const auto spacing = settings_.sample_spacing.value();
      std::vector<double> segment_costs;
      if (!SampleFit(planner, spacing, output.splines, output.samples,
                     segment_costs))
        return output;
      if (settings_.clearance_weight > 0 &&
          settings_.preferred_clearance_meters > 0 &&
          output.refinement_passes < settings_.max_refinement_passes)
        ImproveClearance(planner, settings_, cleared, knots, along,
                         segment_costs, output);
      output.status = SplineStatus::Ready;
      return output;
    }
    if (output.refinement_passes >= settings_.max_refinement_passes)
      return output;
    const size_t additions = std::count(unsafe.begin(), unsafe.end(), true);
    if (additions > settings_.max_control_points - knots.size())
      return output;
    std::vector<Knot> refined{knots.front()};
    for (size_t i = 0; i < unsafe.size(); ++i) {
      if (unsafe[i]) {
        auto point = Refine(knots[i], knots[i + 1], output.raw_route, along);
        if (point.along <= knots[i].along ||
            point.along >= knots[i + 1].along ||
            point.point.Distance(knots[i].point).value() == 0 ||
            point.point.Distance(knots[i + 1].point).value() == 0)
          return output;
        refined.push_back(point);
      }
      refined.push_back(knots[i + 1]);
    }
    knots = std::move(refined);
    ++output.refinement_passes;
  }
}

void DijkstraSplineNode::CalculateCommand(
    const PathingInputMessage& input, const DijkstraPlanner& planner,
    SplinePathMessage& spline, CommandMessage& command,
    std::chrono::steady_clock::time_point now) {
  const auto& current = input.pose;
  const auto& target = input.goal;
  command.status = CommandStatus::InvalidInput;
  switch (spline.status) {
    case SplineStatus::InvalidInput:
      return;
    case SplineStatus::NoPath:
      command.status = CommandStatus::NoPath;
      return;
    case SplineStatus::FitFailed:
      command.status = CommandStatus::FitFailed;
      return;
    case SplineStatus::Ready:
      break;
  }
  const auto& motion = command_settings_.motion;
  const auto field = input.velocity.ToFieldRelative(current.Rotation());
  const cv::Point2d measured{field.vx.value(), field.vy.value()};
  if (previous_ && (now <= previous_->time ||
                    now - previous_->time > command_settings_.velocity_timeout))
    previous_.reset();
  const double dt =
      previous_
          ? std::chrono::duration<double>(now - previous_->time).count()
          : std::chrono::duration<double>(command_settings_.period).count();
  const double hold_seconds =
      std::chrono::duration<double>(command_settings_.command_timeout).count();
  const double requested = Profile(spline, motion, measured, dt, hold_seconds);
  const double heading_error =
      std::remainder(target.Rotation().Radians().value() -
                         current.Rotation().Radians().value(),
                     2 * std::numbers::pi);
  const bool at_position =
      current.Translation().Distance(target.Translation()) <=
      motion.position_tolerance;
  const bool at_heading =
      motion.max_rotation.value() == 0 ||
      std::abs(heading_error) <= motion.heading_tolerance.value();
  command.status = at_position && at_heading ? CommandStatus::ReachedGoal
                                             : CommandStatus::Following;
  if (command.status == CommandStatus::ReachedGoal)
    return;
  if (!at_position) {
    const auto cleared = planner.BlockedStartCells(current);
    const auto& samples = spline.samples;
    if (samples.size() < 2 ||
        samples.front().Distance(current.Translation()).value() > 1e-6) {
      command.status = CommandStatus::FitFailed;
      return;
    }
    double walked = 0;
    std::optional<wpi::math::Translation2d> lookahead;
    for (size_t i = 1; i < samples.size(); ++i) {
      const double length = samples[i].Distance(samples[i - 1]).value();
      if (length == 0)
        continue;
      const double distance =
          std::min(length, command_settings_.lookahead.value() - walked);
      const auto point =
          samples[i - 1] + (samples[i] - samples[i - 1]) * (distance / length);
      if (planner.IsVisible(current.X().value(), current.Y().value(),
                            point.X().value(), point.Y().value(), cleared))
        lookahead = point;
      walked += length;
      if (walked >= command_settings_.lookahead.value())
        break;
    }
    const double distance =
        lookahead ? lookahead->Distance(current.Translation()).value() : 0;
    if (distance <= 0) {
      command.status = CommandStatus::FitFailed;
      return;
    }
    const double limit =
        std::min(motion.max_translation.value(), distance / hold_seconds);
    const auto desired = (Point(*lookahead) - Point(current.Translation())) *
                         (std::min(requested, limit) / distance);
    const auto prior =
        previous_ ? cv::Point2d{previous_->vx, previous_->vy} : measured;
    const auto delta = desired - prior;
    const double change = cv::norm(delta);
    const double prior_speed = cv::norm(prior);
    const double rate = prior.dot(delta) < 0 ? motion.max_deceleration
                                             : motion.max_acceleration;
    double scale = change > rate * dt ? rate * dt / change : 1.0;
    if (prior_speed > 0) {
      const double lateral = std::abs(prior.cross(delta)) / prior_speed;
      if (lateral > motion.max_lateral_acceleration * dt)
        scale = std::min(scale, motion.max_lateral_acceleration * dt / lateral);
    }
    auto velocity = prior + delta * scale;
    // Slewing can rotate the command away from the validated lookahead.
    // The hold-distance and collision constraints take priority over comfort.
    if (cv::norm(velocity) > limit)
      velocity *= limit / cv::norm(velocity);
    const auto start = Point(current.Translation());
    const auto end = start + velocity * hold_seconds;
    if (!planner.IsVisible(start.x, start.y, end.x, end.y, cleared)) {
      command.status = CommandStatus::FitFailed;
      return;
    }
    command.vx = velocity.x;
    command.vy = velocity.y;
  }
  previous_ = PreviousCommand{command.vx, command.vy, now};
  if (!at_heading)
    command.omega =
        std::clamp(motion.heading_gain * heading_error,
                   -motion.max_rotation.value(), motion.max_rotation.value());
}

auto DijkstraSplineNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    {
      std::scoped_lock lock(mutex_);
      if (!context->Exists(input_channel_) ||
          !context->Exists(navgrid_channel_) ||
          context->Exists(command_channel_))
        return;
      const auto begin = std::chrono::steady_clock::now();
      auto navgrid =
          context->GetSharedMessage<streamer::NavgridMessage>(navgrid_channel_);
      // Publishers supply a new immutable snapshot when the grid changes.
      if (navgrid != navgrid_) {
        planner_.reset();
        navgrid_ = std::move(navgrid);
        if (navgrid_) {
          try {
            planner_ = std::make_unique<DijkstraPlanner>(
                *navgrid_, settings_.turn_penalty,
                settings_.robot_radius_meters,
                settings_.preferred_clearance_meters,
                settings_.clearance_weight);
          } catch (const std::invalid_argument&) {
            // An unavailable planner produces an InvalidInput command.
          }
        }
      }
      auto command = std::make_shared<CommandMessage>();
      const auto* input =
          context->GetMessage<PathingInputMessage>(input_channel_);
      SplinePathMessage spline;
      if (input) {
        command->input_timestamps = CommandMessage::InputTimestamps{
            .pose_server_us = input->pose_server_us,
            .goal_server_us = input->goal_server_us};
        if (input->status == PathingInputMessage::Status::Available) {
          const auto fresh = [&] {
            const auto elapsed = std::chrono::steady_clock::now() - begin;
            const auto valid = [&](std::int64_t stamp,
                                   std::chrono::milliseconds age) {
              if (stamp <= 0 || stamp > input->snapshot_local_us)
                return false;
              const auto initial_age =
                  std::chrono::microseconds(input->snapshot_local_us - stamp);
              return initial_age <= age && elapsed <= age - initial_age;
            };
            return valid(input->velocity_local_us,
                         command_settings_.velocity_timeout) &&
                   valid(input->pose_local_us,
                         command_settings_.command_timeout) &&
                   valid(input->goal_local_us,
                         command_settings_.command_timeout);
          };
          if (!fresh()) {
            command->status = CommandStatus::StaleInput;
          } else if (!planner_ || !std::isfinite(input->velocity.vx.value()) ||
                     !std::isfinite(input->velocity.vy.value())) {
            command->status = CommandStatus::InvalidInput;
          } else {
            const auto start = std::chrono::steady_clock::now();
            spline = Calculate(input->pose, input->goal, *planner_);
            spline.fit_time =
                std::chrono::steady_clock::now() - start - spline.search_time;
            if (fresh())
              CalculateCommand(*input, *planner_, spline, *command,
                               context->start);
            else
              command->status = CommandStatus::StaleInput;
          }
        }
      }

      if (command->status != CommandStatus::Following)
        previous_.reset();
      spline.planning_time = std::chrono::steady_clock::now() - begin;
      if (!spline_debug_channel_.empty()) {
        auto debug = std::make_shared<streamer::PolylineMessage>();
        if (navgrid_) {
          debug->field_size_x = navgrid_->field_size_x;
          debug->field_size_y = navgrid_->field_size_y;
        }
        debug->g = 0;
        for (const auto& point : spline.samples)
          debug->points.push_back(Point(point));
        if (spline.status == SplineStatus::Ready) {
          for (const auto& point : spline.waypoints)
            debug->markers.push_back(Point(point));
        }
        context->SetMessage(
            spline_debug_channel_,
            std::make_shared<SplinePathMessage>(std::move(spline)));
        context->SetMessage(polyline_debug_channel_, std::move(debug));
      }
      context->SetMessage(command_channel_, std::move(command));
    }
    for (const auto& callback : callbacks_)
      callback(context);
  };
}

auto DijkstraSplineNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}

auto DijkstraSplineNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}

void DijkstraSplineNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.push_back(callback);
}
}  // namespace pathing
