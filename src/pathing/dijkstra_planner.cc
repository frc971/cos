#include "pathing/dijkstra_planner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <queue>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace pathing {
namespace {
// Counterclockwise travel directions; adjacent entries differ by 45 degrees.
constexpr std::array<std::pair<int, int>, 8> kDirections{
    {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}}};
constexpr int kNoDirection = 8;
constexpr int kStatesPerCell = 9;

}  // namespace

DijkstraPlanner::DijkstraPlanner(const streamer::NavgridMessage& navgrid,
                                 double turn_penalty,
                                 double robot_radius_meters,
                                 double preferred_clearance_meters,
                                 double clearance_weight)
    : grid_(navgrid),
      obstacles_(grid_.navgrid),
      preferred_clearance_(preferred_clearance_meters),
      clearance_weight_(clearance_weight),
      turn_penalty_(turn_penalty),
      robot_radius_(robot_radius_meters) {
  if (!std::isfinite(preferred_clearance_) || preferred_clearance_ < 0 ||
      !std::isfinite(clearance_weight_) || clearance_weight_ < 0)
    throw std::invalid_argument("Invalid clearance settings");
  if (!std::isfinite(robot_radius_) || robot_radius_ < 0) {
    throw std::invalid_argument("Robot radius must be finite and nonnegative");
  }
  if (!std::isfinite(turn_penalty) || turn_penalty < 0) {
    throw std::invalid_argument("Turn penalty must be finite and nonnegative");
  }
  if (!std::isfinite(grid_.field_size_x) || grid_.field_size_x <= 0 ||
      !std::isfinite(grid_.field_size_y) || grid_.field_size_y <= 0 ||
      !std::isfinite(grid_.node_size_meters) || grid_.node_size_meters <= 0 ||
      grid_.navgrid.empty() || grid_.navgrid.front().empty()) {
    throw std::invalid_argument("Invalid navgrid dimensions");
  }
  const auto width = grid_.navgrid.front().size();
  for (const auto& row : grid_.navgrid) {
    if (row.size() != width) {
      throw std::invalid_argument("Navgrid must be rectangular");
    }
  }
  if (width != std::ceil(grid_.field_size_x / grid_.node_size_meters) ||
      grid_.navgrid.size() !=
          std::ceil(grid_.field_size_y / grid_.node_size_meters) ||
      width * static_cast<double>(grid_.navgrid.size()) >
          std::numeric_limits<int>::max() / kStatesPerCell) {
    throw std::invalid_argument(
        "Navgrid dimensions do not match field coverage");
  }
  // Distances beyond the preferred margin all have the same zero penalty.
  // Leave hard collision decisions to the exact footprint tests below.
  if (preferred_clearance_ > 0 && clearance_weight_ > 0) {
    const double size = grid_.node_size_meters;
    clearance_.reserve(width * grid_.navgrid.size());
    for (int y = 0; y < static_cast<int>(grid_.navgrid.size()); ++y) {
      for (int x = 0; x < static_cast<int>(width); ++x) {
        const auto p = Center({x, y});
        const double px = p.X().value(), py = p.Y().value();
        double nearest =
            std::min({px, py, grid_.field_size_x - px, grid_.field_size_y - py,
                      robot_radius_ + preferred_clearance_});
        const auto [first, last] =
            ObstacleBounds(px, py, px, py, preferred_clearance_);
        for (int j = first.y; j <= last.y; ++j) {
          for (int i = first.x; i <= last.x; ++i) {
            if (!obstacles_[j][i])
              continue;
            const double dx =
                std::max({i * size - px, px - (i + 1) * size, 0.0});
            const double dy =
                std::max({j * size - py, py - (j + 1) * size, 0.0});
            nearest = std::min(nearest, std::hypot(dx, dy));
          }
        }
        clearance_.push_back(std::max(0.0, nearest - robot_radius_));
      }
    }
  }
  if (robot_radius_ > 0) {
    for (int y = 0; y < static_cast<int>(grid_.navgrid.size()); ++y) {
      for (int x = 0; x < static_cast<int>(width); ++x) {
        const auto center = Center({x, y});
        grid_.navgrid[y][x] =
            !IsBoxFree(center.X().value(), center.Y().value(),
                       center.X().value(), center.Y().value());
      }
    }
    // Geometry is immutable. Cache swept-footprint checks once instead of
    // repeating them for every incoming-direction state in every search.
    free_edges_.resize(width * grid_.navgrid.size(), 0);
    for (int y = 0; y < static_cast<int>(grid_.navgrid.size()); ++y) {
      for (int x = 0; x < static_cast<int>(width); ++x) {
        if (!IsFree({x, y}))
          continue;
        const auto a = Center({x, y});
        for (int direction = 0; direction < kNoDirection; ++direction) {
          const auto [dx, dy] = kDirections[direction];
          if (!IsFree({x + dx, y + dy}))
            continue;
          const auto b = Center({x + dx, y + dy});
          if (IsVisible(a.X().value(), a.Y().value(), b.X().value(),
                        b.Y().value()))
            free_edges_[y * width + x] |= uint8_t{1} << direction;
        }
      }
    }
  }
}

auto DijkstraPlanner::IsOnField(const wpi::math::Pose2d& pose) const -> bool {
  return pose.X().value() >= 0 && pose.X().value() < grid_.field_size_x &&
         pose.Y().value() >= 0 && pose.Y().value() < grid_.field_size_y;
}

auto DijkstraPlanner::ObstacleBounds(double min_x, double min_y, double max_x,
                                     double max_y, double extra) const
    -> std::pair<Cell, Cell> {
  const double radius = robot_radius_ + extra;
  const double size = grid_.node_size_meters;
  // Keep a guard cell on each side so rounding at grid lines cannot exclude
  // an obstacle that just touches the closed footprint.
  const auto index = [size](double coordinate, int offset, int count) {
    return static_cast<int>(std::clamp(coordinate / size + offset, 0.0,
                                       static_cast<double>(count - 1)));
  };
  const int width = static_cast<int>(obstacles_.front().size());
  const int height = static_cast<int>(obstacles_.size());
  return {{index(min_x - radius, -1, width), index(min_y - radius, -1, height)},
          {index(max_x + radius, 1, width), index(max_y + radius, 1, height)}};
}

auto DijkstraPlanner::BlockedStartCells(const wpi::math::Pose2d& pose) const
    -> std::vector<Cell> {
  if (!IsOnField(pose))
    return {};
  if (robot_radius_ == 0) {
    const auto cell = CellFor(pose);
    if (obstacles_[cell.y][cell.x])
      return {cell};
    return {};
  }
  const double px = pose.X().value(), py = pose.Y().value();
  const double size = grid_.node_size_meters;
  std::vector<Cell> cleared;
  const auto [first, last] = ObstacleBounds(px, py, px, py);
  for (int y = first.y; y <= last.y; ++y) {
    for (int x = first.x; x <= last.x; ++x) {
      if (!obstacles_[y][x])
        continue;
      const double dx = std::max({x * size - px, px - (x + 1) * size, 0.0});
      const double dy = std::max({y * size - py, py - (y + 1) * size, 0.0});
      if (std::hypot(dx, dy) <= robot_radius_)
        cleared.push_back({x, y});
    }
  }
  return cleared;
}

auto DijkstraPlanner::IsValidStartPose(const wpi::math::Pose2d& pose,
                                       std::span<const Cell> cleared) const
    -> bool {
  return IsOnField(pose) && std::isfinite(pose.Rotation().Radians().value()) &&
         (robot_radius_ == 0 ||
          IsBoxFree(pose.X().value(), pose.Y().value(), pose.X().value(),
                    pose.Y().value(), cleared));
}

auto DijkstraPlanner::IsValidPose(const wpi::math::Pose2d& pose,
                                  std::span<const Cell> cleared) const -> bool {
  return IsOnField(pose) && std::isfinite(pose.Rotation().Radians().value()) &&
         IsFree(CellFor(pose), cleared) &&
         (robot_radius_ == 0 ||
          IsBoxFree(pose.X().value(), pose.Y().value(), pose.X().value(),
                    pose.Y().value(), cleared));
}

auto DijkstraPlanner::CellFor(const wpi::math::Pose2d& pose) const -> Cell {
  return {.x = static_cast<int>(pose.X().value() / grid_.node_size_meters),
          .y = static_cast<int>(pose.Y().value() / grid_.node_size_meters)};
}

auto DijkstraPlanner::Center(Cell cell) const -> wpi::math::Translation2d {
  const double size = grid_.node_size_meters;
  return {wpi::units::meter_t{(cell.x * size + std::min((cell.x + 1) * size,
                                                        grid_.field_size_x)) /
                              2},
          wpi::units::meter_t{(cell.y * size + std::min((cell.y + 1) * size,
                                                        grid_.field_size_y)) /
                              2}};
}

auto DijkstraPlanner::IsBoxFree(double min_x, double min_y, double max_x,
                                double max_y,
                                std::span<const Cell> cleared) const -> bool {
  if (!std::isfinite(min_x) || !std::isfinite(min_y) || !std::isfinite(max_x) ||
      !std::isfinite(max_y) || min_x < robot_radius_ || min_y < robot_radius_ ||
      max_x + robot_radius_ >= grid_.field_size_x ||
      max_y + robot_radius_ >= grid_.field_size_y || min_x > max_x ||
      min_y > max_y) {
    return false;
  }
  const double size = grid_.node_size_meters;
  const auto [first, last] = ObstacleBounds(min_x, min_y, max_x, max_y);
  for (int y = first.y; y <= last.y; ++y) {
    for (int x = first.x; x <= last.x; ++x) {
      if (!obstacles_[y][x] ||
          std::ranges::find(cleared, Cell{x, y}) != cleared.end())
        continue;
      const double dx =
          std::max({x * size - max_x, min_x - (x + 1) * size, 0.0});
      const double dy =
          std::max({y * size - max_y, min_y - (y + 1) * size, 0.0});
      if (std::hypot(dx, dy) <= robot_radius_) {
        return false;
      }
    }
  }
  return true;
}

auto DijkstraPlanner::IsFree(Cell cell, std::span<const Cell> cleared) const
    -> bool {
  if (cell.x < 0 || cell.y < 0 ||
      cell.x >= static_cast<int>(grid_.navgrid.front().size()) ||
      cell.y >= static_cast<int>(grid_.navgrid.size()))
    return false;
  if (!grid_.navgrid[cell.y][cell.x])
    return true;
  if (cleared.empty())
    return false;
  if (robot_radius_ == 0)
    return std::ranges::find(cleared, cell) != cleared.end();
  const auto center = Center(cell);
  return IsBoxFree(center.X().value(), center.Y().value(), center.X().value(),
                   center.Y().value(), cleared);
}

// Closed rectangle intersection deliberately rejects touching blocked corners.
auto DijkstraPlanner::IsVisible(double x0, double y0, double x1, double y1,
                                std::span<const Cell> cleared) const -> bool {
  if (robot_radius_ > 0 && (!IsBoxFree(x0, y0, x0, y0, cleared) ||
                            !IsBoxFree(x1, y1, x1, y1, cleared)))
    return false;
  const double size = grid_.node_size_meters;
  if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) ||
      !std::isfinite(y1))
    return false;
  const auto [first, last] = ObstacleBounds(std::min(x0, x1), std::min(y0, y1),
                                            std::max(x0, x1), std::max(y0, y1));
  for (int y = first.y; y <= last.y; ++y) {
    for (int x = first.x; x <= last.x; ++x) {
      if (!obstacles_[y][x] ||
          std::ranges::find(cleared, Cell{x, y}) != cleared.end())
        continue;
      double lo = 0, hi = 1;
      const auto clip = [&](double origin, double delta, double minimum,
                            double maximum) -> bool {
        if (delta == 0)
          return origin >= minimum && origin <= maximum;
        double a = (minimum - origin) / delta;
        double b = (maximum - origin) / delta;
        if (a > b)
          std::swap(a, b);
        lo = std::max(lo, a);
        hi = std::min(hi, b);
        return lo <= hi;
      };
      if (clip(x0, x1 - x0, x * size, (x + 1) * size) &&
          clip(y0, y1 - y0, y * size, (y + 1) * size))
        return false;
      if (robot_radius_ > 0) {
        // Endpoint-to-box and corner-to-segment distances cover the closest
        // pair between a segment and a disjoint axis-aligned obstacle box.
        const auto endpoint_distance = [&](double px, double py) {
          return std::hypot(
              std::max({x * size - px, px - (x + 1) * size, 0.0}),
              std::max({y * size - py, py - (y + 1) * size, 0.0}));
        };
        double distance =
            std::min(endpoint_distance(x0, y0), endpoint_distance(x1, y1));
        const double dx = x1 - x0, dy = y1 - y0;
        const double length_squared = dx * dx + dy * dy;
        for (int corner_y = y; corner_y <= y + 1; ++corner_y) {
          for (int corner_x = x; corner_x <= x + 1; ++corner_x) {
            const double px = corner_x * size, py = corner_y * size;
            const double t =
                length_squared == 0
                    ? 0
                    : std::clamp(
                          ((px - x0) * dx + (py - y0) * dy) / length_squared,
                          0.0, 1.0);
            distance = std::min(
                distance, std::hypot(px - (x0 + t * dx), py - (y0 + t * dy)));
          }
        }
        if (distance <= robot_radius_)
          return false;
      }
    }
  }
  return true;
}

auto DijkstraPlanner::Penalty(double clearance) const -> double {
  const double deficit = std::max(0.0, 1 - clearance / preferred_clearance_);
  return clearance_weight_ * deficit * deficit;
}

auto DijkstraPlanner::PenaltyAt(double x, double y) const -> double {
  const int width = static_cast<int>(grid_.navgrid.front().size());
  const int height = static_cast<int>(grid_.navgrid.size());
  const double u =
      std::clamp(x / grid_.node_size_meters - 0.5, 0.0, width - 1.0);
  const double v =
      std::clamp(y / grid_.node_size_meters - 0.5, 0.0, height - 1.0);
  const int i = static_cast<int>(u), j = static_cast<int>(v);
  const auto row = [&](int r) {
    return std::lerp(
        Penalty(clearance_[r * width + i]),
        Penalty(clearance_[r * width + std::min(i + 1, width - 1)]), u - i);
  };
  return std::lerp(row(j), row(std::min(j + 1, height - 1)), v - j);
}

auto DijkstraPlanner::SegmentCost(const wpi::math::Translation2d& a,
                                  const wpi::math::Translation2d& b) const
    -> double {
  const double length = a.Distance(b).value();
  if (clearance_.empty() || length == 0)
    return length;
  const int steps = std::max(
      1, static_cast<int>(std::ceil(2 * length / grid_.node_size_meters)));
  double cost = 0;
  for (int i = 0; i < steps; ++i) {
    const double t = (i + 0.5) / steps;
    cost += 1 + PenaltyAt(std::lerp(a.X().value(), b.X().value(), t),
                          std::lerp(a.Y().value(), b.Y().value(), t));
  }
  return length * cost / steps;
}

auto DijkstraPlanner::FindPath(
    Cell start, Cell goal, std::span<const Cell> cleared,
    std::optional<wpi::math::Translation2d> start_position, SearchStats* stats,
    Search search) const -> std::vector<Cell> {
  const int width = static_cast<int>(grid_.navgrid.front().size());
  const auto begin = std::chrono::steady_clock::now();
  size_t expanded = 0;
  // Octile distance ignores turns and nonnegative clearance penalties.
  const auto heuristic = [&](Cell cell) {
    if (search == Search::Dijkstra)
      return 0.0;
    const int dx = std::abs(cell.x - goal.x), dy = std::abs(cell.y - goal.y);
    return grid_.node_size_meters *
           (std::max(dx, dy) + (std::numbers::sqrt2 - 1) * std::min(dx, dy));
  };
  const int count = width * static_cast<int>(grid_.navgrid.size());
  // A cell reached from different directions can have different future costs.
  // Keep independent distances and parents for each incoming direction.
  const int source =
      (start.y * width + start.x) * kStatesPerCell + kNoDirection;
  const int target = goal.y * width + goal.x;
  // The measured pose can have clearance even when its cell center does not.
  const bool use_start_position = start_position && !IsFree(start, cleared);
  std::vector<double> distance(count * kStatesPerCell,
                               std::numeric_limits<double>::infinity());
  std::vector<int> parent(count * kStatesPerCell, -1);
  using Entry = std::tuple<double, double, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
  distance[source] = 0;
  queue.emplace(heuristic(start), 0, source);
  int destination = -1;
  while (!queue.empty()) {
    const auto [priority, cost, state] = queue.top();
    queue.pop();
    if (cost > distance[state])
      continue;
    ++expanded;
    const int index = state / kStatesPerCell;
    const int incoming = state % kStatesPerCell;
    if (index == target) {
      destination = state;
      break;
    }
    const Cell cell{.x = index % width, .y = index / width};
    for (int direction = 0; direction < kNoDirection; ++direction) {
      const auto [dx, dy] = kDirections[direction];
      const Cell next{.x = cell.x + dx, .y = cell.y + dy};
      if (!IsFree(next, cleared))
        continue;
      if (dx != 0 && dy != 0 &&
          (!IsFree({.x = cell.x + dx, .y = cell.y}, cleared) ||
           !IsFree({.x = cell.x, .y = cell.y + dy}, cleared)))
        continue;
      if (state == source && use_start_position) {
        const auto b = Center(next);
        if (!IsVisible(start_position->X().value(), start_position->Y().value(),
                       b.X().value(), b.Y().value(), cleared))
          continue;
      } else if (robot_radius_ > 0 &&
                 !(free_edges_[index] & (uint8_t{1} << direction))) {
        if (cleared.empty())
          continue;
        // Removing an obstacle can open previously blocked edges.
        const auto a = Center(cell);
        const auto b = Center(next);
        if (!IsVisible(a.X().value(), a.Y().value(), b.X().value(),
                       b.Y().value(), cleared))
          continue;
      }
      double turn_cost = 0;
      if (incoming != kNoDirection) {
        const int difference = std::abs(direction - incoming);
        const int turns = std::min(difference, kNoDirection - difference);
        turn_cost = turn_penalty_ * (turns * std::numbers::pi / 4);
      }
      const int neighbor =
          (next.y * width + next.x) * kStatesPerCell + direction;
      double length =
          (dx && dy ? std::numbers::sqrt2 : 1) * grid_.node_size_meters;
      if (!clearance_.empty()) {
        length *= 1 + 0.5 * (Penalty(clearance_[index]) +
                             Penalty(clearance_[next.y * width + next.x]));
      }
      const double next_cost = cost + length + turn_cost;
      if (next_cost < distance[neighbor]) {
        distance[neighbor] = next_cost;
        parent[neighbor] = state;
        queue.emplace(next_cost + heuristic(next), next_cost, neighbor);
      }
    }
  }
  if (stats) {
    stats->expanded = expanded;
    stats->cost = destination == -1 ? std::numeric_limits<double>::infinity()
                                    : distance[destination];
    stats->elapsed = std::chrono::steady_clock::now() - begin;
  }
  if (destination == -1)
    return {};
  std::vector<Cell> route;
  for (int state = destination; state != -1; state = parent[state]) {
    const int index = state / kStatesPerCell;
    route.push_back({.x = index % width, .y = index / width});
  }
  std::ranges::reverse(route);
  return route;
}

}  // namespace pathing
