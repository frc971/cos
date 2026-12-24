#pragma once

#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <wpi/math/geometry/Pose2d.hpp>

#include "streamer/navgrid_message.h"

namespace pathing {

// Shared, immutable navgrid search and collision geometry for pathing nodes.
class DijkstraPlanner {
 public:
  // Zero-based column and row measured from the lower-left field corner.
  struct Cell {
    int x;
    int y;
    auto operator==(const Cell&) const -> bool = default;
  };

  struct SearchStats {
    size_t expanded = 0;
    double cost = std::numeric_limits<double>::infinity();
    std::chrono::nanoseconds elapsed{};
  };
  enum class Search { AStar, Dijkstra };

  explicit DijkstraPlanner(const streamer::NavgridMessage& navgrid,
                           double turn_penalty = 0.3,
                           double robot_radius_meters = 0,
                           double preferred_clearance_meters = 0.30,
                           double clearance_weight = 3.0);
  // Clearance-weighted length for comparing collision-free shortcuts.
  [[nodiscard]] auto SegmentCost(const wpi::math::Translation2d& a,
                                 const wpi::math::Translation2d& b) const
      -> double;
  // Returns occupied cells overlapping the measured footprint. Pass these as
  // cleared to ignore them for a single plan without changing the map.
  [[nodiscard]] auto BlockedStartCells(const wpi::math::Pose2d& pose) const
      -> std::vector<Cell>;
  // Checks the measured start position and heading, including footprint clearance.
  [[nodiscard]] auto IsValidStartPose(const wpi::math::Pose2d& pose,
                                      std::span<const Cell> cleared) const
      -> bool;
  // Checks the exact pose and the center of its containing cell.
  [[nodiscard]] auto IsValidPose(const wpi::math::Pose2d& pose,
                                 std::span<const Cell> cleared = {}) const
      -> bool;
  // CellFor requires an in-bounds pose.
  [[nodiscard]] auto CellFor(const wpi::math::Pose2d& pose) const -> Cell;
  [[nodiscard]] auto Center(Cell cell) const -> wpi::math::Translation2d;
  // Tests footprint clearance at the cell center.
  [[nodiscard]] auto IsFree(Cell cell, std::span<const Cell> cleared = {}) const
      -> bool;
  // Tests whether the footprint can traverse a straight segment in field meters.
  [[nodiscard]] auto IsVisible(double x0, double y0, double x1, double y1,
                               std::span<const Cell> cleared = {}) const
      -> bool;
  // A conservative certificate: touching blocked cells is not free.
  [[nodiscard]] auto IsBoxFree(double min_x, double min_y, double max_x,
                               double max_y,
                               std::span<const Cell> cleared = {}) const
      -> bool;
  // Returns cells from start through goal, or an empty vector if no route exists.
  // Requires in-bounds endpoints and a free goal. An optional measured start
  // position replaces the start cell center for the first edge.
  [[nodiscard]] auto FindPath(
      Cell start, Cell goal, std::span<const Cell> cleared = {},
      std::optional<wpi::math::Translation2d> start_position = std::nullopt,
      SearchStats* stats = nullptr, Search search = Search::AStar) const
      -> std::vector<Cell>;
  [[nodiscard]] auto GetGrid() const -> const streamer::NavgridMessage& {
    return grid_;
  }

 private:
  // Inclusive obstacle cell bounds for a box swept by the robot footprint.
  [[nodiscard]] auto ObstacleBounds(double min_x, double min_y, double max_x,
                                    double max_y, double extra = 0) const
      -> std::pair<Cell, Cell>;
  [[nodiscard]] auto IsOnField(const wpi::math::Pose2d& pose) const -> bool;
  auto Penalty(double clearance) const -> double;
  auto PenaltyAt(double x, double y) const -> double;

  streamer::NavgridMessage grid_;
  std::vector<std::vector<bool>> obstacles_;
  std::vector<uint8_t> free_edges_;
  std::vector<double> clearance_;
  double preferred_clearance_;
  double clearance_weight_;
  double turn_penalty_;
  double robot_radius_;
};

}  // namespace pathing
