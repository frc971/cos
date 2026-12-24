#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>

#include <gtest/gtest.h>
#include <wpi/nt/RawTopic.hpp>

#include "control_loop/rio_velocity.h"
#include "pathing/command_message.h"
#include "pathing/dijkstra_spline_node.h"
#include "pathing/pathing_input_message.h"

namespace pathing {
namespace {
using namespace std::chrono_literals;
using Cell = DijkstraPlanner::Cell;
using Grid = streamer::NavgridMessage;
using Status = CommandMessage::Status;

TEST(PathingTelemetry, Reads2026ChassisSpeedsWithCaptureTimestamp) {
  auto instance = wpi::nt::NetworkTableInstance::Create();
  {
    constexpr auto topic = "/DriveState/Speeds";
    auto subscriber = control_loop::SubscribeRioVelocity(instance, topic, {});
    auto publisher =
        instance.GetRawTopic(topic).Publish("struct:ChassisSpeeds");
    // Three little-endian doubles as published by the Java roboRIO.
    constexpr std::array<std::uint8_t, 24> payload{
        0, 0, 0, 0, 0, 0, 0xf0, 0x3f,   // 1.0
        0, 0, 0, 0, 0, 0, 0,    0xc0,   // -2.0
        0, 0, 0, 0, 0, 0, 0xe0, 0x3f};  // 0.5
    const auto stamp = wpi::nt::Now();
    publisher.Set(payload, stamp);
    const auto sample = subscriber.GetAtomic();
    EXPECT_EQ(sample.time, stamp);
    EXPECT_EQ(sample.value.vx.value(), 1.0);
    EXPECT_EQ(sample.value.vy.value(), -2.0);
    EXPECT_EQ(sample.value.omega.value(), 0.5);
    EXPECT_EQ(subscriber.ReadQueue().size(), 1u);
  }
  wpi::nt::NetworkTableInstance::Destroy(instance);
}

auto OpenGrid() -> Grid {
  return {6, 4, 0.2, std::vector<std::vector<bool>>(20, std::vector<bool>(30))};
}

auto Pose(double x, double y, double angle = 0) -> wpi::math::Pose2d {
  return {wpi::units::meter_t{x}, wpi::units::meter_t{y},
          wpi::math::Rotation2d{wpi::units::radian_t{angle}}};
}

TEST(PathingSearch, MatchesDijkstraWithTurnsAndClearance) {
  std::mt19937 random(971);
  for (int i = 0; i < 40; ++i) {
    auto map = OpenGrid();
    for (auto& row : map.navgrid)
      for (auto&& b : row)
        b = random() % 6 == 0;
    map.navgrid[2][2] = map.navgrid[16][27] = false;
    DijkstraPlanner planner(map, 0.3, 0.08);
    DijkstraPlanner::SearchStats astar, baseline;
    const auto a = planner.FindPath({2, 2}, {27, 16}, {}, {}, &astar);
    const auto b = planner.FindPath({2, 2}, {27, 16}, {}, {}, &baseline,
                                    DijkstraPlanner::Search::Dijkstra);
    ASSERT_EQ(a.empty(), b.empty());
    if (!a.empty()) {
      EXPECT_NEAR(astar.cost, baseline.cost, 1e-9);
    }
    EXPECT_LE(astar.expanded, baseline.expanded);
  }
}

TEST(PathingSearch, DiagonalAndBlockedCorners) {
  auto map = OpenGrid();
  DijkstraPlanner free(map, 0.3, 0, 0);
  DijkstraPlanner::SearchStats stats;
  EXPECT_EQ(free.FindPath({0, 0}, {3, 3}, {}, {}, &stats).size(), 4u);
  EXPECT_NEAR(stats.cost, 0.6 * std::numbers::sqrt2, 1e-9);
  map.navgrid[0][1] = map.navgrid[1][0] = true;
  DijkstraPlanner blocked(map);
  EXPECT_TRUE(blocked.FindPath({0, 0}, {3, 3}).empty());
  EXPECT_FALSE(blocked.IsVisible(0.1, 0.1, 0.3, 0.3));
}

TEST(PathingSearch, PreferenceDoesNotBlockTightCorridors) {
  auto map = OpenGrid();
  for (auto& row : map.navgrid)
    std::fill(row.begin(), row.end(), true);
  std::fill(map.navgrid[8].begin(), map.navgrid[8].end(), false);
  DijkstraPlanner planner(map, 0.3, 0.08);
  EXPECT_EQ(planner.FindPath({1, 8}, {28, 8}).size(), 28u);
  EXPECT_FALSE(DijkstraPlanner(map, 0.3, 0.11).IsFree({2, 8}));
}

class Harness {
 public:
  explicit Harness(Grid map = OpenGrid(), double radius = 0.08)
      : grid(std::make_shared<Grid>(std::move(map))),
        node("input", "grid", "command", {.robot_radius_meters = radius},
             {.motion = {.max_translation =
                             wpi::units::meters_per_second_t{2}}}) {
    node.EnableSplineDebug("spline", "overlay");
    input.status = PathingInputMessage::Status::Available;
    input.pose = Pose(1.1, 1.9);
    input.goal = Pose(4.9, 1.9);
    input.velocity_local_us = input.pose_local_us = input.goal_local_us =
        input.snapshot_local_us = 1000000;
  }
  auto Run(std::chrono::milliseconds dt = 20ms) -> CommandMessage {
    now += dt;
    auto ctx = std::make_shared<control_loop::ContextInternal>(
        now, nullptr, std::stop_token{}, 1);
    ctx->SetMessage("input", std::make_shared<PathingInputMessage>(input));
    ctx->SetMessage("grid", grid);
    node.CreateCallback()(ctx);
    spline = ctx->GetSharedMessage<SplinePathMessage>("spline");
    return *ctx->GetMessage<CommandMessage>("command");
  }
  std::shared_ptr<Grid> grid;
  DijkstraSplineNode node;
  std::chrono::steady_clock::time_point now{};
  PathingInputMessage input;
  std::shared_ptr<SplinePathMessage> spline;
};

TEST(PathingFollower, ClearanceSurvivesShortcutsAndFitting) {
  auto map = OpenGrid();
  for (int i = 9; i <= 20; ++i)
    map.navgrid[10][i] = true;
  Harness h(map);
  ASSERT_EQ(h.Run().status, Status::Following);
  const auto& path = *h.spline;
  EXPECT_GT(path.waypoints.size(), 2u);
  ASSERT_EQ(path.curvature.size(), path.samples.size());
  ASSERT_EQ(path.target_velocity.size(), path.samples.size());
  double peak = 0;
  for (size_t i = 0; i < path.samples.size(); ++i) {
    const auto& p = path.samples[i];
    if (p.X().value() > 2.5 && p.X().value() < 3.5) {
      EXPECT_LT(p.Y().value(), 1.8);
    }
    const double speed = path.target_velocity[i];
    peak = std::max(peak, path.curvature[i]);
    EXPECT_LE(speed * speed * path.curvature[i], 1.5 + 1e-8);
    if (i > 0) {
      const double last = path.target_velocity[i - 1];
      EXPECT_LE(std::abs(speed * speed - last * last),
                3 * p.Distance(path.samples[i - 1]).value() + 1e-8);
    }
  }
  EXPECT_GT(peak, 0.1);
  EXPECT_EQ(path.target_velocity.back(), 0);
}

TEST(PathingFollower, StartsFromRestAndLimitsReversal) {
  Harness h;
  auto c = h.Run();
  ASSERT_EQ(c.status, Status::Following);
  EXPECT_NEAR(c.vx, 0.03, 1e-6);
  h.input.velocity.vx = wpi::units::meters_per_second_t{c.vx};
  c = h.Run(10ms);
  EXPECT_NEAR(c.vx, 0.045, 1e-6);
  h.input.goal = Pose(0.5, 1.9);
  const auto reverse = h.Run();
  EXPECT_NEAR(reverse.vx, 0.015, 1e-6);
  h.input.goal = h.input.pose;
  EXPECT_EQ(h.Run().status, Status::ReachedGoal);
}

TEST(PathingFollower, RotatesMeasuredVelocityAndStopsOnBadInput) {
  Harness h;
  h.input.pose = Pose(1.1, 1.9, std::numbers::pi / 2);
  h.input.velocity.vy = wpi::units::meters_per_second_t{-1};
  EXPECT_NEAR(h.Run().vx, 1.03, 1e-6);
  for (auto stamp : {0, 899999, 1000001}) {
    h.input.velocity_local_us = stamp;
    const auto c = h.Run();
    EXPECT_EQ(c.status, Status::StaleInput);
    EXPECT_EQ(c.vx, 0);
  }
  h.input.velocity_local_us = 1000000;
  h.input.velocity = {};
  EXPECT_NEAR(h.Run().vx, 0.03, 1e-6);
  h.input.goal_local_us = 749999;
  EXPECT_EQ(h.Run().status, Status::StaleInput);
  h.input.goal_local_us = 1000000;
  h.input.velocity.vx =
      wpi::units::meters_per_second_t{std::numeric_limits<double>::quiet_NaN()};
  EXPECT_EQ(h.Run().status, Status::InvalidInput);
}

TEST(PathingFollower, BrakesAndRespectsHoldInterval) {
  Harness h;
  h.input.goal = Pose(1.2, 1.9);
  h.input.velocity.vx = wpi::units::meters_per_second_t{1};
  const auto c = h.Run();
  ASSERT_EQ(c.status, Status::Following);
  EXPECT_LE(c.vx, 0.4 + 1e-8);
  EXPECT_NEAR(h.spline->target_velocity.front(), 0.1 / 0.27, 1e-6);
  EXPECT_DOUBLE_EQ(h.spline->target_velocity.back(), 0);
}

TEST(PathingFollower, DrivesToGoalWithRepeatedReplanning) {
  Harness h;
  double x = 1.1, speed = 0, peak = 0;
  for (int cycle = 0; cycle < 400; ++cycle) {
    h.input.pose = Pose(x, 1.9);
    h.input.velocity.vx = wpi::units::meters_per_second_t{speed};
    const auto command = h.Run();
    if (command.status == Status::ReachedGoal) {
      EXPECT_GT(peak, 1.8);
      EXPECT_LE(std::abs(x - 4.9), 0.05);
      EXPECT_LE(speed, 0.21);
      return;
    }
    ASSERT_EQ(command.status, Status::Following);
    EXPECT_GE(command.vx, 0);
    EXPECT_LE(command.vx, 2);
    EXPECT_LE(std::abs(command.vx - speed), 0.030001) << x;
    speed = command.vx;
    peak = std::max(peak, speed);
    x += speed * 0.02;
  }
  FAIL() << "Did not reach goal, x=" << x;
}

TEST(PathingFollower, DrivesAroundObstacleWithClearHoldSegments) {
  auto map = OpenGrid();
  for (int y = 7; y <= 12; ++y)
    map.navgrid[y][15] = true;
  Harness h(map);
  DijkstraPlanner geometry(map, 0.3, 0.08);
  double x = 1.1, y = 1.9;
  for (int cycle = 0; cycle < 500; ++cycle) {
    h.input.pose = Pose(x, y);
    const auto command = h.Run();
    if (command.status == Status::ReachedGoal)
      return;
    ASSERT_EQ(command.status, Status::Following) << x << ", " << y;
    ASSERT_TRUE(
        geometry.IsVisible(x, y, x + command.vx * 0.25, y + command.vy * 0.25));
    h.input.velocity.vx = wpi::units::meters_per_second_t{command.vx};
    h.input.velocity.vy = wpi::units::meters_per_second_t{command.vy};
    x += command.vx * 0.02;
    y += command.vy * 0.02;
  }
  FAIL() << "Did not reach goal at " << x << ", " << y;
}

TEST(PathingFollower, BlockedRouteAndInvalidSettings) {
  auto map = OpenGrid();
  for (auto& row : map.navgrid)
    row[15] = true;
  Harness h(map);
  const auto c = h.Run();
  EXPECT_EQ(c.status, Status::NoPath);
  EXPECT_EQ(c.vx, 0);
  SplineCommandSettings settings;
  settings.motion.max_acceleration = 0;
  EXPECT_FALSE(settings.IsValid());
  settings.motion.max_acceleration = 1;
  settings.velocity_timeout = -1ms;
  EXPECT_FALSE(settings.IsValid());
  EXPECT_THROW(DijkstraPlanner(map, 0.3, 0.1, -1), std::invalid_argument);
}

TEST(PathingFollower, ShippedGridTiming) {
  Harness h(Grid::Load("constants/assets/navgrid.json"), 0.19);
  h.input.goal = Pose(2, 2);
  for (const double x : {3.0, 8.0, 14.0}) {
    h.input.pose = Pose(x, 2);
    std::vector<double> times;
    for (int i = 0; i < 20; ++i) {
      ASSERT_EQ(h.Run().status, Status::Following) << x;
      times.push_back(h.spline->planning_time.count() / 1e6);
    }
    std::sort(times.begin(), times.end());
    std::cout << "x=" << x << " expanded=" << h.spline->expanded_states
              << " search_ms=" << h.spline->search_time.count() / 1e6
              << " fit_ms=" << h.spline->fit_time.count() / 1e6
              << " p95_ms=" << times[18] << '\n';
  }
}

}  // namespace
}  // namespace pathing
