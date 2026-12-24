#include "lidar/l2_deskew_node.h"

#include <cmath>
#include <limits>

#include "gtest/gtest.h"

namespace lidar {
namespace {

auto Scan(double yaw_rate = 0) -> L2LidarMessage {
  L2LidarMessage scan(unilidar_sdk2::PointCloudUnitree{});
  scan.device_stamp = 5;
  scan.local_stamp = 100;
  scan.imu_origin = {0.25, 0, 0};
  for (int i = -1; i <= 5; ++i)
    scan.imu_samples.push_back({5 + i * 0.01, {0, 0, yaw_rate}});
  for (float time : {0.04f, 0.0f, 0.015f})
    scan.cloud.points.push_back({1, 0, 2, 10, time, 0});
  return scan;
}

TEST(L2Deskew, TranslatesUnsortedPointsAndHoldsRecentSpeed) {
  const auto input = Scan();
  const VelocitySample speeds[] = {
      {99.995, {2, -1}}, {100.015, {2, -1}}, {100.03, {2, -1}}};
  const auto output = Deskew(input, speeds);
  ASSERT_TRUE(output);
  EXPECT_TRUE(output->translation_deskewed);
  for (const auto& point : output->cloud.points) {
    EXPECT_NEAR(point.x, 1 + 2 * point.time, 1e-6);
    EXPECT_NEAR(point.y, -point.time, 1e-6);
    EXPECT_EQ(point.z, 2);
  }
  EXPECT_EQ(input.cloud.points.front().x, 1);
}

TEST(L2Deskew, InterpolatesAcceleratingMotionAtScanAndPointBoundaries) {
  // v(t) = 1 + 10t, with t measured from scan start.
  const VelocitySample speeds[] = {{99.99, {0.9, 0}},
                                   {100.01, {1.1, 0}},
                                   {100.03, {1.3, 0}},
                                   {100.05, {1.5, 0}}};
  const auto output = Deskew(Scan(), speeds);
  ASSERT_TRUE(output);
  EXPECT_TRUE(output->translation_deskewed);
  for (const auto& point : output->cloud.points)
    EXPECT_NEAR(point.x, 1 + point.time + 5 * point.time * point.time, 1e-6);
}

TEST(L2Deskew, IntegratesTurningRobotAboutDrivetrainOrigin) {
  const VelocitySample speeds[] = {{100, {1, 0}},
                                   {100.01, {1, 0}},
                                   {100.02, {1, 0}},
                                   {100.03, {1, 0}},
                                   {100.04, {1, 0}}};
  const auto output = Deskew(Scan(4), speeds);
  ASSERT_TRUE(output);
  EXPECT_TRUE(output->translation_deskewed);
  for (const auto& point : output->cloud.points) {
    const double angle = 4 * point.time;
    EXPECT_NEAR(point.x, std::cos(angle) + std::sin(angle) / 4, 1e-5);
    EXPECT_NEAR(point.y, std::sin(angle) + (1 - std::cos(angle)) / 4, 1e-5);
  }
}

TEST(L2Deskew, UnusableVelocityFallsBackForEntireScan) {
  const auto input = Scan(4);
  const std::vector<std::vector<VelocitySample>> cases{
      {},
      {{100, {1, 0}}, {100.01, {1, 0}}},
      {{100.01, {1, 0}}, {100.03, {1, 0}}},
      {{100, {1, 0}}, {100.03, {1, 0}}, {100.04, {1, 0}}},
      {{100, {1, 0}}, {100.02, {std::numeric_limits<double>::quiet_NaN(), 0}}}};
  for (const auto& speeds : cases) {
    const auto output = Deskew(input, speeds);
    ASSERT_TRUE(output);
    EXPECT_FALSE(output->translation_deskewed);
    for (const auto& point : output->cloud.points) {
      const double angle = 4 * point.time;
      EXPECT_NEAR(point.x, 0.25 + 0.75 * std::cos(angle), 1e-6);
      EXPECT_NEAR(point.y, 0.75 * std::sin(angle), 1e-6);
    }
  }
}

TEST(L2Deskew, RejectsIncompleteImuCoverageEvenWithVelocity) {
  auto scan = Scan();
  scan.imu_samples.resize(3);
  const VelocitySample speeds[] = {{100, {1, 0}}, {100.02, {1, 0}}};
  EXPECT_FALSE(Deskew(scan, speeds));
}

}  // namespace
}  // namespace lidar
