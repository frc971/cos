#include "localization/solver_common.h"

#include <numbers>
#include <limits>

#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/math/geometry/Rotation3d.hpp>
#include <gtest/gtest.h>

namespace {

auto Pose(double x, double y, double z, double roll = 0.0,
          double pitch = 0.0, double yaw = 0.0) -> wpi::math::Pose3d {
  return wpi::math::Pose3d{
      wpi::units::meter_t{x}, wpi::units::meter_t{y}, wpi::units::meter_t{z},
      wpi::math::Rotation3d{wpi::units::radian_t{roll}, wpi::units::radian_t{pitch},
                      wpi::units::radian_t{yaw}}};
}

TEST(SolverCommonTest, AcceptsGroundRobotPose) {
  EXPECT_FALSE(localization::PoseOffField(Pose(8.0, 4.0, 0.0)));
  EXPECT_FALSE(localization::PoseOffField(
      Pose(8.0, 4.0, 0.19, std::numbers::pi / 12.1,
           -std::numbers::pi / 12.1, std::numbers::pi)));
}

TEST(SolverCommonTest, RejectsInvalidHeight) {
  EXPECT_TRUE(localization::PoseOffField(Pose(8.0, 4.0, 0.21)));
  EXPECT_TRUE(localization::PoseOffField(Pose(8.0, 4.0, -0.21)));
}

TEST(SolverCommonTest, RejectsInvalidRollOrPitch) {
  constexpr double kInvalidTilt = std::numbers::pi / 12.0 + 0.01;
  EXPECT_TRUE(localization::PoseOffField(Pose(8.0, 4.0, 0.0, kInvalidTilt)));
  EXPECT_TRUE(localization::PoseOffField(Pose(8.0, 4.0, 0.0, -kInvalidTilt)));
  EXPECT_TRUE(
      localization::PoseOffField(Pose(8.0, 4.0, 0.0, 0.0, kInvalidTilt)));
  EXPECT_TRUE(
      localization::PoseOffField(Pose(8.0, 4.0, 0.0, 0.0, -kInvalidTilt)));
}

TEST(SolverCommonTest, StillRejectsPositionsOutsideField) {
  EXPECT_TRUE(localization::PoseOffField(Pose(-0.21, 4.0, 0.0)));
  EXPECT_TRUE(localization::PoseOffField(Pose(16.75, 4.0, 0.0)));
  EXPECT_TRUE(localization::PoseOffField(Pose(8.0, -0.21, 0.0)));
  EXPECT_TRUE(localization::PoseOffField(Pose(8.0, 8.21, 0.0)));
}

TEST(SolverCommonTest, RejectsNonFinitePose) {
  EXPECT_TRUE(localization::PoseOffField(Pose(
      8.0, 4.0, std::numeric_limits<double>::quiet_NaN())));
}

}  // namespace
