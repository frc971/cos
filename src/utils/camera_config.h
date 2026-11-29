#pragma once

#include <nlohmann/json.hpp>
#include <opencv2/core/matx.hpp>
#include <wpi/math/geometry/Transform3d.hpp>

namespace utils {

auto CameraMatrixFromJson(const nlohmann::json& intrinsics) -> cv::Matx33d;
auto DistortionCoefficientsFromJson(const nlohmann::json& intrinsics)
    -> cv::Vec<double, 5>;
// JSON rotations are in degrees; the returned transform uses radians.
auto ExtrinsicsJsonToCameraToRobot(const nlohmann::json& extrinsics)
    -> wpi::math::Transform3d;

}  // namespace utils
