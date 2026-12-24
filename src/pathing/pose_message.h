#pragma once

#include <wpi/math/geometry/Pose2d.hpp>

#include "control_loop/message.h"

namespace pathing {

// A field-relative pose used on either the measured-pose or goal channel.
class PoseMessage final : public control_loop::IMessage {
 public:
  explicit PoseMessage(wpi::math::Pose2d pose) : pose(pose) {}
  auto GetType() -> const std::type_info& override {
    return typeid(PoseMessage);
  }
  auto GetSize() -> size_t override { return sizeof(*this); }
  wpi::math::Pose2d pose;
};

}  // namespace pathing
