#pragma once

#include <string_view>

#include <wpi/math/kinematics/struct/ChassisVelocitiesStruct.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StructTopic.hpp>

namespace control_loop {

// The 2026 roboRIO publishes struct:ChassisSpeeds. WPILib 2027 renamed
// the struct to ChassisVelocities but kept the three-double wire layout.
inline auto SubscribeRioVelocity(wpi::nt::NetworkTableInstance instance,
                                 std::string_view topic,
                                 const wpi::nt::PubSubOptions& options)
    -> wpi::nt::StructSubscriber<wpi::math::ChassisVelocities> {
  return {wpi::nt::Subscribe(instance.GetTopic(topic).GetHandle(), NT_RAW,
                             "struct:ChassisSpeeds", options),
          wpi::math::ChassisVelocities{}};
}

}  // namespace control_loop
