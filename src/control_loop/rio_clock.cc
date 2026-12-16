#include "control_loop/rio_clock.h"

#include <chrono>
#include <limits>

#include "wpi/nt/NetworkTableInstance.hpp"

namespace control_loop {
RioClock::RioClock() = default;

auto RioClock::GetInstance() -> RioClock& {
  static RioClock instance;
  return instance;
}

auto RioClock::GetTime() -> double {
  const auto instance = wpi::nt::NetworkTableInstance::GetDefault();
  const auto offset = instance.GetServerTimeOffset();
  if (!offset && (instance.GetNetworkMode() & NT_NET_MODE_CLIENT)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const auto time = std::chrono::nanoseconds{wpi::nt::Now() + offset.value_or(0)};
  return std::chrono::duration<double>(time).count();
}

}  // namespace control_loop
