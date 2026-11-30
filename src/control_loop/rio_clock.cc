#include "control_loop/rio_clock.h"
#include "absl/log/log.h"

#include <limits>

#include "wpi/nt/NetworkTableInstance.hpp"

namespace control_loop {
std::atomic<bool> RioClock::simulation_{false};
std::atomic<std::chrono::nanoseconds> RioClock::start_time_{};

RioClock::RioClock() = default;

auto RioClock::EnableSimulation() -> std::chrono::nanoseconds {
  Restart();
  simulation_ = true;
  return start_time_.load();
}

void RioClock::DisableSimulation() {
  simulation_ = false;
}

auto RioClock::GetInstance() -> RioClock& {
  static RioClock instance;
  return instance;
}

auto RioClock::GetTime() -> double {
  if (simulation_) {
    const auto time = std::chrono::nanoseconds{wpi::nt::Now()} -
                      start_time_.load();
    return std::chrono::duration<double>(time).count();
  } else {
    const auto offset =
        wpi::nt::NetworkTableInstance::GetDefault().GetServerTimeOffset();
    if (!offset) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const auto server_time = wpi::nt::Now() + *offset;
    return std::chrono::duration<double>(std::chrono::nanoseconds{server_time})
        .count();
  }
}

void RioClock::Restart() {
  start_time_ = std::chrono::nanoseconds{wpi::nt::Now()};
}

};  // namespace control_loop
