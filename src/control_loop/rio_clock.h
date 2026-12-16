#pragma once

#include <atomic>
#include <chrono>
namespace control_loop {
class RioClock {
 public:
  static auto GetInstance() -> RioClock&;
  // Seconds in the NetworkTables server's clock, or NaN while unsynchronized.
  // Simulation mode returns elapsed local time instead.
  static auto GetTime() -> double;
  // Starts elapsed time and returns the local NetworkTables clock origin.
  static auto EnableSimulation() -> std::chrono::nanoseconds;
  static void DisableSimulation();
  static void Restart();

  RioClock(const RioClock&) = delete;
  auto operator=(const RioClock&) -> RioClock& = delete;
  RioClock(RioClock&&) = delete;
  auto operator=(RioClock&&) -> RioClock& = delete;

 private:
  RioClock();

 private:
  static std::atomic<bool> simulation_;
  static std::atomic<std::chrono::nanoseconds> start_time_;
};
}  // namespace control_loop
