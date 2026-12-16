#pragma once

namespace control_loop {
class RioClock {
 public:
  static auto GetInstance() -> RioClock&;
  // Server time when synchronized, NaN for an unsynchronized client,
  // or local time when running standalone. All times are in seconds.
  static auto GetTime() -> double;

  RioClock(const RioClock&) = delete;
  auto operator=(const RioClock&) -> RioClock& = delete;
  RioClock(RioClock&&) = delete;
  auto operator=(RioClock&&) -> RioClock& = delete;

 private:
  RioClock();
};
}  // namespace control_loop
