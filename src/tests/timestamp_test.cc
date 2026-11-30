#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <thread>

#include "control_loop/rio_clock.h"
#include "wpi/nt/NetworkTableInstance.hpp"

auto main(int argc, char** argv) -> int {
  using control_loop::RioClock;
  if (!std::isnan(RioClock::GetTime())) {
    std::cerr << "Unsynchronized RioClock must not return a timestamp\n";
    return 1;
  }
  const auto replay_start = RioClock::EnableSimulation();
  const double simulation_start = RioClock::GetTime();
  std::this_thread::sleep_for(std::chrono::milliseconds{10});
  const auto replay_before = std::chrono::nanoseconds{wpi::nt::Now()} - replay_start;
  const double replay_time = RioClock::GetTime();
  const auto replay_after = std::chrono::nanoseconds{wpi::nt::Now()} - replay_start;
  if (simulation_start < 0 || simulation_start > 1 ||
      replay_time <= simulation_start ||
      replay_time < std::chrono::duration<double>(replay_before).count() ||
      replay_time > std::chrono::duration<double>(replay_after).count()) {
    std::cerr << "Simulation clock must advance from its NetworkTables origin\n";
    return 1;
  }
  RioClock::DisableSimulation();

  constexpr unsigned int kPort = 5810;
  auto server = wpi::nt::NetworkTableInstance::Create();
  auto client = wpi::nt::NetworkTableInstance::GetDefault();
  // Pass a roboRIO hostname/address to also verify conversion between epochs.
  if (argc == 1) {
    server.StartServer("/tmp/timestamp_test.json", "127.0.0.1",
                       "", kPort);
  }
  client.SetServer(argc > 1 ? argv[1] : "127.0.0.1", kPort);
  client.StartClient("timestamp_test");

  std::optional<int64_t> offset;
  for (int i = 0; i < 500 && !offset; ++i) {
    offset = client.GetServerTimeOffset();
    std::this_thread::sleep_for(std::chrono::milliseconds{10});
  }

  if (!offset) {
    std::cerr << "NetworkTables time synchronization did not complete\n";
    return 1;
  }

  const int64_t client_time = wpi::nt::Now();
  const int64_t server_time_estimate = client_time + *offset;
  const double rio_time = RioClock::GetTime();
  const double error =
      std::abs(rio_time * 1'000'000'000.0 - server_time_estimate);
  std::cout << "offset_ns=" << *offset << '\n'
            << "server_time_estimate_ns=" << server_time_estimate << '\n'
            << "rio_clock_seconds=" << rio_time << '\n'
            << "error_ns=" << error << '\n';

  client.StopClient();
  const bool disconnected_time_invalid = std::isnan(RioClock::GetTime());
  if (!disconnected_time_invalid) {
    std::cerr << "Disconnected RioClock must not return a timestamp\n";
  }
  server.StopServer();
  wpi::nt::NetworkTableInstance::Destroy(server);

  // RioClock must agree with the synchronized server clock within one millisecond.
  return std::isfinite(rio_time) && error <= 1'000'000 && disconnected_time_invalid
             ? 0
             : 1;
}
