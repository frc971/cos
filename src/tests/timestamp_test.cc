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
  const auto local_seconds = [] {
    return std::chrono::duration<double>{std::chrono::nanoseconds{wpi::nt::Now()}}
        .count();
  };
  const double before = local_seconds();
  const double standalone_time = RioClock::GetTime();
  if (!(standalone_time >= before && standalone_time <= local_seconds())) {
    std::cerr << "Standalone RioClock must use local time\n";
    return 1;
  }

  constexpr unsigned int kPort = 5810;
  auto server = wpi::nt::NetworkTableInstance::Create();
  auto client = wpi::nt::NetworkTableInstance::GetDefault();
  client.StartClient("timestamp_test");
  if (!std::isnan(RioClock::GetTime())) {
    std::cerr << "Unsynchronized NetworkTables client must return NaN\n";
    return 1;
  }
  // Pass a roboRIO hostname/address to also verify conversion between epochs.
  if (argc == 1) {
    server.StartServer("/tmp/timestamp_test.json", "127.0.0.1",
                       "", kPort);
  }
  client.SetServer(argc > 1 ? argv[1] : "127.0.0.1", kPort);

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
  server.StopServer();
  wpi::nt::NetworkTableInstance::Destroy(server);

  // RioClock must agree with the synchronized server clock within one millisecond.
  return std::isfinite(rio_time) && error <= 1'000'000 ? 0 : 1;
}
