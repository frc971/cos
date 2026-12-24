#include "streamer/navgrid_message.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

namespace streamer {

NavgridMessage::NavgridMessage(double field_size_x, double field_size_y,
                               double node_size_meters,
                               std::vector<std::vector<bool>> grid)
    : field_size_x(field_size_x),
      field_size_y(field_size_y),
      node_size_meters(node_size_meters),
      navgrid(std::move(grid)) {}

void NavgridMessage::Clear() {
  for (auto& row : navgrid) {
    std::fill(row.begin(), row.end(), false);
  }
  robot_cell.reset();
}

void NavgridMessage::SetBlocked(const wpi::math::Pose2d& pose) {
  const double x = pose.X().value();
  const double y = pose.Y().value();
  if (!(x >= 0 && x < field_size_x && y >= 0 && y < field_size_y &&
        node_size_meters > 0)) {
    return;
  }

  const double row = y / node_size_meters;
  const double column = x / node_size_meters;
  if (row >= navgrid.size()) {
    return;
  }
  auto& cells = navgrid[static_cast<std::size_t>(row)];
  if (column < cells.size()) {
    cells[static_cast<std::size_t>(column)] = true;
  }
}

auto NavgridMessage::Load(const std::filesystem::path& path) -> NavgridMessage {
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open navgrid file: " + path.string());
  }
  const auto json = nlohmann::json::parse(file);
  const auto& field_size = json.at("field_size");
  return NavgridMessage(field_size.at("x").get<double>(),
                        field_size.at("y").get<double>(),
                        json.at("nodeSizeMeters").get<double>(),
                        json.at("grid").get<std::vector<std::vector<bool>>>());
}

}  // namespace streamer
