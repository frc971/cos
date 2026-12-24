#include "lidar/lidar_mcap_writer_node.h"

#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <absl/strings/escaping.h>
#include <mcap/writer.hpp>
#include <nlohmann/json.hpp>

#include "lidar/l2_lidar_node.h"

namespace lidar {
namespace {

constexpr char kPointCloudSchema[] = R"json({
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
    },
    "frame_id": {"type": "string"},
    "pose": {
      "type": "object",
      "properties": {
        "position": {"$ref": "#/$defs/vector3"},
        "orientation": {"$ref": "#/$defs/quaternion"}
      }
    },
    "point_stride": {"type": "integer"},
    "fields": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "name": {"type": "string"},
          "offset": {"type": "integer"},
          "type": {"type": "integer"}
        }
      }
    },
    "data": {"type": "string", "contentEncoding": "base64"}
  },
  "$defs": {
    "vector3": {
      "type": "object",
      "properties": {
        "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}
      }
    },
    "quaternion": {
      "type": "object",
      "properties": {
        "x": {"type": "number"}, "y": {"type": "number"},
        "z": {"type": "number"}, "w": {"type": "number"}
      }
    }
  }
})json";

constexpr int kFloat32 = 7;
constexpr int kUint32 = 5;
constexpr mcap::Timestamp kNanosecondsPerSecond = 1'000'000'000;
using PackedPoint = std::array<uint32_t, 6>;

uint32_t ToLittleEndian(uint32_t value) {
  if constexpr (std::endian::native == std::endian::big) {
    return std::byteswap(value);
  }
  return value;
}

}  // namespace

struct LidarMcapWriterNode::Recording {
  struct Channel {
    mcap::ChannelId id;
    std::optional<std::pair<uint32_t, double>> last_scan;
  };

  Recording(const std::vector<control_loop::MessageDescriptor>& inputs,
            std::string_view output_path)
      : path(output_path) {
    CheckStatus(writer.open(path, mcap::McapWriterOptions("")));
    mcap::Schema schema("foxglove.PointCloud", "jsonschema", kPointCloudSchema);
    writer.addSchema(schema);
    for (const auto& input : inputs) {
      mcap::Channel channel(input.GetChannel(), "json", schema.id);
      writer.addChannel(channel);
      channels.push_back({channel.id, std::nullopt});
    }
  }

  ~Recording() {
    try {
      writer.close();
    } catch (const std::exception& error) {
      writer.terminate();
      std::fprintf(stderr, "Failed to finalize MCAP %s: %s\n", path.c_str(),
                   error.what());
    }
  }

  void Write(std::size_t channel_index,
             const unilidar_sdk2::PointCloudUnitree& cloud) {
    std::scoped_lock lock(mutex);
    if (failed) {
      return;
    }
    const auto scan = std::pair{cloud.id, cloud.stamp};
    auto& channel = channels[channel_index];
    if (channel.last_scan == scan) {
      return;
    }

    const auto log_time = static_cast<mcap::Timestamp>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    const double scan_time_ns = cloud.stamp * kNanosecondsPerSecond;
    const auto publish_time =
        scan_time_ns >= 0 &&
                scan_time_ns < static_cast<double>(
                                   std::numeric_limits<mcap::Timestamp>::max())
            ? static_cast<mcap::Timestamp>(scan_time_ns)
            : log_time;

    std::string points;
    points.reserve(cloud.points.size() * sizeof(PackedPoint));
    for (const auto& point : cloud.points) {
      const PackedPoint packed{
          ToLittleEndian(std::bit_cast<uint32_t>(point.x)),
          ToLittleEndian(std::bit_cast<uint32_t>(point.y)),
          ToLittleEndian(std::bit_cast<uint32_t>(point.z)),
          ToLittleEndian(std::bit_cast<uint32_t>(point.intensity)),
          ToLittleEndian(std::bit_cast<uint32_t>(point.time)),
          ToLittleEndian(point.ring),
      };
      points.append(reinterpret_cast<const char*>(packed.data()),
                    sizeof(packed));
    }
    static const nlohmann::json fields = {
        {{"name", "x"}, {"offset", 0}, {"type", kFloat32}},
        {{"name", "y"}, {"offset", 4}, {"type", kFloat32}},
        {{"name", "z"}, {"offset", 8}, {"type", kFloat32}},
        {{"name", "intensity"}, {"offset", 12}, {"type", kFloat32}},
        {{"name", "time"}, {"offset", 16}, {"type", kFloat32}},
        {{"name", "ring"}, {"offset", 20}, {"type", kUint32}},
    };
    const std::string payload =
        nlohmann::json{
            {"timestamp",
             {{"sec", publish_time / kNanosecondsPerSecond},
              {"nsec", publish_time % kNanosecondsPerSecond}}},
            {"frame_id", "robot"},
            {"pose",
             {{"position", {{"x", 0}, {"y", 0}, {"z", 0}}},
              {"orientation", {{"x", 0}, {"y", 0}, {"z", 0}, {"w", 1}}}}},
            {"point_stride", sizeof(PackedPoint)},
            {"fields", fields},
            {"data", absl::Base64Escape(points)},
        }
            .dump();

    if (WritePayload(channel.id, cloud.id, log_time, publish_time, payload)) {
      channel.last_scan = scan;
    }
  }

  auto WritePayload(mcap::ChannelId channel_id, std::uint32_t sequence,
                    mcap::Timestamp log_time, mcap::Timestamp publish_time,
                    const std::string& payload) -> bool {
    try {
      CheckStatus(writer.write(mcap::Message{
          .channelId = channel_id,
          .sequence = sequence,
          .logTime = log_time,
          .publishTime = publish_time,
          .dataSize = payload.size(),
          .data = reinterpret_cast<const std::byte*>(payload.data()),
      }));
      return true;
    } catch (const std::exception& error) {
      failed = true;
      // A partial write can leave the file and writer state out of sync.
      writer.terminate();
      std::fprintf(stderr, "Stopped recording MCAP %s: %s\n", path.c_str(),
                   error.what());
      return false;
    }
  }

  void CheckStatus(const mcap::Status& status) const {
    if (!status.ok()) {
      throw std::runtime_error("MCAP " + path + ": " + status.message);
    }
  }

  std::string path;
  mcap::McapWriter writer;
  std::vector<Channel> channels;
  std::mutex mutex;
  bool failed = false;
};

LidarMcapWriterNode::LidarMcapWriterNode(std::string_view input_channel,
                                         std::string_view output_path)
    : LidarMcapWriterNode({input_channel}, output_path) {}

LidarMcapWriterNode::LidarMcapWriterNode(
    std::initializer_list<std::string_view> input_channels,
    std::string_view output_path) {
  for (const auto channel : input_channels) {
    dependencies_.emplace_back(channel, typeid(L2LidarMessage));
  }
  recording_ = std::make_unique<Recording>(dependencies_, output_path);
}

LidarMcapWriterNode::~LidarMcapWriterNode() = default;

auto LidarMcapWriterNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) {
    for (std::size_t i = 0; i < dependencies_.size(); ++i) {
      const auto& dependency = dependencies_[i];
      if (const auto* cloud =
              context->GetMessage<L2LidarMessage>(dependency.GetChannel())) {
        recording_->Write(i, cloud->cloud);
      }
    }
    for (const auto& callback : callbacks_) {
      callback(context);
    }
  };
}

auto LidarMcapWriterNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return dependencies_;
}

auto LidarMcapWriterNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  static const std::vector<control_loop::MessageDescriptor> publications;
  return publications;
}

void LidarMcapWriterNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.push_back(callback);
}

}  // namespace lidar
