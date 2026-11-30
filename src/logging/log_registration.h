#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <wpi/math/geometry/Pose2d.hpp>
#include <wpi/math/geometry/Pose3d.hpp>
#include <wpi/math/geometry/struct/Pose2dStruct.hpp>
#include <wpi/math/geometry/struct/Pose3dStruct.hpp>
#include <wpi/nt/BooleanArrayTopic.hpp>
#include <wpi/nt/BooleanTopic.hpp>
#include <wpi/nt/DoubleArrayTopic.hpp>
#include <wpi/nt/DoubleTopic.hpp>
#include <wpi/nt/FloatTopic.hpp>
#include <wpi/nt/IntegerArrayTopic.hpp>
#include <wpi/nt/IntegerTopic.hpp>
#include <wpi/nt/NetworkTableInstance.hpp>
#include <wpi/nt/StringArrayTopic.hpp>
#include <wpi/nt/StringTopic.hpp>
#include <wpi/nt/StructArrayTopic.hpp>
#include <wpi/nt/StructTopic.hpp>
#include <wpi/datalog/DataLog.hpp>
#include <wpi/datalog/DataLogWriter.hpp>

#include "control_loop/message.h"

namespace logging {

// Use the same absolute path in NT and WPILog, including for callers that
// already supply the COS namespace. Context channel names stay unchanged.
inline auto MakeLogPath(std::string_view channel) -> std::string {
  while (channel.starts_with('/')) channel.remove_prefix(1);
  if (channel.starts_with("COS/")) channel.remove_prefix(4);
  if (channel.empty() || channel == "COS") {
    throw std::invalid_argument("Logging channel must name a value below COS");
  }
  return "/COS/" + std::string(channel);
}

namespace detail {
template <typename T>
struct LogFieldTypes;

#define COS_LOG_FIELD(Value, Entry, Topic) \
  template <> struct LogFieldTypes<Value> { \
    using entry = wpi::log::Entry; \
    using topic = wpi::nt::Topic; \
  };
COS_LOG_FIELD(bool, BooleanLogEntry, BooleanTopic)
COS_LOG_FIELD(std::int64_t, IntegerLogEntry, IntegerTopic)
COS_LOG_FIELD(float, FloatLogEntry, FloatTopic)
COS_LOG_FIELD(double, DoubleLogEntry, DoubleTopic)
COS_LOG_FIELD(std::string, StringLogEntry, StringTopic)
COS_LOG_FIELD(std::vector<std::string>, StringArrayLogEntry, StringArrayTopic)
COS_LOG_FIELD(std::vector<std::int64_t>, IntegerArrayLogEntry, IntegerArrayTopic)
COS_LOG_FIELD(std::vector<double>, DoubleArrayLogEntry, DoubleArrayTopic)
COS_LOG_FIELD(std::vector<int>, BooleanArrayLogEntry, BooleanArrayTopic)
COS_LOG_FIELD(wpi::math::Pose2d, StructLogEntry<wpi::math::Pose2d>, StructTopic<wpi::math::Pose2d>)
COS_LOG_FIELD(wpi::math::Pose3d, StructLogEntry<wpi::math::Pose3d>, StructTopic<wpi::math::Pose3d>)
COS_LOG_FIELD(std::vector<wpi::math::Pose2d>, StructArrayLogEntry<wpi::math::Pose2d>,
              StructArrayTopic<wpi::math::Pose2d>)
COS_LOG_FIELD(std::vector<wpi::math::Pose3d>, StructArrayLogEntry<wpi::math::Pose3d>,
              StructArrayTopic<wpi::math::Pose3d>)
#undef COS_LOG_FIELD

template <typename T>
struct IsVector : std::false_type {};
template <typename T, typename Allocator>
struct IsVector<std::vector<T, Allocator>> : std::true_type {};
template <typename T>
struct IsArray : std::false_type {};
template <typename T, std::size_t N>
struct IsArray<std::array<T, N>> : std::true_type {};
template <typename T>
struct IsDuration : std::false_type {};
template <typename Rep, typename Period>
struct IsDuration<std::chrono::duration<Rep, Period>> : std::true_type {};
template <typename T>
inline constexpr bool IsNativeArrayElement =
    std::is_arithmetic_v<T> || std::is_enum_v<T> ||
    std::is_same_v<T, std::string> || std::is_same_v<T, wpi::math::Pose2d> ||
    std::is_same_v<T, wpi::math::Pose3d>;
template <typename T>
struct IsIgnoredField : std::false_type {};
template <typename T, typename Allocator>
struct IsIgnoredField<std::vector<T, Allocator>>
    : std::bool_constant<!IsNativeArrayElement<T>> {};
template <typename T, std::size_t N>
struct IsIgnoredField<std::array<T, N>>
    : std::bool_constant<!IsNativeArrayElement<T>> {};
template <typename T>
struct IsOptional : std::false_type {};
template <typename T>
struct IsOptional<std::optional<T>> : std::true_type {};

template <typename T>
auto NormalizeLogValue(const T& value) {
  if constexpr ((std::is_integral_v<T> && !std::is_same_v<T, bool>) ||
                std::is_enum_v<T>) {
    if constexpr (std::is_unsigned_v<T> && sizeof(T) >= sizeof(std::int64_t)) {
      if (value > static_cast<T>(std::numeric_limits<std::int64_t>::max())) {
        throw std::out_of_range("WPILog integer exceeds int64_t");
      }
    }
    return static_cast<std::int64_t>(value);
  } else if constexpr (std::is_same_v<T, long double>) {
    return static_cast<double>(value);
  } else if constexpr (IsDuration<T>::value) {
    return std::chrono::duration<double>(value).count();
  } else if constexpr (IsArray<T>::value || IsVector<T>::value) {
    using Element = typename T::value_type;
    using Normalized = std::conditional_t<std::is_same_v<Element, bool>, int,
        std::conditional_t<std::is_floating_point_v<Element>, double,
            decltype(NormalizeLogValue(std::declval<const Element&>()))>>;
    std::vector<Normalized> result;
    result.reserve(value.size());
    for (const auto& item : value) {
      result.push_back(static_cast<Normalized>(NormalizeLogValue(item)));
    }
    return result;
  } else {
    static_assert(requires { typename LogFieldTypes<T>::entry; },
                  "Unsupported WPILog field type");
    return value;
  }
}

template <typename Root, typename Getter>
void RegisterValue(wpi::log::DataLogWriter& log,
                   const wpi::nt::NetworkTableInstance& instance,
                   const std::string& path,
                   Getter getter, std::vector<std::string>& paths,
                   std::vector<std::move_only_function<void(
                       const Root&, std::optional<std::int64_t>)>>& fields) {
  using Value = std::remove_cvref_t<std::invoke_result_t<Getter, const Root&>>;
  if constexpr (IsOptional<Value>::value) {
    using Element = typename Value::value_type;
    RegisterValue<Root>(log, instance, path + "_present",
        [getter](const Root& message) -> bool {
          return getter(message).has_value();
        },
        paths, fields);
    RegisterValue<Root>(log, instance, path,
        [getter](const Root& message) -> const Element& {
          const auto& value = getter(message);
          static const Element empty{};
          return value ? *value : empty;
        }, paths, fields);
  } else if constexpr (requires { Value::WpiLogFields(); }) {
    std::apply([&](auto... members) -> void {
      (RegisterValue<Root>(log, instance, path + '/' + members.first,
          [getter, pointer = members.second](const Root& message) -> const auto& {
            return getter(message).*pointer;
          }, paths, fields), ...);
    }, Value::WpiLogFields());
  } else if constexpr (IsArray<Value>::value &&
                       requires { Value::value_type::WpiLogFields(); }) {
    for (std::size_t i = 0; i < std::tuple_size_v<Value>; ++i) {
      RegisterValue<Root>(log, instance, path + '/' + std::to_string(i),
          [getter, i](const Root& message) -> const auto& {
            return getter(message)[i];
          }, paths, fields);
    }
  } else if constexpr (!IsIgnoredField<Value>::value) {
    using Normalized = decltype(NormalizeLogValue(std::declval<const Value&>()));
    using Entry = typename LogFieldTypes<Normalized>::entry;
    using Topic = typename LogFieldTypes<Normalized>::topic;
    paths.push_back(path);
    // Keep every sample, including repeats, just as Append does for WPILog.
    fields.emplace_back([
        entry = Entry(log, path),
        publisher = Topic(instance.GetTopic(path)).Publish(
            {.sendAll = true, .keepDuplicates = true}),
        getter = std::move(getter)](const Root& message,
                                   std::optional<std::int64_t> timestamp)
                                   mutable -> void {
      const auto value = NormalizeLogValue(getter(message));
      if (!timestamp) return;
      entry.Append(value, *timestamp);
      publisher.Set(value, *timestamp);
    });
  }
}
}  // namespace detail

template <typename T>
auto RegisterFields(wpi::log::DataLogWriter& log,
                    const wpi::nt::NetworkTableInstance& instance,
                    std::string_view channel,
                    std::vector<std::string>& paths) -> LogFunction {
  using Message = std::conditional_t<std::is_base_of_v<control_loop::IMessage, T>,
                                     T, control_loop::ValueMessage<T>>;
  auto root = [](const Message& message) -> const T& {
    if constexpr (std::is_same_v<T, Message>) return message;
    else return message.value;
  };
  std::vector<std::move_only_function<void(
      const Message&, std::optional<std::int64_t>)>> appenders;
  detail::RegisterValue<Message>(log, instance, MakeLogPath(channel), root,
                                 paths, appenders);
  return [appenders = std::move(appenders), instance](
             const control_loop::IMessage& message,
             std::optional<double> capture_time) mutable -> bool {
    const auto* typed = dynamic_cast<const Message*>(&message);
    if (typed == nullptr) return false;
    std::optional<std::int64_t> timestamp;
    if (capture_time) {
      // Capture times use the server clock; NT Set() expects the local clock
      // and applies the server offset when transmitting the sample.
      const double local_time = *capture_time * 1'000'000'000.0 -
                                instance.GetServerTimeOffset().value_or(0);
      if (std::isfinite(local_time) && local_time >= 0 &&
          local_time <
              static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
        // Zero asks NT/WPILog to substitute the current time. Represent the
        // capture at the clock origin with the nearest explicit timestamp.
        timestamp =
            std::max<std::int64_t>(1, static_cast<std::int64_t>(local_time));
      }
    } else {
      timestamp = wpi::nt::Now();
    }
    for (auto& append : appenders) append(*typed, timestamp);
    return true;
  };
}

}  // namespace logging

#define COS_LOG_MEMBER(Type, member) std::pair{#member, &Type::member}
#define COS_LOG_MEMBERS_1(T, a) COS_LOG_MEMBER(T, a)
#define COS_LOG_MEMBERS_2(T, a, b) COS_LOG_MEMBERS_1(T, a), COS_LOG_MEMBER(T, b)
#define COS_LOG_MEMBERS_3(T, a, b, c) COS_LOG_MEMBERS_2(T, a, b), COS_LOG_MEMBER(T, c)
#define COS_LOG_MEMBERS_4(T, a, b, c, d) COS_LOG_MEMBERS_3(T, a, b, c), COS_LOG_MEMBER(T, d)
#define COS_LOG_MEMBERS_5(T, a, b, c, d, e) COS_LOG_MEMBERS_4(T, a, b, c, d), COS_LOG_MEMBER(T, e)
#define COS_LOG_MEMBERS_6(T, a, b, c, d, e, f) COS_LOG_MEMBERS_5(T, a, b, c, d, e), COS_LOG_MEMBER(T, f)
#define COS_LOG_MEMBERS_7(T, a, b, c, d, e, f, g) COS_LOG_MEMBERS_6(T, a, b, c, d, e, f), COS_LOG_MEMBER(T, g)
#define COS_LOG_MEMBERS_8(T, a, b, c, d, e, f, g, h) COS_LOG_MEMBERS_7(T, a, b, c, d, e, f, g), COS_LOG_MEMBER(T, h)
#define COS_LOG_MEMBERS_9(T, a, b, c, d, e, f, g, h, i) COS_LOG_MEMBERS_8(T, a, b, c, d, e, f, g, h), COS_LOG_MEMBER(T, i)
#define COS_LOG_MEMBERS_10(T, a, b, c, d, e, f, g, h, i, j) COS_LOG_MEMBERS_9(T, a, b, c, d, e, f, g, h, i), COS_LOG_MEMBER(T, j)
#define COS_LOG_MEMBERS_11(T, a, b, c, d, e, f, g, h, i, j, k) COS_LOG_MEMBERS_10(T, a, b, c, d, e, f, g, h, i, j), COS_LOG_MEMBER(T, k)
#define COS_LOG_MEMBERS_12(T, a, b, c, d, e, f, g, h, i, j, k, l) COS_LOG_MEMBERS_11(T, a, b, c, d, e, f, g, h, i, j, k), COS_LOG_MEMBER(T, l)
#define COS_LOG_MEMBERS_13(T, a, b, c, d, e, f, g, h, i, j, k, l, m) COS_LOG_MEMBERS_12(T, a, b, c, d, e, f, g, h, i, j, k, l), COS_LOG_MEMBER(T, m)
#define COS_LOG_MEMBERS_14(T, a, b, c, d, e, f, g, h, i, j, k, l, m, n) COS_LOG_MEMBERS_13(T, a, b, c, d, e, f, g, h, i, j, k, l, m), COS_LOG_MEMBER(T, n)
#define COS_LOG_MEMBERS_15(T, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o) COS_LOG_MEMBERS_14(T, a, b, c, d, e, f, g, h, i, j, k, l, m, n), COS_LOG_MEMBER(T, o)
#define COS_LOG_MEMBERS_16(T, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p) COS_LOG_MEMBERS_15(T, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o), COS_LOG_MEMBER(T, p)
#define COS_LOG_SELECT(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, NAME, ...) NAME
#define COS_LOG_MEMBERS(T, ...) COS_LOG_SELECT(__VA_ARGS__, COS_LOG_MEMBERS_16, COS_LOG_MEMBERS_15, COS_LOG_MEMBERS_14, COS_LOG_MEMBERS_13, COS_LOG_MEMBERS_12, COS_LOG_MEMBERS_11, COS_LOG_MEMBERS_10, COS_LOG_MEMBERS_9, COS_LOG_MEMBERS_8, COS_LOG_MEMBERS_7, COS_LOG_MEMBERS_6, COS_LOG_MEMBERS_5, COS_LOG_MEMBERS_4, COS_LOG_MEMBERS_3, COS_LOG_MEMBERS_2, COS_LOG_MEMBERS_1)(T, __VA_ARGS__)

// Annotated messages register one callback for WPILog and NetworkTables
// for each runtime publication channel.
#define LOG_FIELDS(Type, ...)                                     \
  static constexpr auto WpiLogFields() {                          \
    return std::make_tuple(COS_LOG_MEMBERS(Type, __VA_ARGS__));     \
  }                                                               \
  [[maybe_unused]] static constexpr auto RegisterWPILog = &::logging::RegisterFields<Type>;
