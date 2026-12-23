#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string_view>
#include <thread>
#include <ignition/msgs/boolean.pb.h>
#include <ignition/msgs/clock.pb.h>
#include <ignition/msgs/pose.pb.h>
#include <ignition/transport/Node.hh>

namespace {
struct Waypoint {
  double elapsed;
  double x;
  double y;
  double z = 0.28;
};

// Gazebo world coordinates. Wait for Nav2, cross the doorway, then swing south
// of the east pillar before turning north into the open aisle.
constexpr std::array<Waypoint, 11> office_route{{
    {0.0, -3.27, -3.16},
    {6.0, -3.27, -3.16},
    {10.5, -2.10, -2.65},
    {17.5, -1.23, -0.45},
    {20.5, -0.50, -0.12},
    {28.0, 1.90, -0.12},
    {29.5, 1.90, -0.12},
    {35.5, 3.60, -1.32},
    {41.0, 5.25, -1.17},
    {45.5, 6.65, -0.46},
    {51.0, 6.75, 1.25},
}};

// A closed route through the east gates and the west alcove practice gate.
constexpr double flight_time_scale = 1.20;
constexpr std::array<Waypoint, 38> flight_route{{
    {0.0, -3.27, -3.16, 0.96},
    {2.0, -2.03, -2.77, 1.13},
    {4.9, -1.53, -0.93, 1.32},
    {6.9, -0.74, 0.11, 1.25},
    {11.0, 2.18, -0.12, 1.18},
    {14.8, 3.38, -1.53, 1.06},
    {18.5, 5.78, -1.19, 0.94},
    {20.3, 6.78, -0.98, 0.95},
    {22.5, 6.93, 0.65, 1.32},
    {24.5, 6.43, 2.04, 1.12},
    {26.4, 6.19, 3.34, 0.87},
    {28.0, 5.99, 4.00, 1.24},
    {32.5, 2.91, 3.96, 1.10},
    {34.6, 2.02, 3.22, 0.85},
    {37.3, 1.78, 1.49, 1.31},
    {39.7, 2.14, -0.06, 1.09},
    {41.6, 1.03, -0.12, 1.22},
    {44.1, -0.61, -0.10, 1.17},
    {46.4, -1.13, 1.25, 1.26},
    {48.7, -1.09, 2.70, 0.90},
    {50.5, -1.35, 3.83, 1.20},
    {53.4, -3.24, 3.57, 1.08},
    {55.4, -4.47, 3.19, 1.15},
    {57.65, -5.94, 3.21, 1.03},
    {59.2, -6.94, 3.43, 0.88},
    {60.05, -7.12, 3.96, 1.24},
    {61.0, -6.51, 4.05, 1.25},
    {62.63, -5.70, 3.37, 1.17},
    {64.73, -4.33, 3.21, 1.10},
    {66.45, -3.22, 3.08, 0.82},
    {68.3, -3.14, 1.88, 1.16},
    {70.65, -3.03, 0.34, 0.97},
    {73.55, -2.68, -1.54, 1.17},
    {74.72, -2.67, -2.28, 1.25},
    {76.82, -3.62, -3.48, 0.80},
    {79.12, -5.15, -3.57, 1.02},
    {80.92, -4.30, -3.95, 1.14},
    {82.62, -3.27, -3.16, 0.96},
}};

// The extended route branches into the annex after rounding the east pillar,
// then rejoins the original route before the return through the central door.
constexpr std::array<Waypoint, 12> annex_leg{{
    {24.0, 7.45, 1.38, 1.12},
    {26.1, 8.85, 1.43, 1.08},
    {28.8, 10.25, 2.10, 0.94},
    {32.8, 12.48, 2.27, 1.23},
    {36.1, 14.68, 2.38, 1.17},
    {38.5, 15.53, 1.03, 0.91},
    {42.0, 15.52, -1.34, 1.19},
    {45.1, 13.85, -2.39, 1.09},
    {50.4, 10.53, -2.41, 0.88},
    {53.9, 9.46, -0.30, 1.23},
    {56.6, 9.36, 1.43, 1.05},
    {59.9, 7.37, 1.43, 1.16},
}};

constexpr auto extended_route = [] {
  constexpr std::size_t annex_start = 9;
  constexpr std::size_t loop_first = 2, loop_last = 10;
  constexpr auto loop_count = loop_last - loop_first + 1;
  constexpr double loop_start = annex_leg[loop_last].elapsed + 2.0;
  constexpr double repeat_time = loop_start - annex_leg[loop_first].elapsed;
  constexpr double extra_time = 37.3 + repeat_time;
  std::array<Waypoint, flight_route.size() + annex_leg.size() + loop_count> route{};
  for (std::size_t i = 0; i < annex_start; ++i) route[i] = flight_route[i];
  for (std::size_t i = 0; i <= loop_last; ++i) route[annex_start + i] = annex_leg[i];
  for (std::size_t i = loop_first; i <= loop_last; ++i) {
    auto point = annex_leg[i];
    point.elapsed += repeat_time;
    route[annex_start + loop_last + 1 + i - loop_first] = point;
  }
  auto exit = annex_leg.back();
  exit.elapsed += repeat_time;
  route[annex_start + annex_leg.size() + loop_count - 1] = exit;
  for (std::size_t i = annex_start; i < flight_route.size(); ++i) {
    route[i + annex_leg.size() + loop_count] = flight_route[i];
    route[i + annex_leg.size() + loop_count].elapsed += extra_time;
  }
  return route;
}();

double smoothstep(double fraction) {
  const double t = std::clamp(fraction, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

bool clear_of_gate(const Waypoint& point) {
  // Reserve room on both sides for the returning craft to turn around the
  // grounded target. The partition openings and the freestanding gates are offset.
  constexpr std::array<std::array<double, 2>, 7> openings{{
      {0.0, -0.12}, {0.98, -0.12}, {4.45, -1.24}, {-5.20, 3.20},
      {8.0, 1.43}, {8.72, 1.43}, {12.15, 2.28},
  }};
  return std::none_of(openings.begin(), openings.end(), [&](const auto& opening) {
    return std::abs(point.x - opening[0]) < 1.65 && std::abs(point.y - opening[1]) < 1.45;
  });
}

double waypoint_rate(const Waypoint* p, double Waypoint::*axis) {
  const double before = (p->*axis - (p - 1)->*axis) / (p->elapsed - (p - 1)->elapsed);
  const double after = ((p + 1)->*axis - p->*axis) / ((p + 1)->elapsed - p->elapsed);
  // Keep the curve inside the range of its adjacent waypoints, including at a hold.
  return before * after > 0.0 ? 2.0 * before * after / (before + after) : 0.0;
}

template <std::size_t N>
Waypoint route_position(const std::array<Waypoint, N>& route, double elapsed, bool blend = false) {
  const auto next = std::upper_bound(
      route.begin(), route.end(), elapsed,
      [](double time, const Waypoint &point) { return time < point.elapsed; });
  if (next == route.end()) {
    return route.back();
  }
  const auto start = std::prev(next);
  const double duration = next->elapsed - start->elapsed;
  const double t = (elapsed - start->elapsed) / duration;
  const double eased = smoothstep(t);
  const auto interpolate = [&](double Waypoint::*axis) {
    const double base = (*start).*axis + eased * ((*next).*axis - (*start).*axis);
    if (!blend) return base;
    const double outgoing = start == route.begin() ? 0.0 : waypoint_rate(start, axis);
    const double incoming = next + 1 == route.end() ? 0.0 : waypoint_rate(next, axis);
    return base + duration * t * (1 - t) * ((1 - t) * outgoing - t * incoming);
  };
  return {elapsed, interpolate(&Waypoint::x), interpolate(&Waypoint::y), interpolate(&Waypoint::z)};
}
}  // namespace

volatile std::sig_atomic_t running = 1;
void stop(int) { running = 0; }

int main(int argc, char **argv) {
  const std::string_view route = argc >= 2 ? argv[1] : "simple";
  const std::string_view target_kind = argc >= 3 ? argv[2] : "box";
  const std::string_view height_profile = argc >= 4 ? argv[3] : "level";
  const std::string_view motion_mode = argc >= 5 ? argv[4] : "continuous";
  char* scale_end = nullptr;
  const double pace = argc >= 6 ? std::strtod(argv[5], &scale_end) : 1.0;
  if (argc > 6 || (route != "office" && route != "extended" && route != "simple") ||
      (target_kind != "box" && target_kind != "drone") ||
      (height_profile != "level" && height_profile != "variable") ||
      (motion_mode != "continuous" && motion_mode != "mission") ||
      (scale_end && *scale_end != '\0') || !std::isfinite(pace) || pace < 0.5 || pace > 1.5) {
    std::cerr << "Usage: move_office_target [office|extended|simple] [box|drone] [level|variable] [continuous|mission] [speed-scale 0.5–1.5]\n";
    return 2;
  }
  const bool vary_altitude = target_kind == "drone" && height_profile == "variable";
  if (route == "extended" && !vary_altitude) {
    std::cerr << "The extended route requires the variable-height drone.\n";
    return 2;
  }
  const bool mission = motion_mode == "mission";
  using Clock = ignition::msgs::Clock;
  std::atomic<bool> motion_enabled{!mission};
  std::atomic<bool> landing_requested{false};
  std::atomic<double> sim_time{-1.0};
  ignition::transport::Node node;
  const std::function<void(const ignition::msgs::Boolean&)> control = [&](const ignition::msgs::Boolean& command) {
    if (command.data()) motion_enabled.store(true);
    else landing_requested.store(true);
  };
  if (mission && !node.Subscribe("/office_demo/target_motion", control)) return 1;
  auto truth = node.Advertise<ignition::msgs::Pose>("/office_demo/target_truth");
  auto landing_started = node.Advertise<ignition::msgs::Boolean>("/office_demo/target_landing_started");
  const std::function<void(const Clock&)> read_clock = [&](const Clock &clock) {
    sim_time.store(clock.sim().sec() + 1e-9 * clock.sim().nsec());
  };
  if (!node.Subscribe("/clock", read_clock)) return 1;
  std::signal(SIGTERM, stop);
  std::signal(SIGINT, stop);
  double start = -1.0, previous = -1.0, motion_started = -1.0;
  double landing_clock = -1.0, approach_time = 0.0;
  constexpr double braking_time = 0.65;
  // The underside of the skids is 0.145 m below the target's origin.
  constexpr double touchdown_height = 0.146;
  const auto target_at = [&](double elapsed) {
    const double phase = elapsed * 0.76;
    if (route == "extended") {
      const double time = std::fmod(elapsed * flight_time_scale * pace, extended_route.back().elapsed);
      return route_position(extended_route, time, true);
    }
    const double flight_time = std::fmod(elapsed * flight_time_scale * pace, flight_route.back().elapsed);
    auto target = route == "office"
        ? (vary_altitude ? route_position(flight_route, flight_time, true) : route_position(office_route, elapsed))
        : Waypoint{elapsed, -3.27 + 0.25 * std::sin(phase), -3.16 + 0.48 * std::sin(phase * 0.66)};
    if (target_kind == "drone" && !vary_altitude) {
      target.z = 0.96 + 0.07 * std::sin(elapsed * 0.9);
    } else if (vary_altitude && route == "simple") {
      target.z = 0.96 + 0.16 * std::sin(elapsed * 0.55);
    }
    return target;
  };
  while (running) {
    const double now = sim_time.load();
    if (now >= 0.0 && now < previous) {
      start = now;
      previous = motion_started = -1.0;
      motion_enabled.store(!mission);
      landing_clock = -1.0;
      landing_requested.store(false);
    }
    if (now >= 0.0 && now - previous >= 0.065) {
      if (start < 0.0) start = now;
      previous = now;
      const double startup_delay = vary_altitude && route != "simple" ? 4.0 : 0.0;
      if (motion_started < 0.0 && motion_enabled.load() && now - start >= startup_delay) {
        motion_started = now;
      }
      // In mission mode the target waits for the tracker's first visual lock.
      const double elapsed = motion_started < 0.0 ? 0.0 : now - motion_started;
      auto target = target_at(elapsed);
      if (landing_requested.load()) {
        if (landing_clock < 0.0 && clear_of_gate(target) && clear_of_gate(target_at(elapsed + braking_time / 2))) {
          landing_clock = now;
          approach_time = elapsed;
        }
        if (landing_clock >= 0.0) {
          const double elapsed_landing = now - landing_clock;
          const double brake = std::min(1.0, elapsed_landing / braking_time);
          target = target_at(approach_time + braking_time * (brake - brake * brake / 2));
          target.z += (touchdown_height - target.z) * smoothstep((elapsed_landing - braking_time) / 3.0);
        }
      }
      ignition::msgs::Pose pose;
      pose.set_name("office_moving_target");
      pose.mutable_position()->set_x(target.x);
      pose.mutable_position()->set_y(target.y);
      pose.mutable_position()->set_z(target.z);
      pose.mutable_orientation()->set_w(1.0);
      ignition::msgs::Boolean reply;
      bool accepted = false;
      if (node.Request("/world/indoor_office/set_pose", pose, 350, reply, accepted)
          && accepted && reply.data()) {
        auto *stamp = pose.mutable_header()->mutable_stamp();
        stamp->set_sec(static_cast<int64_t>(now));
        stamp->set_nsec(static_cast<int32_t>((now - std::floor(now)) * 1e9));
        auto *frame = pose.mutable_header()->add_data();
        frame->set_key("frame_id");
        frame->add_value("world");
        truth.Publish(pose);
        if (mission && landing_clock >= 0.0) {
          ignition::msgs::Boolean notice;
          notice.set_data(true);
          landing_started.Publish(notice);
        }
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}
