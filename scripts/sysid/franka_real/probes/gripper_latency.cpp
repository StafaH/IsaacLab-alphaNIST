// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Direct libfranka gripper timing (no ROS). Gripper only; never touches the arm.
// Usage: gripper_latency <robot_ip> <out.csv>
#include <franka/gripper.h>
#include <franka/exception.h>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double now_s(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: gripper_latency <robot_ip> <out.csv>\n"; return 2; }
  const auto t0 = Clock::now();
  // One connection only: the Hand drops an earlier connection when a new one opens.
  // State is polled from a second thread on the same object, as franka_gripper_node does.
  franka::Gripper gripper(argv[1]);
  std::mutex m; std::vector<std::string> rows; std::atomic<bool> run{true};
  auto log = [&](const std::string& s) { std::lock_guard<std::mutex> l(m); rows.push_back(s); };
  std::thread poll([&] {
    while (run) {
      franka::GripperState s = gripper.readOnce();
      log(std::to_string(now_s(t0)) + ",state," + std::to_string(s.width) + "," + std::to_string(s.time.toSec()));
    }
  });
  struct Move { double w, v; };
  const std::vector<Move> seq = {{0.08, 0.05}, {0.0, 0.05}, {0.08, 0.05}, {0.0, 0.1}, {0.08, 0.1}, {0.0, 0.02}, {0.08, 0.02}};
  for (size_t i = 0; i < seq.size(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    log(std::to_string(now_s(t0)) + ",sent," + std::to_string(seq[i].w) + "," + std::to_string(seq[i].v));
    bool ok = false;
    try { ok = gripper.move(seq[i].w, seq[i].v); } catch (const franka::Exception& e) { std::cerr << e.what() << "\n"; }
    log(std::to_string(now_s(t0)) + ",done," + std::to_string(ok) + ",0");
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  run = false; poll.join();
  std::ofstream f(argv[2]); f << "t,kind,a,b\n"; for (auto& r : rows) f << r << "\n";
  std::cout << "wrote " << rows.size() << " rows\n";
  return 0;
}
