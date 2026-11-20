// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Non-blocking Franka Hand bridge (runs on the control PC in place of franka_gripper_node).
//
// Policy interface (same semantics as the sim gripper model):
//   ~command  std_msgs/Int8               0 = open, 1 = close (grasp); publish every policy step.
//             A *change* is accepted at most once per accept_period; other messages are ignored.
//   ~move     std_msgs/Float64MultiArray  [width_m, speed_mps]; explicit move (sysid), accepted at once.
// Outputs:
//   joint_states_topic  sensor_msgs/JointState  finger positions (width/2 each), for frankapy compatibility
//   ~state    std_msgs/Float64MultiArray  [t, accepted_cmd, time_since_accept, phase, width, is_grasped,
//                                          last_result, accepted_seq]
//             accepted_cmd: -1 none, 0 open, 1 close, 2 move; phase: 0 idle, 1 executing, 2 stopping;
//             last_result: -1 none, 0 failed/aborted, 1 ok
//   log_path  CSV of every event and gripper state sample.
// Execution: one command at a time through libfranka. If a command is accepted while another is
// executing, Gripper::stop() is called from a separate thread and the new command runs as soon as the
// old one returns (it does not queue behind it). A command superseded before it started is dropped.
#include <franka/exception.h>
#include <franka/gripper.h>
#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/Int8.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

namespace {

constexpr double kMaxWidth = 0.08;
constexpr double kMaxSpeed = 0.1;
constexpr double kMaxForce = 40.0;

double steady_now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double wall_now() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

struct Command {
  enum Kind { kOpen = 0, kClose = 1, kMove = 2 } kind;
  double width;
  double speed;
  int seq;
};

class EventLog {
 public:
  explicit EventLog(const std::string& path) : out_(path, std::ofstream::out | std::ofstream::app) {
    out_.precision(17);
    out_ << "t_steady,t_wall,event,seq,a,b,c,text\n";
  }
  void write(const std::string& event, int seq, double a = NAN, double b = NAN, double c = NAN,
             const std::string& text = "") {
    std::lock_guard<std::mutex> lock(mu_);
    out_ << steady_now() << "," << wall_now() << "," << event << "," << seq << "," << a << "," << b
         << "," << c << "," << text << "\n";
    if (++lines_ % 50 == 0) out_.flush();
  }
  void flush() {
    std::lock_guard<std::mutex> lock(mu_);
    out_.flush();
  }

 private:
  std::mutex mu_;
  std::ofstream out_;
  long lines_ = 0;
};

class Bridge {
 public:
  Bridge(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
    pnh.param<std::string>("robot_ip", robot_ip_, "172.16.0.2");
    pnh.param<std::string>("joint_states_topic", joint_states_topic_, "/franka_gripper_1/joint_states");
    pnh.param<std::string>("log_path", log_path_, "gripper_bridge_log.csv");
    pnh.param("rate_hz", rate_hz_, 25.0);
    pnh.param("accept_period", accept_period_, 1.0);
    pnh.param("open_width", open_width_, 0.08);
    pnh.param("open_speed", open_speed_, 0.1);
    pnh.param("grasp_width", grasp_width_, 0.0);
    pnh.param("grasp_speed", grasp_speed_, 0.1);
    pnh.param("grasp_force", grasp_force_, 20.0);
    pnh.param("grasp_epsilon_inner", eps_inner_, 0.005);
    pnh.param("grasp_epsilon_outer", eps_outer_, 0.08);
    validate(open_width_, open_speed_);
    validate(grasp_width_, grasp_speed_);
    if (!(grasp_force_ > 0 && grasp_force_ <= kMaxForce)) throw std::invalid_argument("grasp_force out of range");

    log_ = std::make_unique<EventLog>(log_path_);
    gripper_ = std::make_unique<franka::Gripper>(robot_ip_);
    log_->write("connected", -1, NAN, NAN, NAN, robot_ip_);

    joint_pub_ = nh.advertise<sensor_msgs::JointState>(joint_states_topic_, 10);
    state_pub_ = pnh.advertise<std_msgs::Float64MultiArray>("state", 10);
    cmd_sub_ = pnh.subscribe("command", 10, &Bridge::onCommand, this);
    move_sub_ = pnh.subscribe("move", 10, &Bridge::onMove, this);
  }

  void run() {
    std::thread state_thread(&Bridge::stateLoop, this);
    std::thread exec_thread(&Bridge::execLoop, this);
    ros::Rate rate(rate_hz_);
    while (ros::ok()) {
      ros::spinOnce();
      tick();
      publishState();
      rate.sleep();
    }
    shutdown(state_thread, exec_thread);
  }

 private:
  static void validate(double width, double speed) {
    if (!(width >= 0.0 && width <= kMaxWidth && speed > 0.0 && speed <= kMaxSpeed)) {
      throw std::invalid_argument("gripper width/speed out of range");
    }
  }

  void onCommand(const std_msgs::Int8::ConstPtr& msg) {
    if (msg->data != 0 && msg->data != 1) return;
    if (msg->data != desired_) log_->write("desired_change", -1, msg->data);
    desired_ = msg->data;
  }

  void onMove(const std_msgs::Float64MultiArray::ConstPtr& msg) {
    if (msg->data.size() != 2) return;
    try {
      validate(msg->data[0], msg->data[1]);
    } catch (const std::exception&) {
      log_->write("move_rejected", -1, msg->data[0], msg->data[1]);
      return;
    }
    submit(Command{Command::kMove, msg->data[0], msg->data[1], ++seq_});
  }

  // Accept a change of the binary command at most once per accept_period.
  void tick() {
    if (desired_ < 0 || desired_ == accepted_binary_) return;
    const double now = steady_now();
    if (now - t_accept_ < accept_period_) return;
    accepted_binary_ = desired_;
    if (desired_ == 0) {
      submit(Command{Command::kOpen, open_width_, open_speed_, ++seq_});
    } else {
      submit(Command{Command::kClose, grasp_width_, grasp_speed_, ++seq_});
    }
  }

  void submit(const Command& cmd) {
    std::lock_guard<std::mutex> lock(mu_);
    t_accept_ = steady_now();
    accepted_kind_ = cmd.kind;
    accepted_seq_ = cmd.seq;
    if (has_pending_) log_->write("superseded", pending_.seq);
    pending_ = cmd;
    has_pending_ = true;
    log_->write("accept", cmd.seq, cmd.kind, cmd.width, cmd.speed);
    if (executing_ && !stopping_) {
      stopping_ = true;
      if (stop_thread_.joinable()) stop_thread_.join();
      stop_thread_ = std::thread([this, seq = executing_seq_] {
        log_->write("stop_sent", seq);
        bool ok = false;
        std::string err;
        try {
          ok = gripper_->stop();
        } catch (const franka::Exception& e) {
          err = e.what();
        }
        log_->write("stop_done", seq, ok, NAN, NAN, err);
        std::lock_guard<std::mutex> l(mu_);
        stopping_ = false;
      });
    }
    cv_.notify_all();
  }

  void execLoop() {
    while (true) {
      Command cmd;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return has_pending_ || quit_; });
        if (quit_) return;
        cmd = pending_;
        has_pending_ = false;
        executing_ = true;
        executing_seq_ = cmd.seq;
      }
      log_->write("start", cmd.seq, cmd.kind, cmd.width, cmd.speed);
      bool ok = false;
      std::string err;
      try {
        if (cmd.kind == Command::kClose) {
          ok = gripper_->grasp(cmd.width, cmd.speed, grasp_force_, eps_inner_, eps_outer_);
        } else {
          ok = gripper_->move(cmd.width, cmd.speed);
        }
      } catch (const franka::Exception& e) {
        err = e.what();
      }
      log_->write("done", cmd.seq, ok, NAN, NAN, err);
      std::lock_guard<std::mutex> lock(mu_);
      executing_ = false;
      last_result_ = ok ? 1 : 0;
    }
  }

  void stateLoop() {
    while (!quit_) {
      franka::GripperState s;
      try {
        s = gripper_->readOnce();
      } catch (const franka::Exception& e) {
        log_->write("read_error", -1, NAN, NAN, NAN, e.what());
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        width_ = s.width;
        is_grasped_ = s.is_grasped;
      }
      log_->write("state", -1, s.width, s.time.toSec(), s.is_grasped);
      sensor_msgs::JointState js;
      js.header.stamp = ros::Time::now();
      js.name = {"panda_finger_joint1", "panda_finger_joint2"};
      js.position = {s.width / 2.0, s.width / 2.0};
      js.velocity = {0.0, 0.0};
      js.effort = {0.0, 0.0};
      joint_pub_.publish(js);
    }
  }

  void publishState() {
    std_msgs::Float64MultiArray m;
    std::lock_guard<std::mutex> lock(mu_);
    const double phase = stopping_ ? 2.0 : (executing_ || has_pending_ ? 1.0 : 0.0);
    m.data = {ros::Time::now().toSec(),
              accepted_seq_ > 0 ? static_cast<double>(accepted_kind_) : -1.0,
              accepted_seq_ > 0 ? steady_now() - t_accept_ : -1.0,
              phase,
              width_,
              is_grasped_ ? 1.0 : 0.0,
              static_cast<double>(last_result_),
              static_cast<double>(accepted_seq_)};
    state_pub_.publish(m);
  }

  void shutdown(std::thread& state_thread, std::thread& exec_thread) {
    bool was_executing;
    {
      std::lock_guard<std::mutex> lock(mu_);
      quit_ = true;
      was_executing = executing_;
    }
    cv_.notify_all();
    if (was_executing) {
      try {
        gripper_->stop();
      } catch (const franka::Exception&) {
      }
    }
    if (stop_thread_.joinable()) stop_thread_.join();
    exec_thread.join();
    state_thread.join();
    log_->write("shutdown", -1);
    log_->flush();
  }

  std::string robot_ip_, joint_states_topic_, log_path_;
  double rate_hz_, accept_period_, open_width_, open_speed_, grasp_width_, grasp_speed_, grasp_force_,
      eps_inner_, eps_outer_;

  std::unique_ptr<EventLog> log_;
  std::unique_ptr<franka::Gripper> gripper_;
  ros::Publisher joint_pub_, state_pub_;
  ros::Subscriber cmd_sub_, move_sub_;

  // Written only from the main (ROS) thread.
  int desired_ = -1;
  int accepted_binary_ = -1;
  int seq_ = 0;

  // Shared between threads; guarded by mu_.
  std::mutex mu_;
  std::condition_variable cv_;
  Command pending_{Command::kOpen, 0, 0, 0};
  bool has_pending_ = false;
  bool executing_ = false;
  bool stopping_ = false;
  int executing_seq_ = 0;
  int accepted_seq_ = 0;
  Command::Kind accepted_kind_ = Command::kOpen;
  double t_accept_ = -1e9;
  int last_result_ = -1;
  double width_ = NAN;
  bool is_grasped_ = false;
  std::thread stop_thread_;
  std::atomic<bool> quit_{false};
};

}  // namespace

int main(int argc, char** argv) {
  ros::init(argc, argv, "gripper_bridge");
  ros::NodeHandle nh, pnh("~");
  try {
    Bridge bridge(nh, pnh);
    bridge.run();
  } catch (const std::exception& e) {
    ROS_FATAL("gripper_bridge: %s", e.what());
    return 1;
  }
  return 0;
}
