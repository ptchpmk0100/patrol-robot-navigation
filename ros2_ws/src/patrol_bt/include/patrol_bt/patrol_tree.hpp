// Patrol behaviour tree (ticket 35), BehaviorTree.CPP v4. ROS-free core: the navigation side is the Navigator interface, so the tree is tested
// by scenarios (an unreachable checkpoint, a corridor that closes) without a simulator.
//
//   Sequence
//     for each checkpoint i:  Fallback
//                               Sequence [ RetryUntilSuccessful(attempts) [ Sequence [ Recover, GoTo(i) ] ],  Inspect(i) ]
//                               SkipCheckpoint(i)               <- always succeeds, records the skip with its reason
//     Fallback  [ RetryUntilSuccessful(attempts) [ Sequence [ Recover, GoTo(dock) ] ],  MarkDockFailed ]
//
// An optional checkpoint is skipped after `attempts` failures; a required one too (a patrol must not hang), the verdict then says why. The mission
// always ends by trying the dock, for which the end of the time limit can be reserved (Settings::dock_reserve_s).
// The log records per checkpoint: status visited or skipped, the number of attempts, the reason, and the times.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace patrol_bt {

struct Checkpoint {
  std::string id;
  double x = 0, y = 0;
  double inspect_s = 0.0;
  bool optional = false;
};

enum class GoalStatus { kRunning, kSucceeded, kFailed };

// What the tree needs from the robot side. The ROS runner implements it with Nav2 actions; tests implement it with scripted outcomes.
class Navigator {
public:
  virtual ~Navigator() = default;
  virtual void start_goto(double x, double y) = 0;           // begin a navigation goal
  virtual GoalStatus poll() = 0;                             // the state of the current goal
  virtual void cancel() = 0;
  virtual void recover() = 0;                                // clear costmaps etc. before a retry
  virtual double now_s() const = 0;                          // mission clock (simulated seconds)
  // false while something outside the tree holds the robot still on purpose (the watchdog during a LiDAR gap, the localization recovery after a
  // kidnap). The tree cancels the goal, waits without using up an attempt, and sends it again when this is true.
  virtual bool ready() const { return true; }
  // true after a hard safety fault (a critical node died): the patrol ends at once, everything unfinished is skipped with the reason 'safety_stop'
  virtual bool abort_requested() const { return false; }
};

struct CheckpointLog {
  std::string id;
  std::string status = "pending";      // visited | skipped | pending
  std::string reason;                  // for skipped
  int attempts = 0;
  double t_first_goal_s = -1, t_done_s = -1;
};

struct PatrolLog {
  std::vector<CheckpointLog> checkpoints;
  CheckpointLog dock;
  bool finished = false;               // the tree ran to its end (not cancelled by the time limit)
  std::string to_json() const;
};

struct Settings {
  int attempts = 3;                    // goal attempts per checkpoint before it is skipped
  double goal_timeout_s = 150.0;       // one attempt may take this long (mission clock) before it is cancelled and counted as failed
  double time_limit_s = 600.0;         // the whole patrol
  double end_margin_s = 0.0;           // finish this long before the hard time limit
  double dock_reserve_s = 0.0;         // the last part of the time limit is kept for the dock: checkpoints are given up when it begins ("dock_reserve")
  double retry_wait_s = 0.0;           // wait after clearing the costmaps before the next attempt (lets the costmaps refill with fresh scans)
  double hold_grace_s = 0.0;           // a failure this soon after a hold ended does not use up an attempt (the stack is still settling)
  double max_hold_s = 180.0;           // longest wait for ready() before the attempt counts as failed ("hold_timeout")
  double inspect_margin_s = 0.0;       // added to every inspect time that is above zero (the evaluator wants the robot inside the radius for the whole time)
};

class PatrolTree {
public:
  PatrolTree(std::vector<Checkpoint> checkpoints, Checkpoint dock, Settings settings, std::shared_ptr<Navigator> nav);
  ~PatrolTree();
  // one tick of the tree; returns true when the patrol has ended (finished or out of time)
  bool tick();
  const PatrolLog & log() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace patrol_bt
