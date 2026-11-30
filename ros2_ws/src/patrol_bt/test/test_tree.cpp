// check-bt, part 1 (ticket 35): the patrol tree on scripted scenarios, no simulator. Each scenario states the expected log as literals.
#include <gtest/gtest.h>

#include <map>

#include "patrol_bt/patrol_tree.hpp"

using namespace patrol_bt;

namespace {

// A scripted robot: every goal takes `travel_s` of mission time; goals to listed points fail (immediately) or hang; the clock advances 0.1 s per tick (step()).
class Scripted : public Navigator {
public:
  double travel_s = 2.0;
  std::map<std::string, int> fail_first;     // key "x,y": the first N goals there fail, later ones succeed
  std::vector<std::string> hang;             // goals here never finish
  std::vector<std::string> always_fail;
  double close_at_s = -1;                    // from this time on, every goal to a listed key in `closed` fails
  std::vector<std::string> closed;
  int recovers = 0, cancels = 0;
  double abort_at_s = -1;
  bool abort_requested() const override { return abort_at_s >= 0 && t_ >= abort_at_s; }
  double hold_from_s = -1, hold_to_s = -1;     // ready() is false in [hold_from_s, hold_to_s)
  bool ready() const override { return !(hold_from_s >= 0 && t_ >= hold_from_s && t_ < hold_to_s); }
  std::vector<std::string> goals;
  void start_goto(double x, double y) override { key_ = k(x, y); goals.push_back(key_); began_ = t_; }
  void step() { t_ += 0.1; }
  GoalStatus poll() override {
    if (in(hang, key_)) { return GoalStatus::kRunning; }
    if (in(always_fail, key_) || (close_at_s >= 0 && t_ >= close_at_s && in(closed, key_))) { return GoalStatus::kFailed; }
    auto it = fail_first.find(key_);
    if (it != fail_first.end() && it->second > 0) { --it->second; return GoalStatus::kFailed; }
    return t_ - began_ >= travel_s ? GoalStatus::kSucceeded : GoalStatus::kRunning;
  }
  void cancel() override { ++cancels; }
  void recover() override { ++recovers; }
  double now_s() const override { return t_; }
  static std::string k(double x, double y) { return std::to_string(static_cast<int>(x)) + "," + std::to_string(static_cast<int>(y)); }
private:
  static bool in(const std::vector<std::string> & v, const std::string & s) { return std::find(v.begin(), v.end(), s) != v.end(); }
  double t_ = 0, began_ = 0;
  std::string key_;
};

std::vector<Checkpoint> three() { return {{"A", 1, 0, 0.0, false}, {"B", 2, 0, 1.0, false}, {"C", 3, 0, 0.0, true}}; }
Checkpoint dock() { return {"dock", 0, 0, 0.0, false}; }

// run until the tree ends (bounded)
const PatrolLog & run(PatrolTree & t, Scripted & nav) {
  for (int i = 0; i < 20000; ++i) {
    nav.step();
    if (t.tick()) { break; }
  }
  return t.log();
}

}  // namespace

TEST(Patrol, EverythingReachableVisitsAllInOrderAndEndsAtTheDock) {
  auto nav = std::make_shared<Scripted>();
  PatrolTree t(three(), dock(), Settings{}, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_TRUE(l.finished);
  for (const auto & c : l.checkpoints) { EXPECT_EQ(c.status, "visited") << c.id; EXPECT_EQ(c.attempts, 1) << c.id; }
  EXPECT_EQ(l.dock.status, "visited");
  EXPECT_EQ(nav->goals, (std::vector<std::string>{"1,0", "2,0", "3,0", "0,0"}));
  EXPECT_LT(l.checkpoints[0].t_done_s, l.checkpoints[1].t_done_s);
  EXPECT_LT(l.checkpoints[2].t_done_s, l.dock.t_done_s);
}

TEST(Patrol, InspectWaitsItsTimeOnTheMissionClock) {
  auto nav = std::make_shared<Scripted>();
  PatrolTree t(three(), dock(), Settings{}, nav);
  const PatrolLog & l = run(t, *nav);
  // B: goal ends at about 2 s after A (travel 2 s each plus A's visit), inspect 1 s: B is done at least 1 s after its goal succeeded
  EXPECT_GE(l.checkpoints[1].t_done_s - l.checkpoints[1].t_first_goal_s, 2.0 + 1.0 - 0.3);
}

TEST(Patrol, AnUnreachableCheckpointIsSkippedWithAReasonAfterTheAttemptsAndThePatrolGoesOn) {
  auto nav = std::make_shared<Scripted>();
  nav->always_fail = {"2,0"};
  PatrolTree t(three(), dock(), Settings{}, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "visited");
  EXPECT_EQ(l.checkpoints[1].status, "skipped");
  EXPECT_EQ(l.checkpoints[1].reason, "navigation_failed_after_3_attempts");
  EXPECT_EQ(l.checkpoints[1].attempts, 3);
  EXPECT_EQ(nav->recovers, 3 + 1 + 1 + 1) << "a recovery before every attempt";
  EXPECT_EQ(l.checkpoints[2].status, "visited");
  EXPECT_EQ(l.dock.status, "visited") << "the mission still ends at the dock";
}

TEST(Patrol, ATransientFailureIsRetriedAndTheCheckpointIsVisited) {
  auto nav = std::make_shared<Scripted>();
  nav->fail_first["2,0"] = 1;
  PatrolTree t(three(), dock(), Settings{}, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[1].status, "visited");
  EXPECT_EQ(l.checkpoints[1].attempts, 2);
}

TEST(Patrol, AGoalThatNeverFinishesIsCancelledAtTheTimeoutAndCountsAsAFailure) {
  auto nav = std::make_shared<Scripted>();
  nav->hang = {"1,0"};
  Settings s;
  s.attempts = 2;
  s.goal_timeout_s = 5.0;
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "skipped");
  EXPECT_EQ(l.checkpoints[0].reason, "goal_timeout_after_2_attempts");
  EXPECT_EQ(nav->cancels, 2);
  EXPECT_EQ(l.dock.status, "visited");
}

TEST(Patrol, ACorridorThatClosesLeavesLaterStopsSkippedAndEachOneHasItsReason) {
  auto nav = std::make_shared<Scripted>();
  nav->close_at_s = 3.0;                       // after A is visited, the way to B, C and the dock closes
  nav->closed = {"2,0", "3,0", "0,0"};
  PatrolTree t(three(), dock(), Settings{}, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "visited");
  EXPECT_EQ(l.checkpoints[1].status, "skipped");
  EXPECT_EQ(l.checkpoints[2].status, "skipped");
  EXPECT_EQ(l.dock.status, "skipped");
  EXPECT_EQ(l.dock.reason, "navigation_failed_after_3_attempts");
  EXPECT_TRUE(l.finished) << "a closed corridor must end the patrol, not hang it";
}

TEST(Patrol, TheTimeLimitEndsThePatrolAndEverythingLeftIsSkippedWithTheTimeLimitReason) {
  auto nav = std::make_shared<Scripted>();
  nav->travel_s = 4.0;
  Settings s;
  s.time_limit_s = 6.0;
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_TRUE(l.finished);
  EXPECT_EQ(l.checkpoints[0].status, "visited");
  EXPECT_EQ(l.checkpoints[1].status, "skipped");
  EXPECT_EQ(l.checkpoints[1].reason, "time_limit");
  EXPECT_EQ(l.dock.reason, "time_limit");
}

TEST(Patrol, TheDockIsGivenUpAtTheTimeLimitMinusTheEndMargin) {
  auto nav = std::make_shared<Scripted>();
  nav->hang = {"0,0"};
  Settings s;
  s.time_limit_s = 20.0;
  s.end_margin_s = 5.0;
  PatrolTree t({}, dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.dock.status, "skipped");
  EXPECT_EQ(l.dock.reason, "time_limit");
  EXPECT_NEAR(l.dock.t_done_s, 15.0, 0.5);
}

TEST(Patrol, ACheckpointIsGivenUpAtTheTimeLimitMinusTheEndMarginAndDockReserve) {
  auto nav = std::make_shared<Scripted>();
  nav->hang = {"1,0"};
  Settings s;
  s.time_limit_s = 30.0;
  s.end_margin_s = 5.0;
  s.dock_reserve_s = 8.0;
  PatrolTree t({{"A", 1, 0, 0.0, false}}, dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "skipped");
  EXPECT_EQ(l.checkpoints[0].reason, "dock_reserve");
  EXPECT_NEAR(l.checkpoints[0].t_done_s, 17.0, 0.5);
}

TEST(Patrol, AZeroEndMarginKeepsTheOldTimeLimitBehaviour) {
  auto nav = std::make_shared<Scripted>();
  nav->hang = {"0,0"};
  Settings s;
  s.time_limit_s = 20.0;
  s.end_margin_s = 0.0;
  PatrolTree t({}, dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.dock.status, "skipped");
  EXPECT_EQ(l.dock.reason, "time_limit");
  EXPECT_NEAR(l.dock.t_done_s, 20.0, 0.5);
}

TEST(Patrol, TheLogIsJsonWithEveryField) {
  auto nav = std::make_shared<Scripted>();
  PatrolTree t(three(), dock(), Settings{}, nav);
  const std::string j = run(t, *nav).to_json();
  EXPECT_NE(j.find("\"finished\":true"), std::string::npos);
  EXPECT_NE(j.find("\"id\":\"B\",\"status\":\"visited\""), std::string::npos);
  EXPECT_NE(j.find("\"dock\":{\"id\":\"dock\""), std::string::npos);
}

TEST(Patrol, AHoldFromOutsideCancelsTheGoalWaitsAndResendsWithoutUsingUpAnAttempt) {
  auto nav = std::make_shared<Scripted>();
  nav->hold_from_s = 1.0;                      // for example a five second LiDAR gap while driving to A
  nav->hold_to_s = 6.0;
  PatrolTree t(three(), dock(), Settings{}, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "visited");
  EXPECT_EQ(l.checkpoints[0].attempts, 1) << "the interrupted attempt does not count";
  EXPECT_EQ(nav->cancels, 1);
  EXPECT_GE(l.checkpoints[0].t_done_s, 6.0 + 2.0 - 0.3) << "A is reached only after the hold, travel takes 2 s";
  EXPECT_EQ(l.dock.status, "visited");
}

TEST(Patrol, AHoldThatNeverEndsFailsTheAttemptsWithTheHoldTimeoutReason) {
  auto nav = std::make_shared<Scripted>();
  nav->hold_from_s = 0.0;
  nav->hold_to_s = 1e9;
  Settings s;
  s.max_hold_s = 10.0;
  s.attempts = 2;
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "skipped");
  EXPECT_EQ(l.checkpoints[0].reason, "hold_timeout_after_0_attempts");
  EXPECT_TRUE(l.finished);
}

TEST(Patrol, TheInspectMarginIsAddedOnlyToInspectsAboveZero) {
  auto nav = std::make_shared<Scripted>();
  Settings s;
  s.inspect_margin_s = 1.0;
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_GE(l.checkpoints[1].t_done_s - l.checkpoints[1].t_first_goal_s, 2.0 + 1.0 + 1.0 - 0.3);       // B: travel 2 + inspect 1 + margin 1
  EXPECT_LE(l.checkpoints[0].t_done_s - l.checkpoints[0].t_first_goal_s, 2.0 + 0.5);                    // A: no inspect, no margin
}

TEST(Patrol, AHardSafetyFaultEndsThePatrolAtOnceAndSkipsEverythingLeftWithTheSafetyStopReason) {
  auto nav = std::make_shared<Scripted>();
  nav->abort_at_s = 3.0;
  PatrolTree t(three(), dock(), Settings{}, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_TRUE(l.finished);
  EXPECT_EQ(l.checkpoints[0].status, "visited");
  EXPECT_EQ(l.checkpoints[1].status, "skipped");
  EXPECT_EQ(l.checkpoints[1].reason, "safety_stop");
  EXPECT_EQ(l.dock.reason, "safety_stop");
  EXPECT_EQ(nav->cancels, 1);
}

TEST(Patrol, ARetryWaitsBeforeTheNextAttemptAndAFailureRightAfterAHoldIsFree) {
  auto nav = std::make_shared<Scripted>();
  nav->fail_first["1,0"] = 2;
  Settings s;
  s.retry_wait_s = 3.0;
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "visited");
  EXPECT_EQ(l.checkpoints[0].attempts, 3);
  EXPECT_GE(l.checkpoints[0].t_done_s, 3.0 * 3 + 2.0 - 0.5) << "three recoveries of 3 s before the third goal succeeds after 2 s";
}

TEST(Patrol, AFailureWithinTheGraceAfterAHoldDoesNotUseUpAnAttempt) {
  auto nav = std::make_shared<Scripted>();
  nav->hold_from_s = 0.0;                        // the robot is held from the start, released at 2 s
  nav->hold_to_s = 2.0;
  nav->fail_first["1,0"] = 1;                   // the first goal after the hold fails once
  Settings s;
  s.hold_grace_s = 10.0;
  s.attempts = 1;                               // with a single attempt the checkpoint would be skipped if that failure counted
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].status, "visited");
}

TEST(Patrol, ACheckpointStillBeingTriedWhenTheDockReserveBeginsIsGivenUpAndTheDockIsReached) {
  auto nav = std::make_shared<Scripted>();
  nav->travel_s = 4.0;
  nav->hang = {"3,0"};                          // C never finishes
  Settings s;
  s.time_limit_s = 30.0;
  s.dock_reserve_s = 8.0;                       // checkpoints may use the first 22 s
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[2].status, "skipped");
  EXPECT_EQ(l.checkpoints[2].reason, "dock_reserve");
  EXPECT_NEAR(l.checkpoints[2].t_done_s, 22.0, 0.5);
  EXPECT_EQ(l.dock.status, "visited");
}

TEST(Patrol, InsideTheDockReserveNoRecoveryIsWaitedForACheckpoint) {
  auto nav = std::make_shared<Scripted>();
  nav->travel_s = 4.0;
  nav->hang = {"1,0"};                          // A never finishes, so the reserve begins while A is being tried
  Settings s;
  s.time_limit_s = 20.0;
  s.dock_reserve_s = 10.0;
  s.retry_wait_s = 3.0;
  PatrolTree t(three(), dock(), s, nav);
  const PatrolLog & l = run(t, *nav);
  EXPECT_EQ(l.checkpoints[0].reason, "dock_reserve");
  EXPECT_EQ(l.checkpoints[2].reason, "dock_reserve");
  EXPECT_LT(l.checkpoints[2].t_done_s, 10.0 + 0.5) << "the later checkpoints are skipped at once";
  EXPECT_EQ(l.dock.status, "visited");
  EXPECT_EQ(nav->recovers, 2) << "one before the first goal to A, one before the dock";
}
