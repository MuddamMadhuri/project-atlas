# Level 2 Optimization Notes

## 1. Baseline Capture
Before making any edits to `candidate/controller/missionController.js` or `candidate/strategies/planner.js`, the unmodified Level 1 controller was benchmarked across all 6 scenarios (2 seeded runs each, `startSeed=100`) and saved to `candidate/experiments/baseline_metrics.json`:
- **Aggregate Baseline:** `12/12` pass (`0` collisions, `0` violations) | `avgSimTime = 6.8809 s` | `avgJointMovement = 9.8486 rad` | `avgPathLength = 1.9144 m` | `avgCommandCount = 9.5`
- **Worst Bottlenecks Identified:**
  1. **Artificial speed cap (`0.85` / `0.55`):** Controller capped transit at `0.85` and linear approach at `0.55` (influenced by `REC-02`'s debunked `0.80` myth), whereas `ROBOT_MODEL.timing.maxSpeedScale = 1.0`.
  2. **Linear mode ramp penalty (`0.25 / speedScale`):** `SimulationEngine.moveToPose(..., { mode: 'linear' })` adds `0.25 / speedScale` ramp overhead on top of `0.15 s` command overhead (`~0.60 s` overhead at `0.55`).
  3. **Suboptimal IK branch selection in `efficiency_corridor` (`12.6686 rad`):** `planToPose` accepted any collision-free `direct` IK branch before checking 1-hop corridor via-points, causing an `8.0 rad` wrist-flipped transit instead of routing cleanly through the mid-height corridor (`z ≈ 0.36–0.44 m`).
  4. **Redundant post-release retract & over-tall approach offset (`0.12 m`):** Every run spent `1` extra move command retracting after `openGripper()` when all mission criteria were already satisfied, and `0.12 m` vertical approach added unnecessary vertical travel. (On `soak_test_fault`, `GRIPPER_SLIP_FAULT` also triggered an unnecessary retract-and-reapproach cycle even though the TCP was already centered over `EM-01`.)

## 2. Hypotheses & Changes Applied
1. **Speed & Overhead Optimization (`missionController.js`, `planner.js`):** Raised `TRANSIT_SPEED` and `APPROACH_SPEED` to the documented `1.0` limit, switched verified collision-free vertical pick/place approaches (`safeLinearMove`) to joint-space `moveJoints` (saving `0.25 s` linear ramp overhead per vertical segment while preserving `moveToPose(..., { mode: 'linear' })` as fallback), and removed the redundant post-release retract.
2. **Time-Optimal Branch vs. Via-Point Scoring (`planner.js`):** Added `estimatePathDuration` using the robot's exact trapezoidal velocity/acceleration limits and `0.15 s` command overhead so `planToPose` compares alternate-branch direct moves against 1-hop corridor via-points instead of accepting a high-angle wrist flip.
3. **Approach Offset Tuning (`0.100 m`):** Tested `0.070 m` vs `0.085 m` vs `0.095 m` vs `0.100 m`. At `0.070 m`, `obstacle_inner_block` forced `q2` to lean forward so `upper_arm` grazed `inner_equipment_rack` (`[0.18, ±0.07, 0.48]`), inflating transit to `21.18 rad`. Setting `PRE_GRASP_OFFSET_Z = 0.100 m` and `PRE_PLACE_OFFSET_Z = 0.100 m` kept `upper_arm` clear, restored a direct `home -> preGrasp` move, and cut `obstacle_inner_block` joint travel back down to `8.84 rad`.
4. **In-Place Slip Recovery (`missionController.js`):** On `GRIPPER_SLIP_FAULT` (when already aligned at `graspPose`), `openGripper()` retries `closeGripper()` without an extra retract-and-descend cycle.

## 3. Before vs. After Benchmark Results (`--runs 2`, `startSeed=100`)
| Scenario | Baseline Time | Optimized Time | Baseline Joint | Optimized Joint | Baseline Cmds | Optimized Cmds |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 5.9471 s | **4.4105 s** | 7.2398 rad | **6.6495 rad** | 8 | **7** |
| `obstacle_barrier` | 6.5219 s | **4.9426 s** | 9.2029 rad | **8.7156 rad** | 9 | **8** |
| `obstacle_pillar_shifted` | 6.4962 s | **5.1105 s** | 10.3246 rad | 10.5069 rad | 9 | **8** |
| `obstacle_inner_block` | 6.5206 s | **4.9690 s** | 9.3729 rad | **8.8396 rad** | 9 | **8** |
| `efficiency_corridor` | 6.9782 s | **5.3890 s** | 12.6686 rad | **8.3086 rad** | 9 | 9 |
| `soak_test_fault` | 8.8213 s | **6.7315 s** | 10.2826 rad | **9.7233 rad** | 13 | **12** |
| **Aggregate** | **6.8809 s** | **5.2588 s (+23.57%)** | **9.8486 rad** | **8.7906 rad (+10.74%)** | **9.5** | **8.67 (+8.74%)** |

Aggregate TCP path length also improved from `1.9144 m` to `1.7555 m` (**+8.30%**), with `12/12` passes, `0` collisions, and `0` constraint violations.

## 4. Trade-Offs Accepted
- Reduced transit collision safety margin from `0.004 m` to `0.002 m` (swept checks still enforce full capsule + carried OBB geometry every `10 mm` / `0.015 rad`).
- Replaced short vertical Cartesian linear moves with swept-verified joint-space moves (`safeLinearMove` falls back to `mode: 'linear'` if any joint-arc step collides), accepting sub-2 mm vertical arc curvature in exchange for eliminating the `0.25 s` linear ramp overhead per vertical segment.
- Omitting post-release retract leaves the open gripper `6 mm` above the placed module's resting center at mission end, which is collision-free and satisfies all completion criteria while cutting `1` command and `~0.5 s` per run.
