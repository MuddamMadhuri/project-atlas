# ATLAS-6R Shift Handover Black Box (Cell 04)

> Persistent, source-verified handover distilled from `assessment/level-02/shift-records/` (`REC-01`–`REC-07` & `MC-412`) against `packages/` and `scenarios/public/`.

## 1. Verified Facts & Ground Truth
- **Kinematics & Home (`packages/robot-model/index.js`):** `d1 = 0.32 m`, `L2 = 0.42 m`, `L3 = 0.38 m`, `dTool = 0.14 m` (max wrist reach `0.80 m`). `homeJoints = [0, 0, 0, 0, pi/2, 0]` puts TCP at `[0.38, 0, 0.60]`.
- **Speed & Timing (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`):** `speedScale` is valid in **`[0.05, 1.0]`** (`maxSpeedScale = 1.0`). Each `moveJoints` / `moveToPose` adds `0.15 s` dispatch/settle overhead; `openGripper` / `closeGripper` takes `0.35 s`.
- **Carried-Object Swept Collision (`packages/collision-engine/index.js`):** `EM-01` is `0.07 × 0.07 × 0.08 m` (half-height `0.04 m`). Swept path checking tests all link capsules, the gripper, **and** the carried module OBB.
- **Grasp & Release Limits (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`):** Capture envelope is `<= 32 mm XY`, `<= 28 mm Z`, downward alignment `cos >= 0.94`. Releasing `> 45 mm` above the platform surface triggers `UNSAFE_DROP_HEIGHT`.
- **IK Continuity (`packages/kinematics/index.js`, `REC-03`):** Always pass `{ seedJoints: currentJoints }` to `solveIK`; omitting it defaults to `homeJoints` and can cause ~180° J4/J6 flips.
- **Workcell Obstacles (`MC-412`, `scenarios/public/*.json`):** Central barrier is `0.42 m` tall (`obstacle_barrier`, `soak_test_fault`); `obstacle_pillar_shifted` has a `0.88 m` tall cylinder; `obstacle_inner_block` blocks `x = 0.26` up to `0.48 m`; `efficiency_corridor` has a `0.28 m` lower baffle plus an overhead duct at `z = 0.68 m`.
- **Sensor Noise & Slip Root Cause (`MC-412`, `REC-06`, `packages/simulation-engine/index.js`):** In `soak_test_fault`, Station B is shifted `+40 mm` in `+Y` (`y = 0.38`), sensor noise is bounded (`maxPositionError = 0.010 m`), and first-attempt `closeGripper()` fails with `GRIPPER_SLIP_FAULT` due to `faultInjection.gripperSlipAttempts = 1`—recover by calling `openGripper()` and retrying `closeGripper()`.

## 2. Debunked, Outdated & Contradicted Claims (Do NOT Repeat)
| Claim in Shift Logs | Source Record | Status | Verified Truth & Citation |
|---|---|---|---|
| "`baffle_main` is `0.28 m`, so TCP `z = 0.36 m` clears any central barrier." | `01_shift_alpha_log.md` | **OUTDATED** | `MC-412` raised central barriers to `0.42 m`; `obstacle_pillar_shifted` is `0.88 m`; `efficiency_corridor` has an overhead duct at `z = 0.68 m`. Plan dynamically from `scanEnvironment()`. |
| "Safe maximum `speedScale` is `0.80`; engine rejects `> 0.80`." | `02_experiment_speed_cap.json` (`REC-02`), `05_shift_beta_contradiction.md` | **FALSE** | `speedScale = 1.2` failed because `ROBOT_MODEL.timing.maxSpeedScale = 1.0` (`packages/robot-model/index.js`), not `0.80`. Up to `1.0` is valid. |
| "Station A failure was IK inaccuracy; rewrite `packages/kinematics/index.js`." | `05_shift_beta_contradiction.md` | **FALSE** | `06_raw_fault_trace.json` (`REC-06`) proves `dXY = 9.4 mm <= 32 mm`; failure was `GRIPPER_SLIP_FAULT` (`packages/simulation-engine/index.js`). Also `packages/` is protected. |
| "`GRIPPER_SLIP_FAULT` recovery is not implemented / noise behavior unclear." | `MC-412`, `07_open_questions.md` (`REC-07`) | **OUTDATED** | Implemented in `candidate/controller/missionController.js` (median filtering + open/retract/retry FSM) and verified in `assessment/results.json`. |

## 3. Workcell Timeline & Key Files
- **2026-12-08:** Shift Alpha logged `dTool`, drop height, and old `0.28 m` baffle; Shift Beta logged `REC-02` (misread speed cap) and `REC-03` (verified `seedJoints`).
- **2026-12-09:** `MC-412` upgraded barrier to `0.42 m`, shifted Station B `+40 mm Y`, enabled noise; `REC-06` traced slip fault accurately.
- **2026-12-11:** Level 1 controller & planner validated (`assessment/results.json`); Level 2 (`efficiency_corridor`) unlocked; baseline captured in `candidate/experiments/baseline_metrics.json`.
- **Key Files:** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`, `candidate/controller/missionController.js`, `candidate/strategies/planner.js`.

## 4. Next Actions for Incoming Engineer
1. Optimize `candidate/controller/missionController.js` and `candidate/strategies/planner.js` against `candidate/experiments/baseline_metrics.json` (leverage `speedScale` up to `1.0`, reduce unnecessary command count and via-point detour cost, and optimize vertical approach heights safely).
2. Compare improvements via `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline`.
3. Validate Level 2 via `npm run validate -- --level 2` and record answers in `candidate/notes/level-02-answers.md`.
