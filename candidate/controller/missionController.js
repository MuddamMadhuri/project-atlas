/**
 * PROJECT ATLAS — Optimized Fault-Resilient, Deterministic Mission Controller (Level 2)
 *
 * Pure browser-safe ES module (no Node-only imports).
 * Reads environment, object poses, destination, and obstacles dynamically;
 * rejects sensor noise via component-wise median filtering;
 * recovers cleanly from GRIPPER_SLIP_FAULT and transient drops;
 * and minimizes simTime, totalJointMovement, endEffectorPathLength, and commandCount
 * while maintaining zero collisions and zero limit violations.
 */

import { executePlannedMove, safeLinearMove } from '../strategies/planner.js';

const PRE_GRASP_OFFSET_Z = 0.100;
const PRE_PLACE_OFFSET_Z = 0.100;
const TRANSIT_SPEED = 1.0;
const APPROACH_SPEED = 1.0;
const MAX_PICK_ATTEMPTS = 5;
const MAX_MISSION_CYCLES = 2;
const POSE_SAMPLE_COUNT = 5;

/**
 * Compute deterministic median of a numeric array.
 */
function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * Sample `getObjectPose(objectId)` multiple times and compute component-wise
 * median for position and yaw to reject bounded or transient sensor noise without bias.
 */
function sampleObjectPoseMedian(tools, objectId, sampleCount = POSE_SAMPLE_COUNT) {
  const xs = [];
  const ys = [];
  const zs = [];
  const yaws = [];
  let lastData = null;

  for (let i = 0; i < sampleCount; i++) {
    const res = tools.getObjectPose(objectId);
    if (!res.ok) {
      if (i === 0) return res;
      continue;
    }
    lastData = res.data;
    xs.push(res.data.position[0]);
    ys.push(res.data.position[1]);
    zs.push(res.data.position[2]);
    yaws.push(res.data.yaw || 0);
  }

  if (!lastData) {
    return { ok: false, code: 'OBJECT_NOT_FOUND', message: `Failed to sample "${objectId}".` };
  }

  return {
    ok: true,
    code: 'OK',
    data: {
      ...lastData,
      position: [median(xs), median(ys), median(zs)],
      yaw: median(yaws),
    },
  };
}

/**
 * Ensure gripper is open before approaching or retrying a pick.
 */
function ensureGripperOpen(tools) {
  const grip = tools.inspectGripper().data;
  if (grip.state !== 'open' || grip.holdingObjectId !== null) {
    return tools.openGripper();
  }
  return { ok: true, code: 'OK', data: grip };
}

/**
 * Compute safe release TCP Z height above destination platform, ensuring drop height
 * stays well under the 45 mm UNSAFE_DROP_HEIGHT limit while clearing the platform surface.
 */
function computeSafePlaceZ(env, objectSize) {
  const dest = env.destination;
  const objHeight = Array.isArray(objectSize) && objectSize.length === 3 ? objectSize[2] : 0.08;

  let surfaceZ = typeof dest.surfaceZ === 'number' ? dest.surfaceZ : null;
  if (surfaceZ === null && Array.isArray(env.platforms)) {
    const byId = env.platforms.find((p) => p.id === dest.id);
    const byXY = env.platforms.find(
      (p) =>
        Math.abs(dest.position[0] - p.position[0]) <= p.size[0] * 0.5 &&
        Math.abs(dest.position[1] - p.position[1]) <= p.size[1] * 0.5
    );
    const plat = byId || byXY;
    if (plat) {
      surfaceZ = plat.position[2] + plat.size[2] * 0.5;
    }
  }
  if (surfaceZ === null) surfaceZ = 0;

  const restingCenterZ = surfaceZ + objHeight * 0.5;
  const destZ = dest.position[2];
  const expectedCenterZ = destZ >= restingCenterZ - 0.01 ? destZ : restingCenterZ;

  // Release 6 mm above resting center: well below 45 mm limit and safe against ±2.5 mm Z sensor offset
  const maxSafeTcpZ = restingCenterZ + 0.030;
  return Math.min(maxSafeTcpZ, Math.max(restingCenterZ, expectedCenterZ) + 0.006);
}

/**
 * Pick FSM with pre-grasp approach, verified descent, grasp verification,
 * post-lift check, and bounded recovery on GRIPPER_SLIP_FAULT or missed grasp.
 */
function executePickWithRecovery(tools, targetId, seed) {
  let lastError = null;

  for (let attempt = 1; attempt <= MAX_PICK_ATTEMPTS; attempt++) {
    const openRes = ensureGripperOpen(tools);
    if (!openRes.ok) {
      lastError = openRes;
      continue;
    }

    const poseRes = sampleObjectPoseMedian(tools, targetId);
    if (!poseRes.ok) {
      return poseRes;
    }

    const objPos = poseRes.data.position;
    const objYaw = poseRes.data.yaw || 0;
    const preGraspPose = {
      position: [objPos[0], objPos[1], objPos[2] + PRE_GRASP_OFFSET_Z],
      yaw: objYaw,
    };
    const graspPose = {
      position: [objPos[0], objPos[1], objPos[2]],
      yaw: objYaw,
    };

    const movePre = executePlannedMove(tools, preGraspPose, {
      speedScale: TRANSIT_SPEED,
      safetyMargin: 0.002,
      seed: seed + attempt,
    });
    if (!movePre.ok) {
      lastError = movePre;
      continue;
    }

    const descend = safeLinearMove(tools, graspPose, {
      speedScale: APPROACH_SPEED,
      seed: seed + attempt,
    });
    if (!descend.ok) {
      lastError = descend;
      continue;
    }

    const closeRes = tools.closeGripper();
    const gripAfterClose = tools.inspectGripper().data;

    if (!closeRes.ok || gripAfterClose.holdingObjectId !== targetId) {
      lastError = closeRes.ok
        ? { ok: false, code: 'GRASP_VERIFY_FAILED', message: 'Gripper closed without holding target.' }
        : closeRes;
      // On GRIPPER_SLIP_FAULT when already positioned over target, open jaws and retry in-place
      // if no position re-approach is required; otherwise retract and retry cleanly.
      tools.openGripper();
      if (closeRes.code !== 'GRIPPER_SLIP_FAULT') {
        safeLinearMove(tools, preGraspPose, { speedScale: APPROACH_SPEED, seed: seed + attempt });
      }
      continue;
    }

    const liftRes = safeLinearMove(tools, preGraspPose, {
      speedScale: APPROACH_SPEED,
      seed: seed + attempt,
    });
    const gripAfterLift = tools.inspectGripper().data;

    if (!liftRes.ok || gripAfterLift.holdingObjectId !== targetId) {
      lastError = !liftRes.ok
        ? liftRes
        : { ok: false, code: 'POST_LIFT_DROP', message: 'Object dropped during post-grasp lift.' };
      tools.openGripper();
      safeLinearMove(tools, preGraspPose, { speedScale: APPROACH_SPEED, seed: seed + attempt });
      continue;
    }

    return {
      ok: true,
      code: 'OK',
      attempts: attempt,
      objectPose: poseRes.data,
    };
  }

  return {
    ok: false,
    code: lastError?.code || 'PICK_FAILED',
    message: lastError?.message || `Failed to pick "${targetId}" after ${MAX_PICK_ATTEMPTS} attempts.`,
  };
}

/**
 * Execute the optimized autonomous pick-and-place mission for ATLAS-6R.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const seed = context.seed ?? env.seed ?? 42;
  const targetId = env.destination?.targetObjectId || env.objects?.[0]?.id || 'EM-01';
  const targetObjInit = env.objects?.find((o) => o.id === targetId);

  let pickOutcome = null;
  let placeOutcome = null;

  for (let cycle = 1; cycle <= MAX_MISSION_CYCLES; cycle++) {
    // Phase 1: Pick with noise rejection & slip recovery
    pickOutcome = executePickWithRecovery(tools, targetId, seed + (cycle - 1) * 100);
    if (!pickOutcome.ok) {
      break;
    }

    const heldSize = tools.inspectGripper().data.holdingObjectSize || targetObjInit?.size || [0.07, 0.07, 0.08];
    const dest = env.destination;
    const placeZ = computeSafePlaceZ(env, heldSize);
    const placeYaw = dest.yawTolerance != null
      ? (dest.yaw ?? 0)
      : (typeof dest.yaw === 'number' ? dest.yaw : (pickOutcome.objectPose.yaw || 0));

    const prePlacePose = {
      position: [dest.position[0], dest.position[1], placeZ + PRE_PLACE_OFFSET_Z],
      yaw: placeYaw,
    };
    const placePose = {
      position: [dest.position[0], dest.position[1], placeZ],
      yaw: placeYaw,
    };

    // Phase 2: Collision-free 3D transit to pre-place above destination
    const transitRes = executePlannedMove(tools, prePlacePose, {
      speedScale: TRANSIT_SPEED,
      safetyMargin: 0.002,
      seed: seed + cycle * 17,
    });
    if (!transitRes.ok) {
      placeOutcome = transitRes;
      break;
    }

    // Re-verify grasp before descending; if dropped during transit, re-pick
    if (tools.inspectGripper().data.holdingObjectId !== targetId) {
      ensureGripperOpen(tools);
      continue;
    }

    // Phase 3: Verified descent & clean release (no redundant post-release retract)
    const descendPlace = safeLinearMove(tools, placePose, {
      speedScale: APPROACH_SPEED,
      seed: seed + cycle * 23,
    });
    if (!descendPlace.ok) {
      placeOutcome = descendPlace;
      break;
    }

    const releaseRes = tools.openGripper();
    if (!releaseRes.ok) {
      placeOutcome = releaseRes;
      break;
    }

    placeOutcome = {
      ok: true,
      transitMethod: transitRes.data?.method,
      release: releaseRes.data,
    };
    break;
  }

  const missionStatus = tools.getMissionStatus().data;

  return {
    controller: 'atlas-l2-optimized',
    scenarioId: env.scenarioId,
    seed,
    pickOutcome,
    placeOutcome,
    missionStatus,
  };
}

export default runMission;
