/**
 * PROJECT ATLAS — Deterministic Collision-Free 3D Motion Planner
 *
 * Pure browser-safe ES module (no Node-only imports).
 * Runs identically in the headless CLI, the :5173 Three.js dashboard,
 * and the official evaluation environment.
 */

const DEFAULT_JOINT_SPECS = [
  { min: -2.9671, max: 2.9671, maxVelocity: 2.2, maxAcceleration: 5.5 },
  { min: -1.7453, max: 2.0944, maxVelocity: 2.0, maxAcceleration: 5.0 },
  { min: -2.2689, max: 2.0944, maxVelocity: 2.4, maxAcceleration: 6.0 },
  { min: -3.1416, max: 3.1416, maxVelocity: 3.2, maxAcceleration: 8.0 },
  { min: -2.0944, max: 2.0944, maxVelocity: 3.2, maxAcceleration: 8.0 },
  { min: -3.1416, max: 3.1416, maxVelocity: 4.0, maxAcceleration: 10.0 },
];

const JOINT_WEIGHTS = [1.4, 1.2, 1.0, 0.7, 0.7, 0.5];
const MOVE_OVERHEAD_SEC = 0.15;

/**
 * Deterministic Mulberry32 PRNG.
 * @param {number} seed
 */
export function createSeededRng(seed = 42) {
  let state = (seed >>> 0) || 1;
  return function next() {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Weighted Euclidean distance in 6-DOF joint space.
 */
export function jointDistance(qA, qB, weights = JOINT_WEIGHTS) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    sum += weights[i] * d * d;
  }
  return Math.sqrt(sum);
}

function getJointSpecs(tools) {
  const spec = typeof tools.getRobotSpec === 'function' ? tools.getRobotSpec() : null;
  if (spec && Array.isArray(spec.joints) && spec.joints.length === 6) {
    return spec.joints;
  }
  return DEFAULT_JOINT_SPECS;
}

/**
 * Estimate exact simulated duration (including 0.15s command overhead)
 * for a sequence of joint-space waypoints at `speedScale`.
 */
function estimatePathDuration(tools, waypoints, speedScale = 1.0) {
  const specs = getJointSpecs(tools);
  let totalTime = 0;
  for (let k = 1; k < waypoints.length; k++) {
    const qA = waypoints[k - 1];
    const qB = waypoints[k];
    let segTime = 0;
    for (let i = 0; i < 6; i++) {
      const dq = Math.abs(qB[i] - qA[i]);
      if (dq < 1e-9) continue;
      const vMax = specs[i].maxVelocity * speedScale;
      const aMax = specs[i].maxAcceleration * speedScale;
      const dAccel = (vMax * vMax) / aMax;
      const t = dq <= dAccel ? 2 * Math.sqrt(dq / aMax) : dq / vMax + vMax / aMax;
      if (t > segTime) segTime = t;
    }
    totalTime += segTime + MOVE_OVERHEAD_SEC;
  }
  return totalTime;
}

function pathJointLength(waypoints) {
  let total = 0;
  for (let i = 1; i < waypoints.length; i++) {
    for (let j = 0; j < 6; j++) {
      total += Math.abs(waypoints[i][j] - waypoints[i - 1][j]);
    }
  }
  return total;
}

function pathScore(tools, waypoints, speedScale = 1.0) {
  return estimatePathDuration(tools, waypoints, speedScale) + 0.03 * pathJointLength(waypoints);
}

function clampToWorkspace(pos, workspace, margin = 0.05) {
  if (!workspace) return [...pos];
  return [
    Math.max(workspace.xMin + margin, Math.min(workspace.xMax - margin, pos[0])),
    Math.max(workspace.yMin + margin, Math.min(workspace.yMax - margin, pos[1])),
    Math.max((workspace.zMin ?? 0) + 0.06, Math.min(workspace.zMax - margin, pos[2])),
  ];
}

/**
 * Evaluate all analytical IK branches for `targetPose` and return the closest
 * collision-free joint configuration relative to `seedJoints`.
 *
 * @param {object} tools
 * @param {{ position: number[], yaw?: number, orientation?: object }} targetPose
 * @param {number[]} [seedJoints]
 * @param {number} [safetyMargin=0]
 */
export function solveFreeIK(tools, targetPose, seedJoints, safetyMargin = 0) {
  const seed = Array.isArray(seedJoints) && seedJoints.length === 6
    ? seedJoints
    : tools.getJointPositions().data;

  const ik = tools.solveIK(targetPose, { seedJoints: seed });
  if (!ik.ok) {
    return {
      ok: false,
      code: ik.code,
      message: ik.message,
      details: ik.details || null,
    };
  }

  const solutions = Array.isArray(ik.data.allSolutions) && ik.data.allSolutions.length > 0
    ? ik.data.allSolutions
    : [{ joints: ik.data.joints, branch: ik.data.branch, distanceFromSeed: ik.data.distanceFromSeed }];

  const freeSolutions = [];
  for (const sol of solutions) {
    const col = tools.checkCollision(sol.joints, { safetyMargin });
    if (col.ok && !col.data.colliding) {
      freeSolutions.push({
        joints: [...sol.joints],
        branch: sol.branch,
        distanceFromSeed: sol.distanceFromSeed ?? jointDistance(sol.joints, seed),
        minClearance: col.data.minClearance,
      });
    }
  }

  if (freeSolutions.length === 0) {
    return {
      ok: false,
      code: 'COLLISION_DETECTED',
      message: 'All valid IK branches collide at target pose.',
      details: { totalBranches: solutions.length },
    };
  }

  freeSolutions.sort((a, b) => a.distanceFromSeed - b.distanceFromSeed);
  const best = freeSolutions[0];
  return {
    ok: true,
    code: 'OK',
    joints: best.joints,
    branch: best.branch,
    distanceFromSeed: best.distanceFromSeed,
    minClearance: best.minClearance,
    allFreeSolutions: freeSolutions,
  };
}

function isSegmentFree(tools, fromJoints, toJoints, safetyMargin = 0) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  return res.ok && !res.data.colliding ? res.data : null;
}

/**
 * Dynamically generate candidate 3D via-points relative to startPos, endPos,
 * workspace bounds, and scanned obstacle bounding volumes (including corridor gaps).
 */
function generateViaPointCandidates(startPos, endPos, env) {
  const ws = env?.workspace || null;
  const obstacles = Array.isArray(env?.obstacles) ? env.obstacles : [];

  const midX = 0.5 * (startPos[0] + endPos[0]);
  const midY = 0.5 * (startPos[1] + endPos[1]);
  const baseZ = Math.max(startPos[2], endPos[2]);

  const rawPoints = [];
  const pushPt = (p) => {
    rawPoints.push(clampToWorkspace(p, ws, 0.05));
  };

  // 1. Over-barrier & mid-corridor (+Z) detours above midpoint
  for (const dz of [0.14, 0.22, 0.30, 0.40, 0.52, 0.64]) {
    pushPt([midX, midY, baseZ + dz]);
  }

  // 2. Inner/outer radial (±X) and combined (+Z) detours
  for (const dx of [-0.26, -0.18, -0.10, 0.12, 0.20, 0.28]) {
    for (const dz of [0.06, 0.18, 0.32]) {
      pushPt([midX + dx, midY, baseZ + dz]);
    }
  }

  // 3. Lateral (±Y) and combined (±X, ±Y, +Z) detours
  for (const dy of [-0.28, -0.16, 0.16, 0.28]) {
    for (const dz of [0.06, 0.22]) {
      pushPt([midX, midY + dy, baseZ + dz]);
    }
    for (const dx of [-0.16, 0.16]) {
      pushPt([midX + dx, midY + dy, baseZ + 0.14]);
    }
  }

  // 4. Obstacle-aware detours & vertical corridor gap midpoints from env.obstacles
  const zBounds = [];
  for (const obs of obstacles) {
    const [ox, oy, oz] = obs.position || [0, 0, 0];
    let hx, hy, hz;
    if (obs.type === 'cylinder') {
      hx = obs.radius || 0.06;
      hy = obs.radius || 0.06;
      hz = (obs.height || 0.2) * 0.5;
    } else {
      const sz = obs.size || [0.1, 0.1, 0.1];
      hx = sz[0] * 0.5;
      hy = sz[1] * 0.5;
      hz = sz[2] * 0.5;
    }
    const zBot = oz - hz;
    const zTop = oz + hz;
    zBounds.push({ ox, oy, zBot, zTop });

    const clearPad = 0.12;
    pushPt([ox, oy, zTop + clearPad]);
    pushPt([midX, midY, zTop + clearPad + 0.04]);

    const passZ = Math.max(baseZ + 0.04, Math.min(oz + 0.06, 0.46));
    pushPt([ox - hx - clearPad, oy, passZ]);
    pushPt([ox + hx + clearPad, oy, passZ]);
    pushPt([ox, oy - hy - clearPad, passZ]);
    pushPt([ox, oy + hy + clearPad, passZ]);
  }

  // Corridor gaps between low obstacles and overhead obstacles
  for (let i = 0; i < zBounds.length; i++) {
    for (let j = i + 1; j < zBounds.length; j++) {
      const low = zBounds[i].zTop < zBounds[j].zBot ? zBounds[i] : zBounds[j];
      const high = zBounds[i].zTop < zBounds[j].zBot ? zBounds[j] : zBounds[i];
      if (high.zBot - low.zTop > 0.18) {
        const gapZ = 0.5 * (low.zTop + high.zBot);
        pushPt([midX, midY, gapZ]);
        pushPt([midX - 0.10, midY, gapZ]);
        pushPt([midX + 0.10, midY, gapZ]);
      }
    }
  }

  // Deduplicate points within 2 cm
  const unique = [];
  for (const pt of rawPoints) {
    const dup = unique.some(
      (u) => Math.hypot(u[0] - pt[0], u[1] - pt[1], u[2] - pt[2]) < 0.02
    );
    if (!dup) unique.push(pt);
  }
  return unique;
}

/**
 * Deterministic seeded bidirectional RRT-Connect in 6-DOF joint space
 * with greedy + seeded path shortcutting.
 */
function planJointRRT(tools, startJoints, goalJoints, options = {}) {
  const safetyMargin = options.safetyMargin ?? 0;
  const maxIterations = options.maxIterations ?? 450;
  const stepSize = options.stepSize ?? 0.35;
  const rng = createSeededRng(options.seed ?? 42);
  const limits = getJointSpecs(tools).map((j) => [j.min, j.max]);

  const treeA = [{ q: [...startJoints], parent: -1 }];
  const treeB = [{ q: [...goalJoints], parent: -1 }];

  const steer = (qFrom, qTo, maxStep) => {
    const d = jointDistance(qFrom, qTo);
    if (d <= maxStep) return { q: [...qTo], reached: true };
    const alpha = maxStep / d;
    const q = new Array(6);
    for (let i = 0; i < 6; i++) {
      q[i] = qFrom[i] + (qTo[i] - qFrom[i]) * alpha;
    }
    return { q, reached: false };
  };

  const nearestIdx = (tree, qTarget) => {
    let bestI = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDistance(tree[i].q, qTarget);
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    }
    return bestI;
  };

  const sampleConfig = (iter) => {
    if (iter % 4 === 0) {
      const q = new Array(6);
      for (let i = 0; i < 3; i++) {
        q[i] = limits[i][0] + rng() * (limits[i][1] - limits[i][0]);
      }
      q[3] = (rng() - 0.5) * 0.8;
      q[4] = Math.PI * 0.5 + (rng() - 0.5) * 0.6;
      q[5] = (rng() - 0.5) * 1.2;
      for (let i = 3; i < 6; i++) {
        q[i] = Math.max(limits[i][0], Math.min(limits[i][1], q[i]));
      }
      return q;
    }
    return limits.map(([lo, hi]) => lo + rng() * (hi - lo));
  };

  const extend = (tree, qTarget) => {
    const nIdx = nearestIdx(tree, qTarget);
    const qNear = tree[nIdx].q;
    const { q: qNew, reached } = steer(qNear, qTarget, stepSize);
    const col = tools.checkCollision(qNew, { safetyMargin });
    if (!col.ok || col.data.colliding) return { status: 'trapped', idx: nIdx };
    if (!isSegmentFree(tools, qNear, qNew, safetyMargin)) return { status: 'trapped', idx: nIdx };
    tree.push({ q: qNew, parent: nIdx });
    return { status: reached ? 'reached' : 'advanced', idx: tree.length - 1 };
  };

  const connect = (tree, qTarget) => {
    let res = extend(tree, qTarget);
    let steps = 0;
    while (res.status === 'advanced' && steps < 25) {
      res = extend(tree, qTarget);
      steps++;
    }
    return res;
  };

  const tracePath = (tree, idx) => {
    const out = [];
    let cur = idx;
    while (cur !== -1) {
      out.push(tree[cur].q);
      cur = tree[cur].parent;
    }
    out.reverse();
    return out;
  };

  let rawPath = null;
  let swapTrees = false;

  for (let iter = 0; iter < maxIterations; iter++) {
    const primary = swapTrees ? treeB : treeA;
    const secondary = swapTrees ? treeA : treeB;

    const qRand = iter % 6 === 0 ? secondary[secondary.length - 1].q : sampleConfig(iter);
    const ext = extend(primary, qRand);
    if (ext.status !== 'trapped') {
      const qNew = primary[ext.idx].q;
      const conn = connect(secondary, qNew);
      if (conn.status === 'reached') {
        const pathPrimary = tracePath(primary, ext.idx);
        const pathSecondary = tracePath(secondary, conn.idx);
        if (!swapTrees) {
          pathSecondary.reverse();
          rawPath = [...pathPrimary, ...pathSecondary.slice(1)];
        } else {
          pathPrimary.reverse();
          rawPath = [...pathSecondary, ...pathPrimary.slice(1)];
        }
        break;
      }
    }
    swapTrees = !swapTrees;
  }

  if (!rawPath) return null;

  let path = rawPath;
  let improved = true;
  while (improved && path.length > 2) {
    improved = false;
    for (let i = 0; i < path.length - 2; i++) {
      for (let j = path.length - 1; j > i + 1; j--) {
        if (isSegmentFree(tools, path[i], path[j], safetyMargin)) {
          path = [...path.slice(0, i + 1), ...path.slice(j)];
          improved = true;
          break;
        }
      }
      if (improved) break;
    }
  }

  for (let k = 0; k < 40 && path.length > 2; k++) {
    const a = Math.floor(rng() * (path.length - 2));
    const b = a + 2 + Math.floor(rng() * (path.length - a - 2));
    if (b < path.length && isSegmentFree(tools, path[a], path[b], safetyMargin)) {
      path = [...path.slice(0, a + 1), ...path.slice(b)];
    }
  }

  return path;
}

/**
 * Plan a time- and joint-travel-optimal collision-free trajectory from current
 * (or specified) joints to `targetPose`.
 *
 * Strategy:
 *   1. Check direct joint-space segment on closest IK branch (fast exit if clear).
 *   2. Evaluate alternate-branch direct paths AND dynamic 1-hop 3D via-points,
 *      selecting the path with lowest estimated simTime + joint travel (prevents
 *      costly 180-degree wrist-flip detours when a clean corridor via-point exists).
 *   3. Fall back to 2-hop elevated bridges and seeded RRT-Connect + shortcutting.
 *
 * @param {object} tools
 * @param {{ position: number[], yaw?: number, orientation?: object }} targetPose
 * @param {{ startJoints?: number[], safetyMargin?: number, speedScale?: number, seed?: number }} [options]
 */
export function planToPose(tools, targetPose, options = {}) {
  const startJoints = Array.isArray(options.startJoints) && options.startJoints.length === 6
    ? [...options.startJoints]
    : tools.getJointPositions().data;

  const safetyMargin = options.safetyMargin ?? 0.002;
  const speedScale = options.speedScale ?? 1.0;
  const seed = options.seed ?? 42;

  let goalIk = solveFreeIK(tools, targetPose, startJoints, safetyMargin);
  if (!goalIk.ok && safetyMargin > 0) {
    goalIk = solveFreeIK(tools, targetPose, startJoints, 0);
  }
  if (!goalIk.ok) {
    return goalIk;
  }

  if (jointDistance(startJoints, goalIk.joints) < 1e-4) {
    return {
      ok: true,
      code: 'OK',
      method: 'already-at-target',
      waypoints: [startJoints],
      minClearance: goalIk.minClearance,
    };
  }

  // Fast exit: closest IK branch has a collision-free direct segment
  const primaryDirect = isSegmentFree(tools, startJoints, goalIk.allFreeSolutions[0].joints, safetyMargin);
  if (primaryDirect) {
    return {
      ok: true,
      code: 'OK',
      method: 'direct',
      waypoints: [startJoints, goalIk.allFreeSolutions[0].joints],
      minClearance: primaryDirect.minClearance,
    };
  }

  // Otherwise compare alternate-branch direct segments against 1-hop 3D via-points
  let bestPlan = null;
  let bestScore = Infinity;

  for (const goalSol of goalIk.allFreeSolutions.slice(1)) {
    const direct = isSegmentFree(tools, startJoints, goalSol.joints, safetyMargin);
    if (direct) {
      const waypoints = [startJoints, goalSol.joints];
      const score = pathScore(tools, waypoints, speedScale);
      if (score < bestScore) {
        bestScore = score;
        bestPlan = {
          ok: true,
          code: 'OK',
          method: 'direct',
          waypoints,
          minClearance: direct.minClearance,
        };
      }
    }
  }

  const startPos = tools.computeFK(startJoints).data.tcp.position;
  const endPos = targetPose.position;
  const env = tools.scanEnvironment().data;
  const viaPoints = generateViaPointCandidates(startPos, endPos, env);

  const yawCandidates = [];
  if (typeof targetPose.yaw === 'number' && Number.isFinite(targetPose.yaw)) {
    yawCandidates.push(targetPose.yaw);
  }
  if (!yawCandidates.includes(0)) {
    yawCandidates.push(0);
  }

  const tryGoalFromVia = (viaJoints, margin) => {
    const goalFromVia = solveFreeIK(tools, targetPose, viaJoints, margin);
    if (!goalFromVia.ok) return null;
    for (const gSol of goalFromVia.allFreeSolutions) {
      const seg2 = isSegmentFree(tools, viaJoints, gSol.joints, margin);
      if (seg2) return { goalJoints: gSol.joints, seg2 };
    }
    return null;
  };

  for (const viaMargin of [safetyMargin, 0]) {
    for (const pt of viaPoints) {
      for (const yaw of yawCandidates) {
        const viaPose = { position: pt, yaw };
        const viaIk = solveFreeIK(tools, viaPose, startJoints, viaMargin);
        if (!viaIk.ok) continue;

        for (const vSol of viaIk.allFreeSolutions.slice(0, 2)) {
          const seg1 = isSegmentFree(tools, startJoints, vSol.joints, viaMargin);
          if (!seg1) continue;

          const conn = tryGoalFromVia(vSol.joints, viaMargin);
          if (!conn) continue;

          const waypoints = [startJoints, vSol.joints, conn.goalJoints];
          const score = pathScore(tools, waypoints, speedScale);
          if (score < bestScore) {
            bestScore = score;
            bestPlan = {
              ok: true,
              code: 'OK',
              method: 'via-1hop',
              viaPoint: pt,
              waypoints,
              minClearance: Math.min(seg1.minClearance, conn.seg2.minClearance),
            };
          }
        }
      }
    }
    if (bestPlan) return bestPlan;
    if (viaMargin === 0) break;
  }

  // 2b. Dynamic 2-hop elevated bridge
  const ws = env?.workspace || null;
  const zHighCandidates = [
    Math.max(startPos[2], endPos[2]) + 0.35,
    Math.max(startPos[2], endPos[2]) + 0.50,
  ];
  for (const obs of env?.obstacles || []) {
    const hz = obs.type === 'cylinder' ? (obs.height || 0.2) * 0.5 : ((obs.size?.[2] || 0.1) * 0.5);
    zHighCandidates.push((obs.position?.[2] || 0) + hz + 0.14);
  }
  for (const zHigh of zHighCandidates) {
    const p1 = clampToWorkspace([startPos[0], startPos[1], zHigh], ws, 0.05);
    const p2 = clampToWorkspace([endPos[0], endPos[1], zHigh], ws, 0.05);
    const yaw = yawCandidates[0];
    const ik1 = solveFreeIK(tools, { position: p1, yaw }, startJoints, 0);
    if (!ik1.ok) continue;
    const seg1 = isSegmentFree(tools, startJoints, ik1.joints, 0);
    if (!seg1) continue;

    const ik2 = solveFreeIK(tools, { position: p2, yaw }, ik1.joints, 0);
    if (!ik2.ok) continue;
    const seg2 = isSegmentFree(tools, ik1.joints, ik2.joints, 0);
    if (!seg2) continue;

    const conn = tryGoalFromVia(ik2.joints, 0);
    if (!conn) continue;

    const waypoints = [startJoints, ik1.joints, ik2.joints, conn.goalJoints];
    const score = pathScore(tools, waypoints, speedScale);
    if (score < bestScore) {
      bestScore = score;
      bestPlan = {
        ok: true,
        code: 'OK',
        method: 'via-2hop',
        waypoints,
        minClearance: Math.min(seg1.minClearance, seg2.minClearance, conn.seg2.minClearance),
      };
    }
  }
  if (bestPlan) return bestPlan;

  // 3. Deterministic seeded joint-space RRT-Connect fallback with shortcutting
  for (const goalSol of goalIk.allFreeSolutions.slice(0, 2)) {
    const rrtPath = planJointRRT(tools, startJoints, goalSol.joints, {
      safetyMargin: 0,
      seed,
      maxIterations: 500,
      stepSize: 0.35,
    });
    if (rrtPath && rrtPath.length >= 2) {
      return {
        ok: true,
        code: 'OK',
        method: 'rrt-connect',
        waypoints: rrtPath,
      };
    }
  }

  return {
    ok: false,
    code: 'NO_COLLISION_FREE_PATH',
    message: `Failed to find a collision-free path to [${endPos.map((v) => v.toFixed(3)).join(', ')}].`,
  };
}

function buildPreviewPath(tools, waypoints, samplesPerSeg = 6) {
  const pts = [];
  for (let i = 0; i < waypoints.length; i++) {
    if (i === 0) {
      pts.push(tools.computeFK(waypoints[0]).data.tcp.position);
      continue;
    }
    const qA = waypoints[i - 1];
    const qB = waypoints[i];
    for (let s = 1; s <= samplesPerSeg; s++) {
      const t = s / samplesPerSeg;
      const q = new Array(6);
      for (let j = 0; j < 6; j++) {
        q[j] = qA[j] + (qB[j] - qA[j]) * t;
      }
      pts.push(tools.computeFK(q).data.tcp.position);
    }
  }
  return pts;
}

/**
 * Plan a collision-free trajectory to `targetPose`, preview its FK path via
 * `setPlannedPath()`, and execute each joint segment via `moveJoints()`.
 *
 * @param {object} tools
 * @param {{ position: number[], yaw?: number, orientation?: object }} targetPose
 * @param {{ speedScale?: number, safetyMargin?: number, seed?: number }} [options]
 */
export function executePlannedMove(tools, targetPose, options = {}) {
  const speedScale = options.speedScale ?? 1.0;
  const plan = planToPose(tools, targetPose, { ...options, speedScale });
  if (!plan.ok) {
    return plan;
  }

  if (plan.waypoints.length <= 1) {
    return {
      ok: true,
      code: 'OK',
      data: {
        method: plan.method,
        waypoints: plan.waypoints,
        skipped: true,
      },
    };
  }

  const previewPts = buildPreviewPath(tools, plan.waypoints);
  tools.setPlannedPath(previewPts);

  let lastMove = null;
  for (let i = 1; i < plan.waypoints.length; i++) {
    const res = tools.moveJoints(plan.waypoints[i], { speedScale });
    if (!res.ok) {
      return {
        ok: false,
        code: res.code,
        message: res.message,
        details: res.details || null,
        method: plan.method,
        failedSegment: i,
      };
    }
    lastMove = res.data;
  }

  return {
    ok: true,
    code: 'OK',
    data: {
      method: plan.method,
      waypoints: plan.waypoints,
      segmentCount: plan.waypoints.length - 1,
      lastMove,
    },
  };
}

/**
 * Execute a short vertical approach or retract: prefers a verified collision-free
 * joint-space move (avoiding linear mode's 0.25s/speedScale ramp penalty), and
 * falls back to pre-verified linear Cartesian motion or full planned routing if needed.
 *
 * @param {object} tools
 * @param {{ position: number[], yaw?: number, orientation?: object }} targetPose
 * @param {{ speedScale?: number, seed?: number }} [options]
 */
export function safeLinearMove(tools, targetPose, options = {}) {
  const speedScale = options.speedScale ?? 1.0;
  const startJoints = tools.getJointPositions().data;
  const pStart = tools.computeFK(startJoints).data.tcp.position;
  const pEnd = targetPose.position;
  const dist = Math.hypot(pEnd[0] - pStart[0], pEnd[1] - pStart[1], pEnd[2] - pStart[2]);

  if (dist < 1e-4) {
    return { ok: true, code: 'OK', data: { skipped: true } };
  }

  // Fast collision-free joint-space vertical segment when straight joint path is clear
  const goalIk = solveFreeIK(tools, targetPose, startJoints, 0);
  if (goalIk.ok && isSegmentFree(tools, startJoints, goalIk.joints, 0)) {
    tools.setPlannedPath([pStart, pEnd]);
    return tools.moveJoints(goalIk.joints, { speedScale });
  }

  // Fallback: pre-verified Cartesian linear move
  const steps = Math.max(2, Math.ceil(dist / 0.015));
  let prevQ = startJoints;
  let linearClear = true;

  for (let k = 1; k <= steps; k++) {
    const u = k / steps;
    const pInterp = [
      pStart[0] + (pEnd[0] - pStart[0]) * u,
      pStart[1] + (pEnd[1] - pStart[1]) * u,
      pStart[2] + (pEnd[2] - pStart[2]) * u,
    ];
    const ik = tools.solveIK(
      { position: pInterp, yaw: targetPose.yaw, orientation: targetPose.orientation },
      { seedJoints: prevQ }
    );
    if (!ik.ok) {
      linearClear = false;
      break;
    }
    const swept = tools.checkCollision({ fromJoints: prevQ, toJoints: ik.data.joints });
    if (!swept.ok || swept.data.colliding) {
      linearClear = false;
      break;
    }
    prevQ = ik.data.joints;
  }

  if (linearClear) {
    tools.setPlannedPath([pStart, pEnd]);
    return tools.moveToPose(targetPose, { mode: 'linear', speedScale });
  }

  return executePlannedMove(tools, targetPose, {
    speedScale,
    safetyMargin: 0,
    seed: options.seed ?? 42,
  });
}
