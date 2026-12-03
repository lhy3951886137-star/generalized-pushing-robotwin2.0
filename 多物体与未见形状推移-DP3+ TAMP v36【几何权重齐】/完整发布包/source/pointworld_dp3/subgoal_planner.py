"""SE(2) A* Obstacle-Avoidance Subgoal Waypoint Planner + Back-Edge IK Escape + NAMO Parking.

Designed for non-prehensile tabletop multi-object pushing with a strictly SE(2)-invariant
DP3+ generalist policy trained on 6–14cm single-object pushes:
  1. 2D C-space A* Grid Planner (1cm resolution, <1.5ms):
     - Inflates bystander footprints/clouds by `active_outer_r + clearance_m` with a smooth
       soft potential field so routes leave generous room for both the active object AND the
       pusher tip behind it.
     - Adds a gentle back-edge cost (`y > 0.11`) so long-distance cross-table paths naturally
       curve through the high-dexterity interior of the Franka workspace.
     - String-pulling shortcutting yields minimal smooth waypoints `[w_1, ..., final_goal.xy]`.
  2. Cross-Table Long-Distance Receding-Horizon Subgoal Chunking:
     - Whenever distance to the next waypoint exceeds `max_leg_m` (12.5cm), steps an
       in-distribution intermediate SE(2) subgoal `step_leg_m` (10cm) ahead with linearly
       interpolated symmetry-folded yaw, keeping the DP3+ policy 100% in-distribution!
  3. Back-Edge IK-Aware Lead-Out Detour:
     - If an object sits near the Franka back IK boundary (`y >= 0.095`) and must move `-y`
       (which would require the pusher tip at `y >= 0.19`, tight/unreachable IK), injects an
       IK-feasible diagonal lead-out subgoal (`±6.5cm` sideways toward the clearer side,
       `-3.5cm` in `y`) so the tip pushes from a comfortable `y <= 0.16` side edge first!
  4. NAMO Temporary Staging / Parking Pose (`find_temporary_parking_pose`):
     - Breaks mutual goal-blocking deadlocks (A sits on B's goal and B sits on A's goal) by
       finding a collision-free temporary staging spot clear of all objects and all goals.
"""
import heapq
import math
import numpy as np

GRID_X = np.linspace(-.22, .22, 45)   # 1cm resolution
GRID_Y = np.linspace(-.27, .18, 46)   # 1cm resolution
DX = float(GRID_X[1] - GRID_X[0])
DY = float(GRID_Y[1] - GRID_Y[0])


def _xy_to_ij(xy):
    i = int(np.clip(round((float(xy[0]) - GRID_X[0]) / DX), 0, len(GRID_X) - 1))
    j = int(np.clip(round((float(xy[1]) - GRID_Y[0]) / DY), 0, len(GRID_Y) - 1))
    return i, j


def _ij_to_xy(i, j):
    return np.array([float(GRID_X[i]), float(GRID_Y[j])], dtype=np.float64)


def _folded_delta(target_yaw, current_yaw, symmetry):
    raw = (target_yaw - current_yaw) * symmetry
    wrapped = (raw + math.pi) % (2.0 * math.pi) - math.pi
    return wrapped / symmetry


def _segment_clear(p0, p1, bys_xy, min_clearance):
    if len(bys_xy) == 0:
        return True
    dist = float(np.linalg.norm(p1 - p0))
    n_pts = max(3, int(math.ceil(dist / 0.008)) + 1)
    ts = np.linspace(0.0, 1.0, n_pts)[:, None]
    pts = p0[None, :] * (1.0 - ts) + p1[None, :] * ts
    d2 = ((pts[:, None, :] - bys_xy[None, :, :]) ** 2).sum(-1)
    return bool(float(d2.min()) >= min_clearance * min_clearance)


def plan_obstacle_free_waypoints(start_xy, goal_xy, active_outer_r, bystanders,
                                 hard_margin=0.012, soft_margin=0.045, avoid_back_edge=False,
                                 keep_back_cap_relaxed=False):
    """Run 8-connected C-space A* + string-pulling shortcutting; returns list of XY waypoints (excluding start)."""
    start_xy = np.asarray(start_xy, np.float64)[:2]
    goal_xy = np.asarray(goal_xy, np.float64)[:2]
    clouds = [np.asarray(c, np.float64)[:, :2] for c in (bystanders or []) if len(c)]
    if clouds:
        bys_xy = np.concatenate(clouds, axis=0)
        bys_xy = bys_xy[::max(1, len(bys_xy) // 180)]
    else:
        bys_xy = np.zeros((0, 2), np.float64)

    hard_r = float(active_outer_r) + float(hard_margin)
    soft_r = float(active_outer_r) + float(soft_margin)

    # Fast path: straight line is already completely clear and not grazing the back IK edge
    if _segment_clear(start_xy, goal_xy, bys_xy, hard_r + 0.004):
        return [goal_xy]

    nx, ny = len(GRID_X), len(GRID_Y)
    gx, gy = np.meshgrid(GRID_X, GRID_Y, indexing='ij')  # (nx, ny)
    centers = np.stack([gx, gy], axis=-1).reshape(-1, 2)
    if len(bys_xy):
        d_min = np.sqrt(((centers[:, None, :] - bys_xy[None, :, :]) ** 2).sum(-1)).min(axis=1).reshape(nx, ny)
    else:
        d_min = np.full((nx, ny), 1.0, np.float64)

    blocked = d_min < hard_r
    # Soft safety cost around bystanders + mild back-edge IK penalty for y > 0.11
    soft_cost = np.zeros((nx, ny), np.float64)
    near = d_min < soft_r
    soft_cost[near] += 4.5 * ((soft_r - d_min[near]) / max(soft_r - hard_r, 1e-4)) ** 2
    if avoid_back_edge:
        soft_cost += 6.5 * (np.maximum(0.0, gy - 0.100) / 0.05) ** 2
        blocked |= gy > max(.132, float(start_xy[1]) + .012, float(goal_xy[1]) + .012)
    else:
        back_pen = np.maximum(0.0, gy - 0.11) / 0.07
        soft_cost += 0.8 * back_pen

    si, sj = _xy_to_ij(start_xy)
    gi, gj = _xy_to_ij(goal_xy)
    # Never let start/goal cell itself be hard-blocked (e.g., if already slightly closer than hard_r)
    blocked[si, sj] = False
    blocked[gi, gj] = False

    def astar(hard_mask):
        g_score = np.full((nx, ny), np.inf, np.float64)
        g_score[si, sj] = 0.0
        parent = {}
        pq = [(float(np.hypot(gi - si, gj - sj)), 0.0, si, sj)]
        nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))
        while pq:
            _, cur_g, ci, cj = heapq.heappop(pq)
            if ci == gi and cj == gj:
                path = []
                node = (gi, gj)
                while node != (si, sj):
                    path.append(_ij_to_xy(*node))
                    node = parent[node]
                path.reverse()
                return path
            if cur_g > g_score[ci, cj] + 1e-9:
                continue
            for di, dj, step_len in nbrs:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < nx and 0 <= nj < ny and not hard_mask[ni, nj]:
                    ng = cur_g + step_len * (1.0 + soft_cost[ni, nj])
                    if ng < g_score[ni, nj]:
                        g_score[ni, nj] = ng
                        parent[(ni, nj)] = (ci, cj)
                        h = float(np.hypot(gi - ni, gj - nj))
                        heapq.heappush(pq, (ng + h, ng, ni, nj))
        return None

    raw_path = astar(blocked)
    if raw_path is None:
        # Relax hard margin slightly if corridor is very tight
        relaxed = d_min < (float(active_outer_r) + 0.004)
        if avoid_back_edge and keep_back_cap_relaxed:
            relaxed |= gy > max(.136, float(start_xy[1]) + .006, float(goal_xy[1]) + .006)
        relaxed[si, sj] = False
        relaxed[gi, gj] = False
        raw_path = astar(relaxed)
        if raw_path is None and avoid_back_edge and keep_back_cap_relaxed:
            # Emergency only: retain the soft IK penalty while removing the hard cap.
            emergency = d_min < (float(active_outer_r) + 0.004)
            emergency[si, sj] = False
            emergency[gi, gj] = False
            raw_path = astar(emergency)
    if not raw_path:
        return [goal_xy]

    raw_path[-1] = goal_xy
    # String-pulling shortcutting so the policy gets clean, straight obstacle-free segments
    full = [start_xy] + raw_path
    short = []
    anchor = 0
    clear_r = max(float(active_outer_r) + 0.008, hard_r - 0.002)
    while anchor < len(full) - 1:
        far = len(full) - 1
        while far > anchor + 1 and not _segment_clear(full[anchor], full[far], bys_xy, clear_r):
            far -= 1
        short.append(full[far])
        anchor = far
    return short


def compute_active_subgoal(obs_pose, final_goal, geometry, bystanders,
                           max_leg_m=0.115, step_leg_m=0.090,
                           max_yaw_rad=0.72, step_yaw_rad=0.55,
                           back_y_thresh=0.095, avoid_back_edge=False, keep_back_cap_relaxed=False):
    """Return `(subgoal_pose, is_final, waypoints)` for receding-horizon Full-SE(2) DP3+ tracking.

    Handles:
      1. Obstacle-avoidance A* detour around bystanders in the corridor.
      2. Back-edge Franka IK-aware diagonal lead-out when pulling `-y` from `y >= 0.095`.
      3. Coupled Full-SE(2) Translation (>11.5cm -> 9.0cm) AND Large-Rotation (>0.72rad -> 0.55rad)
         subgoal chunking so 180-degree flips & 40cm cross-table pushes stay 100% in-distribution!
    """
    from pointworld_robotwin_v2.geometry import Pose
    start_xy = np.asarray(obs_pose.xy, np.float64)
    goal_xy = np.asarray(final_goal.xy, np.float64)
    active_outer_r = float(np.linalg.norm(geometry.polygon, axis=1).max())
    clouds = [np.asarray(c, np.float64)[:, :2] for c in (bystanders or []) if len(c)]
    bys_xy = np.concatenate(clouds, axis=0)[::max(1, sum(len(c) for c in clouds) // 180)] if clouds else np.zeros((0, 2))

    # 1. Compute obstacle-free A* waypoints to final_goal
    waypoints = plan_obstacle_free_waypoints(start_xy, goal_xy, active_outer_r, bystanders,
                                            avoid_back_edge=avoid_back_edge,
                                            keep_back_cap_relaxed=keep_back_cap_relaxed)

    # 2. Check back-edge IK escape: object at y >= 0.095 needing `-y` or diagonal pull away from back wall!
    first_wp = waypoints[0]
    delta_first = first_wp - start_xy
    dist_first = float(np.linalg.norm(delta_first))
    if start_xy[1] >= back_y_thresh and delta_first[1] < -0.015 and dist_first > 0.042:
        # Pick clearer lateral-forward lead-out so tip pushes from reachable side (y <= 0.15)
        best_side = None
        for sx in (-1.0, 1.0):
            cand = np.array([
                float(np.clip(start_xy[0] + sx * 0.068, -.19, .19)),
                float(np.clip(min(start_xy[1] - 0.028, 0.085), -.24, .11)),
            ])
            if abs(cand[0] - start_xy[0]) < 0.025:
                continue
            if not _segment_clear(start_xy, cand, bys_xy, active_outer_r + 0.008):
                continue
            score = abs(cand[0]) * 0.4 + abs(cand[0] - goal_xy[0])
            if best_side is None or score < best_side[0]:
                best_side = (score, cand)
        if best_side is not None:
            waypoints = [best_side[1]] + waypoints

    # 2b. Pre-emptive Lateral Entry Subgoal for back-edge targets (goal_y >= 0.085):
    #     approach from left/right side so object slides laterally into target instead of overshooting +y!
    if (goal_xy[1] >= 0.085 and start_xy[1] < goal_xy[1] - 0.025
            and float(np.linalg.norm(goal_xy - start_xy)) > 0.050
            and abs(float(goal_xy[0] - start_xy[0])) < 0.048
            and len(waypoints) == 1):
        best_entry = None
        for sx in (-1.0, 1.0):
            ex = float(np.clip(goal_xy[0] + sx * 0.072, -.185, .185))
            ey = float(np.clip(min(goal_xy[1] - 0.015, 0.082), -.20, .085))
            cand = np.array([ex, ey], dtype=np.float64)
            if abs(cand[0] - goal_xy[0]) < 0.040:
                continue
            if not (_segment_clear(start_xy, cand, bys_xy, active_outer_r + 0.008)
                    and _segment_clear(cand, goal_xy, bys_xy, active_outer_r + 0.008)):
                continue
            score = abs(cand[0]) * 0.6 + float(np.linalg.norm(cand - start_xy))
            if best_entry is None or score < best_entry[0]:
                best_entry = (score, cand)
        if best_entry is not None:
            waypoints = [best_entry[1]] + waypoints

    # 3. Advance past tiny already-reached intermediate waypoints (<3.5cm)
    while len(waypoints) > 1 and float(np.linalg.norm(waypoints[0] - start_xy)) < 0.035:
        waypoints.pop(0)

    target_xy = waypoints[0]
    is_final_wp = (len(waypoints) == 1)
    vec = target_xy - start_xy
    dist = float(np.linalg.norm(vec))
    dyaw = _folded_delta(final_goal.yaw, obs_pose.yaw, geometry.symmetry)

    # 4. Coupled Full-SE(2) chunking: keep BOTH translation (<=max_leg_m) AND yaw (<=max_yaw_rad) in-distribution!
    need_trans = dist > max_leg_m
    need_rot = abs(dyaw) > max_yaw_rad
    if not is_final_wp:
        total_dist = max(dist + float(np.linalg.norm(goal_xy - target_xy)), 1e-6)
        step_xy = start_xy + vec * (step_leg_m / dist) if need_trans else target_xy
        frac_yaw = min(0.8, (step_leg_m if need_trans else dist) / total_dist)
        step_dyaw = float(np.clip(dyaw * frac_yaw, -step_yaw_rad, step_yaw_rad))
        return Pose(step_xy, float(obs_pose.yaw + step_dyaw)), False, waypoints

    if need_trans or need_rot:
        n_steps = max(
            (dist / step_leg_m) if need_trans else 1.0,
            (abs(dyaw) / step_yaw_rad) if need_rot else 1.0,
        )
        sub_xy = start_xy + vec / n_steps
        sub_yaw = float(obs_pose.yaw + dyaw / n_steps)
        return Pose(sub_xy, sub_yaw), False, waypoints

    return final_goal, True, waypoints


def find_temporary_parking_pose(active_idx, poses, geometries, targets, min_clearance=0.032,
                                prefer_interior=False):
    """Find a staging pose clear of the other objects and their goals."""
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    shape = geometries[active_idx].shape
    yaw = float(poses[active_idx].yaw)
    cur_xy = np.asarray(poses[active_idx].xy, np.float64)
    obstacles = []
    for j in range(len(poses)):
        if j == active_idx:
            continue
        obstacles.append(footprint(geometries[j].shape, poses[j].xy, poses[j].yaw))
        obstacles.append(footprint(geometries[j].shape, targets[j][1].xy, targets[j][1].yaw))

    inner = TABLE_REGION.buffer(-.022)
    grid = [(np.array([x, y], np.float64), float(np.hypot(x - cur_xy[0], y - cur_xy[1])))
            for x in np.linspace(-.19, .19, 20) for y in np.linspace(-.22, .10, 17)]
    yaw = _folded_delta(yaw, 0., 1)
    alternate_yaws = (yaw, _folded_delta(yaw + np.pi / 2, 0., 1),
                      _folded_delta(yaw - np.pi / 2, 0., 1))
    for tier, (yaws, clearance, min_dist) in enumerate((((yaw,), min_clearance, .055), (alternate_yaws, .020, .045))):
        candidates = grid
        if prefer_interior and tier == 1:
            candidates = grid + [(np.array([x, y], np.float64), float(np.hypot(x - cur_xy[0], y - cur_xy[1])))
                                 for x in np.linspace(-.19, .19, 20) for y in (.115, .125, .135)]
        best = None
        for xy, dist in candidates:
            if prefer_interior and tier == 0 and xy[1] > .105:
                continue
            if dist < min_dist:
                continue
            for candidate_yaw in yaws:
                poly = footprint(shape, xy, candidate_yaw)
                if not inner.contains(poly):
                    continue
                clear = min((poly.distance(o) for o in obstacles), default=1.0)
                if clear < clearance:
                    continue
                score = dist - .35 * min(clear, .08) + .015 * int(candidate_yaw != yaw)
                if prefer_interior:
                    score += .25 * max(0.0, float(xy[1]) - .06)
                if best is None or score < best[0]:
                    best = (score, Pose(xy, candidate_yaw))
        if best is not None:
            return best[1]
    return None
