"""Upgraded Multi-Object Sequential Pushing Controller (v3) with Differential 4A Safety Shield.

Key upgrades over v2 baseline (which achieved 4/12 on n2 and 0/12 on n3):
  1. Safe Transit + Verified Low Descent (`safe_transit_and_descend`):
     Searches candidate pre-push points around the next object's push-back side for one that is
     bystander-clear (>=28mm), object-clear (>=24mm), and IK-feasible at BOTH z=0.815m and z=0.755m,
     then cleanly descends to z=0.755m so every object starts in-distribution (eliminating OOD
     high-z retract loops!).
  2. Path-Clearing Topological Scheduler:
     Checks BOTH target-zone blocking AND straight-line corridor blocking (if object A's path to
     its goal crosses object B, schedules B first!), plus re-checks completed objects with extra
     recovery budget if nudged below 90%.
  3. Diverse Mode Search (K=48) + Swept-Object Collision Check + Differential 4A Shield:
     Checks all 48 policy samples against landing, tip-bystander, and swept-object-bystander
     collisions; passes top-6 distinct safe candidates to the hold-differential 4A Safety Shield.
  4. Anti-Stagnation & Bystander-Escape Recovery (Zero Infinite Retracts!):
     - When blocked by a bystander or IK: safely transits to an alternate bystander-free contact side.
     - When stagnated in the last 1cm (cov>=0.78, stagnant>=2): tries pure RGB-D observed geometric
       servo/contact micro-pushes (filtered through the same geometric + 4A shields, zero GT!).
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from pointworld_dp3.common import ORDER, PROFILE, TRAIN_SHAPES, atomic
from pointworld_dp3.contact_escaper import (
    execute_tilted_back_edge_pull,
    execute_top_down_pinch_pull,
    limit_surface_rollout,
    plan_clearance_escape,
    plan_contact_escape_queue,
    restore_pusher_wrist,
    viability_barrier_filter,
)
from pointworld_dp3.features import Memory, folded, make_sample, phase, rotation, wall_clearances
from pointworld_dp3.rollout import Student, closed_panda_footprint, pin_renderer, plan_deadlock_push_queue
from pointworld_dp3.safety_shield import (
    PointWorldSafetyShield,
    bystander_near_active,
    geometric_bystander_collision,
    swept_object_bystander_collision,
)
from pointworld_dp3.subgoal_planner import compute_active_subgoal, find_temporary_parking_pose
from pointworld_dp3.tamp_planner import plan_tamp_action

LIFT_Z = .815
PUSH_Z = .755


def execute_tamp_pick_candidates(env, pose, geometry, bystanders, action, *,
                                 tamp_high_carry=False, unified_v36=False):
    """Try bounded destinations; never reuse perception after any physical motion."""
    destination = action['staging_pose']
    if action['mode'] == 'cycle_break_pick':
        from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
        destinations = [destination.xy + offset for offset in
                        (np.zeros(2), [.03, 0.], [-.03, 0.], [0., .03], [0., -.03])]
        # Keep offset retries inside the same staging interior as the grid search.
        interior = TABLE_REGION.buffer(-.022)
        destinations = [xy for xy in destinations if -.18 <= xy[0] <= .18 and -.19 <= xy[1] <= .085
                        and interior.contains(footprint(geometry.shape, xy, destination.yaw))]
    else:
        destinations = build_lift_destinations(destination.xy, destination.xy, unified_v31=True)
    for xy in destinations:
        commands, ok = execute_top_down_pinch_pull(
            env, pose, xy, destination.yaw, geometry, bystanders=bystanders, tamp_pick_place=True,
            tamp_high_carry=tamp_high_carry or unified_v36)
        if ok or commands > 0:
            return commands, ok
    return 0, False


def approach_tamp_object(env, pose, goal, geometry, bystanders):
    """Resume DP3 from a fresh observed pose after a TAMP transfer or decline."""
    subgoal, _, _ = compute_active_subgoal(
        pose, goal, geometry, bystanders, avoid_back_edge=True, keep_back_cap_relaxed=True)
    approach = find_safe_approach_xy(env, pose, subgoal, geometry, bystanders)
    return safe_transit_and_descend(env, approach, descend=True)


def log_tamp_step(stream, row, step, idx, geometry, pose, goal, gt_cov, action, executed, ok, *,
                  observed_coverage, completion_threshold=.95, bystander_drift_mm=0.0):
    """Record early TAMP turns with the same step/command accounting as pushing."""
    row['total_replans'] = step
    row['total_commands'] += executed
    stream.write(json.dumps(dict(
        step=step, active_object=idx, shape=geometry.shape, executed=executed,
        coverage=round(float(gt_cov), 4), observed_coverage=round(float(observed_coverage), 4),
        coverage_source='ground_truth', completed=bool(observed_coverage >= completion_threshold),
        observed_xy=pose.xy.tolist(), observed_yaw=float(pose.yaw), goal_xy=goal.xy.tolist(),
        subgoal_xy=action['staging_pose'].xy.tolist(), recovery_mode=action['mode'],
        tamp_mode=action['mode'], tamp_reason=action['reason'],
        tamp_cycle_sig=action['cycle_sig'], pinch_ok=bool(ok),
        bystander_drift_mm=round(bystander_drift_mm, 2),
        repositioned=False, used_micro=True, is_subgoal=action['mode'] == 'cycle_break_pick',
        is_park=action['mode'] == 'cycle_break_pick',
    )) + '\n')
    stream.flush()


def select_active_student(student, triangle_student, edge_student, geometry, obs_pose, final_goal, full_random,
                          bystander_student=None, near_bystander=False, triangle_bystander_override=True,
                          unified_v28=False, sample=None, n_objects=2, swept_veto_streak=0):
    """Route using only the RGB-D fitted pose, known goal, and layout mode."""
    if unified_v28:
        min_bys = float(sample['state'][32:40].min())
        near_bystander = (min_bys < (.62 if full_random or n_objects >= 3 else .52)
                          or (swept_veto_streak >= 1 and min_bys < .82))
        triangle_bystander_override = (min_bys < .52 or (swept_veto_streak >= 1 and min_bys < .75))
    if (triangle_student is not None and geometry.shape == 'triangle'
            and not (bystander_student is not None and near_bystander and triangle_bystander_override)):
        return triangle_student
    if bystander_student is not None and near_bystander:
        return bystander_student
    if edge_student is not None and (full_random or min(wall_clearances(obs_pose)) < .72
                                     or min(wall_clearances(final_goal)) < .72):
        return edge_student
    return student


PINCHABLE_SHAPES = ('T', 'L', 'cross', 'asymmetric')


def build_lift_destinations(rescue_goal_xy, subgoal_xy, unified_v31=False):
    """Rank observed lift landings, preserving the legacy offsets and deduplication."""
    targets = (rescue_goal_xy, subgoal_xy) if unified_v31 else (subgoal_xy, rescue_goal_xy)
    low, high = ([-.190, -.215], [.190, .135]) if unified_v31 else ([-.17, -.19], [.17, .09])
    destinations = []
    for target_xy in targets:
        for offset in ((0., 0.), (-.05, 0.), (.05, 0.), (0., -.05), (0., .05)):
            candidate = np.clip(np.asarray(target_xy) + offset, low, high)
            if not any(np.linalg.norm(candidate - prev) < .001 for prev in destinations):
                destinations.append(candidate)
    return destinations


def build_rot_destinations(obs_xy, rescue_goal_xy, subgoal_xy, shape, unified_v33=False):
    """Try goal-directed concave rotation landings before legacy local fallbacks."""
    cx = float(np.clip(obs_xy[0], -.14, .14))
    cy = float(np.clip(obs_xy[1], -.15, .055))
    legacy = [np.array([cx, cy]), np.array([cx, max(-.16, cy - .04)])]
    if not unified_v33 or shape not in PINCHABLE_SHAPES:
        return legacy
    destinations = build_lift_destinations(rescue_goal_xy, subgoal_xy, unified_v31=True)
    for candidate in legacy:
        if not any(np.linalg.norm(candidate - prev) < .001 for prev in destinations):
            destinations.append(candidate)
    return destinations


def build_back_destinations(obs_xy, rescue_goal_xy, shape, *, unified_v34=False):
    """Rank back-wall landings from the fitted pose and the known rescue goal."""
    gy = float(rescue_goal_xy[1])
    x, y = map(float, obs_xy)
    base_x = float(np.clip(.5 * (x + rescue_goal_xy[0]), -.14, .14))
    target_y = min(gy - .025, y - .038) if gy >= .075 else min(y - .065, max(gy, .030))
    base_y = float(np.clip(target_y, -.06, .085))
    legacy = [np.array([base_x, base_y]), np.array([float(np.clip(x, -.14, .14)), base_y]),
              np.array([float(np.clip(x - .07, -.15, .15)), base_y]),
              np.array([float(np.clip(x + .07, -.15, .15)), base_y])]
    if not (unified_v34 and shape in PINCHABLE_SHAPES and gy < y - .015):
        return legacy
    destinations = [np.clip(np.asarray(rescue_goal_xy, np.float64), [-.190, -.215], [.190, .135])]
    for candidate in legacy:
        if not any(np.linalg.norm(candidate - prev) < .001 for prev in destinations):
            destinations.append(candidate)
    return destinations


def run_back_rescue_candidates(cand_dests, pinch_fn, tilted_fn, shape, *, unified_v34=False):
    """Stop on any live motion so callers must refresh perception before retrying."""
    if unified_v34 and shape in PINCHABLE_SHAPES:
        trials = ((fn, dest) for fn in (pinch_fn, tilted_fn) for dest in cand_dests)
    else:
        first, second = (pinch_fn, tilted_fn) if shape in PINCHABLE_SHAPES else (tilted_fn, pinch_fn)
        trials = ((fn, dest) for dest in cand_dests for fn in (first, second))
    for fn, dest in trials:
        commands, ok = fn(dest)
        if ok or commands > 0:
            return commands, ok
    return 0, False


def rank_override_blockers(active_idx, completed, attempts, budgets, observed_poses, geometries,
                           targets, moved_blockers, yielded_objects, *, severe_stall=False,
                           unified_v25=False, unified_v29=False, unified_v34=False):
    """Preserve legacy completed-blocker order, then rank mutual-deadlock blockers."""
    from shapely.geometry import LineString
    from pointworld_robotwin_train.shapes import footprint

    pose = observed_poses[active_idx]
    active_poly = footprint(geometries[active_idx].shape, pose.xy, pose.yaw)
    if unified_v25 or (unified_v34 and severe_stall):
        goal = targets[active_idx][1]
        goal_poly = footprint(geometries[active_idx].shape, goal.xy, goal.yaw)
        corridor = LineString([pose.xy, goal.xy]).buffer(.045)
    completed_blockers, unfinished = [], []
    for i, done in enumerate(completed):
        if (i == active_idx or i in moved_blockers
                or (done and not unified_v29 and attempts[i] >= budgets[i])
                or (not done and not (unified_v34 and severe_stall and (active_idx, i) in yielded_objects))):
            continue
        obstacle = footprint(geometries[i].shape, observed_poses[i].xy, observed_poses[i].yaw)
        distance = active_poly.distance(obstacle)
        blocks_v25 = ((distance < .045 or corridor.intersects(obstacle) or goal_poly.distance(obstacle) < .020)
                      if unified_v25 or (unified_v34 and severe_stall) else False)
        if done:
            if (unified_v29 or attempts[i] < budgets[i]) and (blocks_v25 if unified_v25 else distance < .035):
                completed_blockers.append(i)
        elif unified_v34 and severe_stall and (active_idx, i) in yielded_objects and blocks_v25:
            unfinished.append((distance, i))
    # Pass 2 is available only when no completed blocker qualified in pass 1.
    return completed_blockers or [i for _, i in sorted(unfinished)]


def select_override_blocker(active_idx, completed, attempts, budgets, observed_poses, geometries,
                            targets, moved_blockers, yielded_objects, *, severe_stall=False,
                            unified_v25=False, unified_v29=False, unified_v34=False):
    """Return the first candidate; parking callers iterate the full ranked list."""
    ranked = rank_override_blockers(active_idx, completed, attempts, budgets, observed_poses, geometries,
                                    targets, moved_blockers, yielded_objects, severe_stall=severe_stall,
                                    unified_v25=unified_v25, unified_v29=unified_v29, unified_v34=unified_v34)
    return next(iter(ranked), None)


def relaxed_swept_clearance(shield, reposition_streak, unified_v25=False, unified_v33=False):
    """Observed swept-collision margin, or None when relaxation is disabled."""
    if unified_v33:
        return .003 if shield is not None else .004
    if unified_v25 and (shield is not None or reposition_streak >= 1):
        return .003
    return None


def should_append_park_dest(park_xy, obs_xy, rescue_goal_xy, need_p_back, parking_target,
                            unified_v32=False):
    """Allow optional lift staging only when it advances the observed goal by 15 mm.

    Called only for lift-over-bystanders or back-edge recovery. Explicit parking
    and back-edge escape retain their independent destination choices.
    """
    return bool(not unified_v32 or need_p_back or parking_target is not None
                or float(np.linalg.norm(np.asarray(park_xy) - rescue_goal_xy))
                < float(np.linalg.norm(np.asarray(obs_xy) - rescue_goal_xy)) - .015)


def pinch_pocket_needed(shape, coverage, macro_stall, swept_veto_streak=0, reposition_streak=0,
                         is_final=True, no_se2_prog=0, parking_target=None, *,
                         unified_v26=False, unified_v27=False, unified_v28=False,
                         unified_v29=False, unified_v31=False, unified_v33=False, unified_v34=False):
    """Pocket recovery trigger using observed progress and veto history only."""
    if (unified_v33 or unified_v34) and shape not in PINCHABLE_SHAPES:
        return False
    if (unified_v31 or unified_v33 or unified_v34) and shape in PINCHABLE_SHAPES:
        if parking_target is not None:
            return macro_stall >= 5 or swept_veto_streak >= 2 or reposition_streak >= 2
        return coverage < .82 and ((unified_v33 and swept_veto_streak >= 2 and macro_stall >= 4)
                                   or macro_stall >= 7 or swept_veto_streak >= 3
                                   or reposition_streak >= 3 or (not is_final and no_se2_prog >= 7))
    if parking_target is not None and (unified_v28 or unified_v31):
        return False
    if unified_v29 or unified_v31:
        return ((macro_stall >= 9 and coverage < .80) if shape in PINCHABLE_SHAPES
                else (macro_stall >= 11 and coverage < .72))
    if unified_v27:
        return macro_stall >= 11 and coverage < .72
    return unified_v26 and macro_stall >= 9 and coverage < .82


def should_initial_namo_park(next_idx, g_poly, footprints, completed, namo_parked_objects,
                             unified_v30=False):
    """Decide automatic parking from observed footprints and completion state only."""
    if unified_v30 and next_idx in namo_parked_objects:
        return False
    return any(g_poly.distance(poly) < (.006 if unified_v30 and completed[j] else .014)
               for j, poly in enumerate(footprints) if j != next_idx)


def corner_reset_pull_allowed(shape, coverage, macro_stall, steps_since_cov_gain,
                              is_final, obs_xy, parking_target, pinch_cooldown, pinch_count, *,
                              unified_v33=False, unified_v34=False):
    """v30 wide-convex corner recovery, including stalled intermediate legs."""
    x, y = map(float, obs_xy)
    return (shape not in PINCHABLE_SHAPES and parking_target is None and pinch_cooldown == 0
            and coverage < .91 and (macro_stall >= (8 if (unified_v33 or unified_v34) and y >= .125 else 12)
                                    or (is_final and steps_since_cov_gain >= 14))
            and (y >= .095 or (abs(x) >= .145 and y >= .060)) and pinch_count < 3)


def execute_back_rescue_v30(env, obs_pose, destination_xy, goal_yaw, geometry, bystanders, *,
                           unified_v31=False, unified_v32=False, unified_v33=False, unified_v34=False,
                           unified_v35=False, unified_v36=False):
    """Use a vertical grasp first for concave shapes; never reuse a partially moved pose."""
    unified_v35 = unified_v35 or unified_v36
    unified_v34 = unified_v34 or unified_v35
    unified_v32 = unified_v32 or unified_v33 or unified_v34
    unified_v31 = unified_v31 or unified_v32
    def pinch():
        return execute_top_down_pinch_pull(env, obs_pose, destination_xy, goal_yaw, geometry,
                                           bystanders=bystanders, high_lift=True,
                                           exact_dest_clearance=unified_v31, enforce_joint_limits=unified_v32,
                                           prefer_rotation_headroom=unified_v33 or unified_v34, tamp_pick_place=unified_v35,
                                           tamp_high_carry=unified_v36)

    def tilted():
        return execute_tilted_back_edge_pull(env, obs_pose, destination_xy, geometry,
                                             bystanders=bystanders, wide_reach=True,
                                             corner_inward_offset=True, corner_angle_fallback=unified_v31,
                                             robust_ik_seed=unified_v33 or unified_v34)

    first, fallback = (pinch, tilted) if geometry.shape in PINCHABLE_SHAPES else (tilted, pinch)
    commands, ok = first()
    if not ok and commands == 0:
        commands, ok = fallback()
    return commands, ok


def clamp_back_wall_subgoal(subgoal, obs_pose, final_goal, parking_target=None):
    """v30 center-coordinate waypoint cap; deliberate blocker parking is independent."""
    cap = max(.132, float(obs_pose.xy[1]), float(final_goal.xy[1]))
    if parking_target is None and float(subgoal.xy[1]) > cap:
        return type(subgoal)(np.array([float(subgoal.xy[0]), cap]), subgoal.yaw)
    return subgoal


def back_wall_rear_limit(rear_limit, footprint_xy, goal_footprint, obs_y, goal_y,
                         parking_target=None):
    """v30 limit in footprint max_y coordinates, with 2 mm for an outside object's escape."""
    if parking_target is not None:
        return rear_limit
    cap = max(float(goal_footprint[:, 1].max()) + .018, .195)
    if goal_y < .130 and obs_y <= .155:
        rear_limit = min(rear_limit, cap)
    current_back = float(footprint_xy[:, 1].max())
    if current_back > rear_limit:
        rear_limit = max(rear_limit, current_back + .002)
    return rear_limit


def confirmation_threshold(shape, unified_v26=False, unified_v28=False, plenty_budget=True, unified_v29=False,
                           *, unified_v34=False, full_random=False, abundant_budget=False,
                           clear_of_bystanders=False, unified_v36=False):
    if ((unified_v36 or (unified_v34 and full_random))
            and abundant_budget and clear_of_bystanders):
        return .932 if shape in ('rectangle', 'cross') else .928
    if unified_v29:
        return .925 if shape in ('rectangle', 'cross') else .918
    if unified_v28:
        return ((.938 if shape in ('rectangle', 'cross') else .932) if plenty_budget
                else (.925 if shape in ('rectangle', 'cross') else .918))
    if unified_v26:
        return .925 if shape in ('rectangle', 'cross') else .918
    return .942 if shape in ('rectangle', 'cross') else .935


def short_rear_pull_allowed(obs_y, footprint_max_y, goal_y, coverage, macro_stall, anchor_stall):
    """v28 guard, using fitted geometry and observed progress only."""
    return (obs_y >= .082 and footprint_max_y >= .138 and obs_y - goal_y > .008
            and .65 <= coverage < .925 and (macro_stall >= 5 or anchor_stall >= 6))


def update_observed_progress(coverage, xy, anchor_cov, anchor_xy, steps_since_cov_gain, macro_stall):
    """Accumulate stalls against persistent anchors, ignoring RGB-D pose jitter."""
    if anchor_cov is None or coverage > anchor_cov + .015:
        anchor_cov, steps_since_cov_gain = coverage, 0
    else:
        steps_since_cov_gain += 1
        anchor_cov = max(anchor_cov, coverage)
    if anchor_xy is None or np.linalg.norm(xy - anchor_xy) >= .012:
        anchor_xy, macro_stall = np.asarray(xy).copy(), 0
    else:
        macro_stall += 1
    return anchor_cov, anchor_xy, steps_since_cov_gain, macro_stall


def generate_multi_object_layout(rng, shapes, n_objects):
    """Spawn `n_objects` distinct shapes and their non-overlapping designated target poses.

    Uses the EXACT same seed-deterministic layout generator as v2 so results on seeds
    86102000..11 and 86103000..11 are 100% apples-to-apples comparable!
    """
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    chosen = list(rng.choice(shapes, size=n_objects, replace=False))
    for _ in range(120):
        layout, targets, occupied_start, occupied_goal = [], [], [], []
        ok = True
        for shape in chosen:
            for _ in range(120):
                xy = rng.uniform([-.185, -.20], [.185, .14])
                yaw = float(rng.uniform(-np.pi, np.pi))
                poly = footprint(shape, xy, yaw)
                if (TABLE_REGION.buffer(-.015).contains(poly)
                        and all(poly.distance(p) > .032 for p in occupied_start)):
                    layout.append((shape, xy, yaw))
                    occupied_start.append(poly)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        for i, (shape, s_xy, s_yaw) in enumerate(layout):
            for _ in range(150):
                dist = rng.uniform(.065, .14)
                ang = rng.uniform(-np.pi, np.pi)
                g_xy = s_xy + np.array([np.cos(ang), np.sin(ang)]) * dist
                g_yaw = float(s_yaw + rng.uniform(-.9, .9))
                poly = footprint(shape, g_xy, g_yaw)
                if (TABLE_REGION.buffer(-.02).contains(poly)
                        and all(poly.distance(p) > .028 for p in occupied_goal)
                        and all(poly.distance(occupied_start[j]) > .018 for j in range(n_objects) if j != i)):
                    targets.append((shape, Pose(g_xy, g_yaw)))
                    occupied_goal.append(poly)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        first_poly = occupied_start[0]
        left, front, right, _ = first_poly.bounds
        tip_xy = np.array([.5 * (left + right), max(-.28, front - .045)])
        return layout, targets, tip_xy
    raise ValueError(f'Could not generate valid {n_objects}-object layout')


def choose_next_object(poses, geometries, targets, completed, unified_v24=False, unified_v28=False,
                       consider_goal_trapping=None, unified_v29=False, moved_blockers=()):
    """Path-clearing topological/clearance scheduler."""
    from shapely.geometry import LineString
    from pointworld_robotwin_train.shapes import footprint
    unified_v28 = unified_v28 or unified_v29
    if consider_goal_trapping is None:
        consider_goal_trapping = unified_v24
    candidates = [i for i in range(len(poses)) if not completed[i]]
    if not candidates:
        return None
    footprints = [footprint(geometries[i].shape, poses[i].xy, poses[i].yaw) for i in range(len(poses))]
    pending_corridors = {
        i: LineString([poses[i].xy, targets[i][1].xy]).buffer(.042 if unified_v28 else .040) for i in candidates
    } if consider_goal_trapping or unified_v28 else {}
    scored = []
    for i in candidates:
        goal_poly = footprint(geometries[i].shape, targets[i][1].xy, targets[i][1].yaw)
        others = [footprints[j] for j in range(len(poses)) if j != i]
        goal_blocked = any(goal_poly.distance(o) < .014 for o in others)
        # Check if straight-line push corridor from current pose to goal intersects another object
        corridor = LineString([tuple(poses[i].xy), tuple(targets[i][1].xy)]).buffer(.045)
        corridor_blocked = sum(corridor.intersects(o) for o in others)
        # Prefer moving an object that is currently blocking someone else's goal!
        blocks_other_goal = 0
        for j in candidates:
            if j != i:
                other_goal = footprint(geometries[j].shape, targets[j][1].xy, targets[j][1].yaw)
                if (footprints[i].distance(other_goal) < .020
                        or (unified_v28 and footprints[i].intersects(pending_corridors[j]))):
                    blocks_other_goal += 1
        min_clearance = min((footprints[i].distance(o) for o in others), default=.5)
        dist_to_goal = float(np.linalg.norm(poses[i].xy - targets[i][1].xy))
        priority = (int(goal_blocked), corridor_blocked, -blocks_other_goal)
        if consider_goal_trapping or unified_v28:
            goal_blocks_other_corridor = sum(
                goal_poly.intersects(corridor) for j, corridor in pending_corridors.items() if j != i
            )
            if unified_v29:
                priority = (int(i in moved_blockers), int(goal_blocked), corridor_blocked,
                            goal_blocks_other_corridor, -blocks_other_goal)
            elif unified_v28:
                # Penalize walling in pending routes before deterministic clearance/distance ties.
                priority = (int(goal_blocked) + goal_blocks_other_corridor, -blocks_other_goal, corridor_blocked)
            else:
                priority += (goal_blocks_other_corridor,)
        scored.append((*priority, -min_clearance, dist_to_goal, i))
    scored.sort()
    return scored[0][-1]


def choose_v36_normal_push(poses, geometries, targets, mask_done, moved_blockers=()):
    """Use the v32 push priority for non-cycle normal-mode TAMP tasks."""
    return choose_next_object(poses, geometries, targets, mask_done,
                              unified_v24=True, unified_v28=True, unified_v29=True,
                              moved_blockers=moved_blockers)


def find_safe_approach_xy(env, active_pose, goal, geometry, bystanders, avoid_xy=None):
    """Find a collision-free, IK-feasible pre-push XY around the active object."""
    d = goal.xy - active_pose.xy
    d_norm = float(np.linalg.norm(d))
    base_dir = -(d / d_norm) if d_norm > 1e-4 else np.array([0., -1.])
    clouds = [np.asarray(c, np.float64)[:, :2] for c in bystanders if len(c)]
    bys_xy = np.concatenate(clouds, axis=0) if clouds else np.zeros((0, 2))
    # Approximate object outer radius
    obj_r = float(np.linalg.norm(geometry.polygon, axis=1).max())
    best = None
    for deg in (0., 30., -30., 60., -60., 95., -95., 135., -135., 180.):
        direction = rotation(np.deg2rad(deg)) @ base_dir
        for extra in (.026, .038, .052):
            cand = active_pose.xy + direction * (obj_r + extra)
            if not (-.275 <= cand[0] <= .275 and -.31 <= cand[1] <= .215):
                continue
            if float(np.asarray(geometry.distance(active_pose.local(cand[None, :])), np.float64).min()) < .020:
                continue
            if len(bys_xy):
                min_bys = float(np.linalg.norm(bys_xy - cand[None, :], axis=1).min())
                if min_bys < .026:
                    continue
            else:
                min_bys = .5
            if avoid_xy is not None and float(np.linalg.norm(cand - avoid_xy[:2])) < .035:
                continue
            # Check IK feasibility for flying in at LIFT_Z AND descending to PUSH_Z at this XY
            test_path = np.array(
                [[[0.0, -0.05, LIFT_Z], [cand[0], cand[1], LIFT_Z], [cand[0], cand[1], PUSH_Z]]],
                dtype=np.float32,
            )
            if env.path_costs(test_path)[0] >= 500.:
                continue
            score = abs(deg) / 180. - .3 * min(min_bys, .10)
            if best is None or score < best[0]:
                best = (score, cand)
            break
    if best is not None:
        return best[1]
    # Fallback: clipped point behind object
    cand = active_pose.xy + base_dir * (obj_r + .035)
    return np.array([float(np.clip(cand[0], -.27, .27)), float(np.clip(cand[1], -.30, .21))])


def safe_transit_and_descend(env, target_xy, descend=True):
    """IK-safe lift, high-z transit, and descent — never freezes at back-edge IK corners!"""
    tip = env.tip_position().copy()
    tx = float(np.clip(target_xy[0], -.275, .275))
    ty = float(np.clip(target_xy[1], -.31, .215))

    def move_linear(end_pt, step_sz=.022):
        start = env.tip_position().copy()
        dist = float(np.linalg.norm(end_pt - start))
        if dist < 1e-5:
            return 0, True
        steps = max(1, int(np.ceil(dist / step_sz)))
        ex = 0
        for k in range(1, steps + 1):
            pt = start + (end_pt - start) * (k / steps)
            if not env.move_tip(pt, .1):
                return ex, False
            ex += 1
        return ex, True

    executed = 0
    # 1. IK-safe lift: try straight up, then slightly lower, then diagonal inward escape toward workspace center
    if tip[2] < LIFT_Z - .015:
        lift_cands = [
            np.array([tip[0], tip[1], LIFT_Z]),
            np.array([tip[0], tip[1], .798]),
            np.array([tip[0] * .80, min(tip[1] - .04, .12), .805]),
            np.array([tip[0] * .65, min(tip[1] - .06, .08), .805]),
            np.array([0.0, -.05, .805]),
        ]
        chosen_lift = None
        for lc in lift_cands:
            seg = np.array([[tip, lc]], dtype=np.float32)
            if env.path_costs(seg)[0] < 500.:
                chosen_lift = lc
                break
        if chosen_lift is None:
            chosen_lift = lift_cands[-1]
        ex, ok = move_linear(chosen_lift)
        executed += ex
        if not ok:
            # Emergency retreat via central workspace hub so arm NEVER locks at a corner
            ex2, _ = move_linear(np.array([0.0, -.05, .805]), step_sz=.028)
            executed += ex2

    # 2. High-z transit (fallback via central hub if direct line grazes IK boundary)
    cur_z = max(float(env.tip_position()[2]), .802)
    ex, ok = move_linear(np.array([tx, ty, cur_z]))
    executed += ex
    if not ok:
        ex_h, _ = move_linear(np.array([0.0, -.05, .805]), step_sz=.028)
        executed += ex_h
        ex_t, _ = move_linear(np.array([tx, ty, .805]), step_sz=.025)
        executed += ex_t

    # 3. Clean descent to PUSH_Z
    if descend:
        ex_d, _ = move_linear(np.array([tx, ty, PUSH_Z]))
        executed += ex_d
    env.settle()
    return executed


def analytic_micro_recovery(planner, tip, obs_pose, info, geometry, bystanders, env):
    """Pure RGB-D geometric fallback candidates when stagnated in the last 1cm (zero GT)."""
    from pointworld_robotwin_v2 import mppi
    from pointworld_robotwin_v2.servo_candidates import servo_paths, stalled_contact_paths
    commands = info['commands']
    planner.fine, planner.fine_step, planner.execution_commands = info['fine'], info['fine_step'], commands
    cands = []
    try:
        cands.extend(servo_paths(planner, tip, obs_pose))
        cands.extend(stalled_contact_paths(planner, tip, obs_pose))
        cands.extend(planner.contact_routes(tip, obs_pose)[:6])
    except Exception:
        return []
    if not cands:
        return []
    arr = np.asarray(cands, dtype=np.float32)
    arr = planner.legal_paths(arr, obs_pose)
    arr[:, commands + 1:] = arr[:, commands:commands + 1]
    land_bad = mppi.landing_collision(arr, obs_pose, geometry.distance)
    geo_bad = geometric_bystander_collision(arr, bystanders, commands)
    swept_bad = swept_object_bystander_collision(arr, obs_pose, geometry, bystanders, commands)
    valid = []
    for i in range(len(arr)):
        if land_bad[i] or geo_bad[i] or swept_bad[i]:
            continue
        if env.path_costs(arr[i:i + 1, :commands + 1])[0] < 500.:
            valid.append(arr[i])
            if len(valid) >= 4:
                break
    return valid


def object_coverage(env, idx, geometry, goal):
    """Simulator-scored coverage for evaluation reports."""
    from pointworld_robotwin_v2.geometry import Pose
    m = env.poses()[idx]
    actual = Pose(m[:2, 3], float(np.arctan2(m[1, 0], m[0, 0])))
    cov = float(geometry.contains(actual.local(goal.world(geometry.samples))).mean())
    ok = cov >= .90 and abs(float(m[2, 3]) - .755) < .01
    return cov, ok, actual


def generate_cross_table_layout(rng, shapes, n_objects):
    """Cross-table long-distance (16–26cm) & obstacle-corridor multi-object stress layout."""
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    chosen = list(rng.choice(shapes, size=n_objects, replace=False))
    for _ in range(200):
        layout, targets, occupied_start, occupied_goal = [], [], [], []
        ok = True
        for i, shape in enumerate(chosen):
            for _ in range(120):
                # Spread objects widely across left/right & front/back
                xy = rng.uniform([-.185, -.20], [.185, .12])
                yaw = float(rng.uniform(-np.pi, np.pi))
                poly = footprint(shape, xy, yaw)
                if (TABLE_REGION.buffer(-.015).contains(poly)
                        and all(poly.distance(p) > .034 for p in occupied_start)):
                    layout.append((shape, xy, yaw))
                    occupied_start.append(poly)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        for i, (shape, s_xy, s_yaw) in enumerate(layout):
            min_d = .16 if i == 0 else .11
            max_d = .26 if i == 0 else .22
            for _ in range(180):
                dist = rng.uniform(min_d, max_d)
                ang = rng.uniform(-np.pi, np.pi)
                g_xy = s_xy + np.array([np.cos(ang), np.sin(ang)]) * dist
                g_yaw = float(s_yaw + rng.uniform(-1.0, 1.0))
                poly = footprint(shape, g_xy, g_yaw)
                if (TABLE_REGION.buffer(-.02).contains(poly)
                        and all(poly.distance(p) > .028 for p in occupied_goal)
                        and all(poly.distance(occupied_start[j]) > .018 for j in range(n_objects) if j != i)):
                    targets.append((shape, Pose(g_xy, g_yaw)))
                    occupied_goal.append(poly)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        first_poly = occupied_start[0]
        left, front, right, _ = first_poly.bounds
        tip_xy = np.array([.5 * (left + right), max(-.28, front - .045)])
        return layout, targets, tip_xy
    return generate_multi_object_layout(rng, shapes, n_objects)


def generate_full_random_layout(rng, shapes, n_objects=2):
    """Completely random non-overlapping initial poses (x, y, 360-deg yaw) AND completely
    independent random non-overlapping matched target poses (x, y, 360-deg yaw) anywhere on table!
    """
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    chosen = list(rng.choice(shapes, size=n_objects, replace=False))
    start_inner = TABLE_REGION.buffer(-.018)
    goal_inner = TABLE_REGION.buffer(-.020)
    for _ in range(300):
        layout, targets, occupied_start, occupied_goal = [], [], [], []
        ok = True
        for shape in chosen:
            for _ in range(160):
                xy = rng.uniform([-.185, -.21], [.185, .13])
                yaw = float(rng.uniform(-np.pi, np.pi))
                poly = footprint(shape, xy, yaw)
                if start_inner.contains(poly) and all(poly.distance(p) > .034 for p in occupied_start):
                    layout.append((shape, xy, yaw))
                    occupied_start.append(poly)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        for i, (shape, s_xy, s_yaw) in enumerate(layout):
            sym = Geometry(shape).symmetry
            for _ in range(200):
                g_xy = rng.uniform([-.185, -.21], [.185, .13])
                g_yaw = float(rng.uniform(-np.pi, np.pi))
                poly = footprint(shape, g_xy, g_yaw)
                if not (goal_inner.contains(poly) and all(poly.distance(p) > .030 for p in occupied_goal)):
                    continue
                dist = float(np.linalg.norm(g_xy - s_xy))
                dyaw = abs(folded(g_yaw - s_yaw, sym))
                if dist >= .055 or dyaw >= .45:
                    targets.append((shape, Pose(g_xy, g_yaw)))
                    occupied_goal.append(poly)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        return layout, targets, initial_tip_for_layout(occupied_start)
    raise ValueError(f'Could not generate valid full_random {n_objects}-object layout')


def initial_tip_for_layout(occupied_start):
    from shapely.geometry import Point

    left, front, right, back = occupied_start[0].bounds
    cx, cy = .5 * (left + right), .5 * (front + back)
    for angle in np.linspace(-np.pi / 2, 1.5 * np.pi, 16, endpoint=False):
        for radius in (.095, .115, .135):
            candidate = np.array([cx + radius * np.cos(angle), cy + radius * np.sin(angle)])
            if not (-.25 <= candidate[0] <= .25 and -.28 <= candidate[1] <= .16):
                continue
            if all(Point(*candidate).distance(poly) > .030 for poly in occupied_start):
                return candidate
    return np.array([float(np.clip(cx, -.24, .24)), float(np.clip(front - .045, -.28, .16))])


def generate_unrestricted_layout(rng, shapes, n_objects=2):
    """Draw numbered objects independently, then draw a valid pose set for each endpoint."""
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose

    chosen = [str(name) for name in rng.choice(shapes, size=n_objects, replace=True)]

    def draw_poses(margin):
        table = TABLE_REGION.buffer(-margin)
        min_x, min_y, max_x, max_y = table.bounds
        for _ in range(10_000):
            xy = rng.uniform([min_x, min_y], [max_x, max_y], size=(n_objects, 2))
            yaw = rng.uniform(-np.pi, np.pi, size=n_objects)
            polygons = [footprint(shape, position, float(angle)) for shape, position, angle in zip(chosen, xy, yaw)]
            if not all(table.covers(poly) for poly in polygons):
                continue
            if any(a.intersects(b) for index, a in enumerate(polygons) for b in polygons[index + 1:]):
                continue
            return xy, yaw, polygons
        raise RuntimeError(f'Could not draw a collision-free {n_objects}-object pose set')

    starts, start_yaws, occupied = draw_poses(.018)
    goals, goal_yaws, _ = draw_poses(.020)
    layout = [(shape, xy, float(yaw)) for shape, xy, yaw in zip(chosen, starts, start_yaws)]
    targets = [(shape, Pose(xy, float(yaw))) for shape, xy, yaw in zip(chosen, goals, goal_yaws)]
    return layout, targets, initial_tip_for_layout(occupied)


def finishing_camera(env):
    """Install an independent view for terminal pose checks without consuming scene RNG."""
    import sapien

    position = np.array([.03, .56, 1.52])
    forward = np.array([0., -.015, .755]) - position
    forward /= np.linalg.norm(forward)
    left = np.cross([0., 0., 1.], forward)
    left /= np.linalg.norm(left)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
    transform[:3, 3] = position
    camera = env.scene.add_camera(name='terminal_rgbd', width=320, height=180,
                                  fovy=np.deg2rad(45), near=.1, far=3.)
    camera.entity.set_pose(sapien.Pose(transform))
    return camera


def interior_alignment_pose(observed, goal, geometry, bystanders):
    from pointworld_robotwin_v2.geometry import Pose

    xy = np.clip(goal.xy, [-.13, -.16], [.13, .065])
    if (np.linalg.norm(goal.xy - xy) < .045 or np.linalg.norm(goal.xy - observed.xy) < .065
            or abs(folded(observed.yaw - goal.yaw, geometry.symmetry)) < .42):
        return None
    staging = Pose(xy, goal.yaw)
    if any((geometry.distance(staging.local(cloud[:, :2])) < .024).any()
           for cloud in bystanders if len(cloud)):
        return None
    return staging


def run_multi_object_episode(factory, robotwin, gripper, student, shield, seed, shapes, n_objects, output,
                             max_replans_per_obj=30, use_subgoal=False, cross_table=False, full_random=False,
                             finger_footprint=None, stall_recovery=False, blocker_recovery=False,
                             finish_recovery=False, terminal_alignment=False, compact_terminal=False,
                             resilient_recovery=False, rear_goal_recovery=False, guarded_finish=False,
                             confirm_finish=False, unrestricted_layout=False, adaptive_layout=False,
                             rear_micro_pull=False, triangle_student=None, unified_v24=False, unified_v25=False,
                             edge_student=None, unified_v26=False, bystander_student=None, unified_v27=False,
                             unified_v28=False, unified_v29=False, unified_v30=False, unified_v31=False,
                             unified_v32=False, unified_v33=False, unified_v34=False, unified_v35=False,
                             unified_v36=False):
    from pointworld_robotwin_train.benchmark import rgbd_scene
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_train.shapes import footprint
    from pointworld_robotwin_v2 import mppi
    from pointworld_robotwin_v2.control_contract import contract
    # Older regressions execute standalone AST branches without signature defaults.
    # Keep the new flag default-off in those scopes as well.
    unified_v35 = unified_v35 or locals().get('unified_v36', False)
    unified_v34 = unified_v34 or unified_v35
    unified_v32 = unified_v32 or unified_v33 or unified_v34
    unified_v31 = unified_v31 or unified_v32
    unified_v30 = unified_v30 or unified_v31
    unified_v29 = unified_v29 or unified_v30
    unified_v28 = unified_v28 or unified_v29
    unified_v27 = unified_v27 or unified_v28
    unified_v26 = unified_v26 or unified_v27
    unified_v25 = unified_v25 or unified_v26
    unified_v24 = unified_v24 or unified_v25
    phase_a_transfer = (full_random or unified_v24) and finger_footprint is not None
    rng = np.random.default_rng(seed)
    if unrestricted_layout:
        layout, targets, first_tip = generate_unrestricted_layout(rng, shapes, n_objects)
    elif full_random:
        layout, targets, first_tip = generate_full_random_layout(rng, shapes, n_objects)
    elif cross_table:
        layout, targets, first_tip = generate_cross_table_layout(rng, shapes, n_objects)
    else:
        layout, targets, first_tip = generate_multi_object_layout(rng, shapes, n_objects)
    geometries = [Geometry(item[0]) for item in layout]
    control = contract(PROFILE)
    folder = output / f'multi{n_objects}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)

    if unified_v32:
        controller = 'unified_v36' if locals().get('unified_v36', False) else 'unified_v35' if unified_v35 else 'unified_v34' if unified_v34 else 'unified_v33' if unified_v33 else 'unified_v32'
    elif unified_v31:
        controller = 'unified_v31'
    elif unified_v30:
        controller = 'unified_v30'
    elif unified_v29:
        controller = 'unified_v29'
    elif unified_v28:
        controller = 'unified_v28'
    elif unified_v27:
        controller = 'unified_v27'
    elif unified_v26:
        controller = 'unified_v26'
    elif unified_v25:
        controller = 'unified_v25'
    elif unified_v24:
        controller = 'unified_v24'
    elif full_random:
        versions = ((rear_micro_pull, 23), (adaptive_layout, 22), (confirm_finish, 21),
                    (guarded_finish, 20), (rear_goal_recovery, 19), (resilient_recovery, 18),
                    (compact_terminal, 17), (terminal_alignment, 16), (finish_recovery, 15),
                    (blocker_recovery, 14), (stall_recovery, 13), (phase_a_transfer, 11))
        controller = next((f'phaseB_v{version}' for enabled, version in versions if enabled),
                          'multi_object_v8_3layer')
    else:
        controller = 'multi_object_v7_subgoal' if use_subgoal else 'multi_object_v5'

    row = dict(
        seed=int(seed),
        n_objects=int(n_objects),
        shapes=[item[0] for item in layout],
        shield_4a=bool(shield is not None),
        use_subgoal=bool(use_subgoal),
        cross_table=bool(cross_table),
        full_random=bool(full_random),
        controller_version=controller,
        policy_sha256=student.sha256,
        status='time_limit',
        all_success=False,
        objects_succeeded=0,
        per_object_coverage=[],
        total_replans=0,
        total_commands=0,
        geo_vetoes=0,
        swept_vetoes=0,
        viability_vetoes=0,
        escape_oblique=0,
        escape_hook=0,
        escape_pivot2=0,
        pinch_rescues=0,
        shield4a_queries=0,
        shield4a_vetoes=0,
        shield4a_soft_fallbacks=0,
        repositions=0,
        micro_recoveries=0,
        subgoal_steps=0,
        namo_parks=0,
        bystander_disturbances_over_10mm=0,
    )
    if unified_v35:
        row.update(tamp_cycle_breaks=0, tamp_cycle_break_picks=0,
                   tamp_cycle_break_pushes=0, tamp_proactive_picks=0)
    if triangle_student is not None:
        row['triangle_policy_sha256'] = triangle_student.sha256
    if edge_student is not None:
        row['edge_policy_sha256'] = edge_student.sha256
    if bystander_student is not None:
        row['bystander_policy_sha256'] = bystander_student.sha256
    if blocker_recovery:
        row['blocker_parks'] = 0
    if finish_recovery or unified_v24:
        row.update(finish_rechecks=0, finishing_reserves=0)
    if terminal_alignment:
        row['terminal_alignment_plans'] = 0
    if compact_terminal:
        row['finishing_tail_slots'] = 0
    if resilient_recovery:
        row.update(wrist_restores=0, wrist_restore_failures=0, zero_command_steps=0)
    if rear_goal_recovery:
        row['endgame_reobservations'] = 0
    if guarded_finish:
        row.update(front_edge_vetoes=0, rear_edge_vetoes=0, scene_finishing_slots=0)
    if confirm_finish or unified_v24:
        row['finish_observations'] = []
    if adaptive_layout:
        row.update(edge_alignment_stages=0, early_yields=0, lateral_vetoes=0, third_view_confirmations=0)
    if rear_micro_pull:
        row.update(short_pull_attempts=0, short_pulls=0)
    if unrestricted_layout:
        row['layout_distribution'] = 'unrestricted-table-v1'
        row['poses'] = [dict(shape=shape, start_xy=xy.tolist(), start_yaw=yaw,
                             goal_xy=goal.xy.tolist(), goal_yaw=goal.yaw)
                        for (shape, xy, yaw), (_, goal) in zip(layout, targets)]
    env = factory()
    env.layout, env.rng, env.views = layout, rng, 2
    env.has_targets = True
    env.target_layout = targets
    started = time.monotonic()
    try:
        env.setup(robotwin, seed)
        extra_camera = finishing_camera(env) if adaptive_layout or unified_v24 else None
        # IK-safe step-0 pusher placement (guarantees zero step-0 reachability errors on random spawns)
        placed = False
        tip_cands = [first_tip]
        if full_random or cross_table or unrestricted_layout:
            from shapely.geometry import Point
            from pointworld_robotwin_train.shapes import footprint as _fp
            occ0 = [_fp(sh, xy, yaw) for sh, xy, yaw in layout]
            c0 = np.asarray(layout[0][1], np.float64)
            for ang in np.linspace(-np.pi / 2, 1.5 * np.pi, 16, endpoint=False):
                for rad in (.10, .125, .15):
                    cand = c0 + np.array([np.cos(ang), np.sin(ang)]) * rad
                    if -.24 <= cand[0] <= .24 and -.27 <= cand[1] <= .13:
                        if all(Point(float(cand[0]), float(cand[1])).distance(p) > .028 for p in occ0):
                            tip_cands.append(cand)
                            break
            for fallback_xy in ([0., -.24], [-.16, -.20], [.16, -.20], [0., -.12], [-.18, -.05], [.18, -.05]):
                cand = np.array(fallback_xy, np.float64)
                if all(Point(float(cand[0]), float(cand[1])).distance(p) > .022 for p in occ0):
                    tip_cands.append(cand)
        for tc in tip_cands:
            try:
                env.position_pusher(tc)
                placed = True
                break
            except RuntimeError:
                continue
        if not placed:
            env.position_pusher(first_tip)
        actor_ids = [actor.per_scene_id for actor in env.actors]
        base = env.articulation.get_root_pose().to_transformation_matrix()
        observed_poses = [None] * n_objects
        completed = [False] * n_objects
        attempts = [0] * n_objects
        if unified_v29 and full_random and n_objects >= 3:
            max_replans_per_obj = max(max_replans_per_obj, 50)
        budgets = [max_replans_per_obj] * n_objects
        ever_completed = [False] * n_objects
        feature_rng = np.random.default_rng(seed + 77001)
        generator = student.torch.Generator().manual_seed(seed)
        base_scene_limit = n_objects * max_replans_per_obj + (18 if unified_v24 and n_objects >= 3 else 12)
        max_total_replans = base_scene_limit + (12 if guarded_finish else 0)
        if unified_v29 and full_random and n_objects >= 3:
            base_scene_limit = n_objects * max_replans_per_obj
            max_total_replans = base_scene_limit + 36
        max_namo_parks = max(3, n_objects + 2) if unified_v24 else 3
        namo_parked_objects = set()
        completion_thresholds = [
            .945 if geom.shape == 'rectangle' else .935 if geom.shape in ('cross', 'L', 'T') else .925
            for geom in geometries
        ]
        confirm_thresholds = [confirmation_threshold(geom.shape, unified_v26, unified_v29=unified_v29)
                              for geom in geometries]

        def workspace_path_safe(path, front_floor, rear_limit, lateral, pose, geometry, goal=None):
            if front_floor is None and rear_limit is None and lateral is None:
                return True
            predicted = limit_surface_rollout(path, pose, geometry)[1:]
            if unified_v24:
                if not predicted:
                    return True
                start = pose.world(geometry.polygon)
                sweep = np.stack([p.world(geometry.polygon) for p in predicted])
                end_pose = predicted[-1]

                def edge_safe(current, outward, limit):
                    if current < limit - .015:
                        return bool((outward <= limit).all())
                    wobble_cap = max(limit, current + .008) if unified_v25 else current + .008
                    end_cap = max(limit, current + .002) if unified_v25 else current + .002
                    if (outward[:-1] > wobble_cap).any():
                        return False
                    if outward[-1] <= end_cap:
                        return True
                    return goal is not None and (
                        geometry.distance(end_pose.local(goal.world(geometry.samples))) <= 0
                    ).mean() >= .90

                front_safe = front_floor is None or edge_safe(
                    -float(start[:, 1].min()), -sweep[:, :, 1].min(axis=1), -front_floor
                )
                if unified_v30 and parking_target is None:
                    # Hard footprint bound: no wobble/goal-coverage exemption at the back wall.
                    rear_safe = rear_limit is None or bool((sweep[:, :, 1].max(axis=1) <= rear_limit).all())
                else:
                    rear_safe = rear_limit is None or edge_safe(
                        float(pose.xy[1]), np.array([p.xy[1] for p in predicted]), rear_limit
                    )
                lateral_safe = lateral is None or (
                    edge_safe(-float(start[:, 0].min()), -sweep[:, :, 0].min(axis=1), -lateral[0])
                    and edge_safe(float(start[:, 0].max()), sweep[:, :, 0].max(axis=1), lateral[1])
                )
                row['front_edge_vetoes'] += not front_safe
                row['rear_edge_vetoes'] += not rear_safe
                if lateral is not None:
                    row['lateral_vetoes'] += not lateral_safe
                return front_safe and rear_safe and lateral_safe
            front_safe = front_floor is None or all(
                float(p.world(geometry.polygon)[:, 1].min()) >= front_floor for p in predicted
            )
            rear_safe = rear_limit is None or all(float(p.xy[1]) <= rear_limit for p in predicted)
            row['front_edge_vetoes'] += not front_safe
            row['rear_edge_vetoes'] += not rear_safe
            if lateral is None:
                return front_safe and rear_safe
            sweep_x = np.stack([p.world(geometry.polygon)[:, 0] for p in predicted])
            lateral_safe = sweep_x.min() >= lateral[0] and sweep_x.max() <= lateral[1]
            row['lateral_vetoes'] += not lateral_safe
            return front_safe and rear_safe and lateral_safe

        def observe_all(verify=False):
            for attempt_obs in range(2):
                robot, normals = gripper.world_points(env.articulation)
                use_extra = verify and (attempt_obs == 0 or unified_v24)
                if unified_v25:
                    use_extra = extra_camera is not None and (use_extra or attempt_obs == 1)
                if use_extra:
                    env.cameras_rgbd.append(extra_camera)
                    try:
                        cameras = env.capture_clip(True)
                    finally:
                        env.cameras_rgbd.pop()
                else:
                    cameras = env.capture_clip(True)
                scenes = []
                try:
                    for idx in range(n_objects):
                        ordered = [actor_ids[idx]] + [actor_ids[j] for j in range(n_objects) if j != idx]
                        sc = rgbd_scene(cameras, robot, rng, actor_ids=ordered)
                        observed_poses[idx] = geometries[idx].fit(sc['top_points'], observed_poses[idx])
                        sc['pose'] = observed_poses[idx]
                        scenes.append(sc)
                    return scenes, robot, normals
                except ValueError:
                    if attempt_obs == 0:
                        # Gripper may be occluding a small object; lift clear and re-observe
                        safe_transit_and_descend(env, np.array([0., -.27]), descend=False)
                        continue
                    raise

        with (folder / 'steps.jsonl').open('w') as stream:
            current_idx = None
            memory = None
            planner = None
            parking_target = None
            just_parked_idx = None
            prev_active_pose = None
            obj_stalled = 0
            best_cov_obj = 0.0
            no_best_gain = 0
            best_se2_dist = float('inf')
            best_se2_yaw = float('inf')
            no_se2_prog = 0
            deadlock_queue = []
            escape_mode = None
            escape_cooldown = 0
            no_y_escape = 0
            last_esc_tag = None
            last_esc_pose = None
            banned_esc_tags = {}
            pinch_counts = [0] * n_objects
            short_pull_counts = [0] * n_objects
            pinch_cooldown = 0
            fine_micro_misses = 0
            last_micro_pose = None
            reposition_streak = 0
            escape_contact = None
            rejected_contacts = set()
            last_clearance_pose = None
            pose_anchor = None
            anchor_stall = 0
            obj_progress_anchor_cov = None
            obj_progress_anchor_xy = None
            steps_since_cov_gain = 0
            macro_stall = 0
            resume_after_park = None
            park_deadline = None
            swept_veto_streak = 0
            moved_blockers = set()
            broken_cycles = set()
            proactive_pick_counts = [0] * n_objects
            pickable_exhausted = set()
            tamp_pending_action = None
            tamp_parking_action = None
            tamp_recheck_pick = False
            tamp_reference_xy = None
            tamp_reference_completed = list(completed)
            tamp_last_active = None
            finish_recheck_objects = set()
            finishing_reserves = set()
            tail_reserves = set()
            zero_command_streak = 0
            endgame_reobserved = set()
            scene_finishing_reserves = set()
            yielded_objects = set()
            edge_stages = {}
            recheck_threshold = .948 if confirm_finish else .935
            recheck_trigger = .965 if (unified_v24 or confirm_finish or adaptive_layout) else .94
            recheck_limit = 2 if unified_v24 or confirm_finish else 1
            for total_step in range(1, max_total_replans + 1):
                scenes, robot, normals = observe_all(verify=unified_v25 and bool(finish_recheck_objects))
                if unified_v35 and tamp_reference_xy is not None:
                    if any(j != tamp_last_active and np.linalg.norm(p.xy - tamp_reference_xy[j]) >= .025
                           for j, p in enumerate(observed_poses)):
                        pickable_exhausted.clear()
                observed_goals = []
                for i in range(n_objects):
                    observed = phase(geometries[i], targets[i][1], observed_poses[i], control)
                    observed_goals.append(observed['coverage'])
                    if unified_v24:
                        threshold = (confirm_thresholds[i] if i in finish_recheck_objects
                                     else (.910 if completed[i] else completion_thresholds[i]))
                    elif phase_a_transfer:
                        threshold = recheck_threshold if i in finish_recheck_objects else (.905 if completed[i] else .925)
                        if resilient_recovery and geometries[i].shape == 'rectangle' and not completed[i]:
                            threshold = max(threshold, .945)
                    else:
                        threshold = .90
                    ok = observed['coverage'] >= threshold
                    if unified_v25 and ok:
                        finish_recheck_objects.discard(i)
                    if i == current_idx and blocker_recovery and resume_after_park is not None:
                        ok = False
                    if unified_v35 and i == current_idx and parking_target is not None:
                        ok = False
                    if ok:
                        ever_completed[i] = True
                    elif not unified_v25 and ever_completed[i] and attempts[i] >= budgets[i]:
                        budgets[i] = attempts[i] + 8
                    completed[i] = ok
                if ((finish_recovery or unified_v24) and all(completed)
                        and row['finish_rechecks'] < recheck_limit and min(observed_goals) < recheck_trigger
                        and (unified_v24 or total_step < max_total_replans)):
                    row['finish_rechecks'] += 1
                    pre_recheck_goals = observed_goals
                    tip_now = env.tip_position().copy()
                    for height in ((.835, LIFT_Z) if (confirm_finish or adaptive_layout or unified_v24) else (LIFT_Z,)):
                        lifted = np.r_[tip_now[:2], height]
                        if tip_now[2] < height and env.path_costs(np.asarray([[tip_now, lifted]], np.float32))[0] < 500.:
                            row['total_commands'] += int(env.move_tip(lifted, .20 if confirm_finish else .15))
                            env.settle()
                            break
                    scenes, robot, normals = observe_all(verify=adaptive_layout or unified_v24)
                    observed_goals = [phase(geom, target[1], pose, control)['coverage']
                                      for geom,target,pose in zip(geometries, targets, observed_poses)]
                    if unified_v24:
                        if unified_v28:
                            if unified_v34:
                                fps_check = [footprint(geometries[j].shape, observed_poses[j].xy,
                                                       observed_poses[j].yaw) for j in range(n_objects)]
                            for i in range(n_objects):
                                clear_i = (unified_v34 and all(fps_check[i].distance(fps_check[j]) >= .035
                                                              for j in range(n_objects) if j != i))
                                abundant_i = attempts[i] + 12 <= budgets[i] and total_step + 15 <= max_total_replans
                                confirm_thresholds[i] = confirmation_threshold(
                                    geometries[i].shape, unified_v26=True, unified_v28=True, unified_v29=unified_v29,
                                    plenty_budget=(attempts[i] + 5 <= budgets[i]
                                                   and total_step + 6 <= max_total_replans),
                                    unified_v34=unified_v34, full_random=full_random,
                                    abundant_budget=abundant_i, clear_of_bystanders=clear_i,
                                    unified_v36=locals().get('unified_v36', False))
                        # Exhausted objects still count as failures. The reserve and scheduler
                        # checks below decide which objects have room to resume.
                        finish_recheck_objects = {
                            i for i, cov in enumerate(observed_goals) if cov < confirm_thresholds[i]
                        }
                        for i in finish_recheck_objects:
                            completion_thresholds[i] = max(completion_thresholds[i], confirm_thresholds[i])
                    else:
                        confirm_threshold = .928 if adaptive_layout else recheck_threshold
                        finish_recheck_objects = {i for i, cov in enumerate(observed_goals)
                                                  if cov < confirm_threshold and (attempts[i] < budgets[i]
                                                                     or (cov >= .84 and i not in finishing_reserves))}
                    for i in finish_recheck_objects:
                        completed[i] = False
                    if confirm_finish or unified_v24:
                        row['finish_observations'].append(dict(step=total_step, before=pre_recheck_goals,
                                                              after=observed_goals, reopened=sorted(finish_recheck_objects)))
                    if adaptive_layout:
                        row['third_view_confirmations'] += 1
                if unified_v35:
                    if any(done and not old for done, old in zip(completed, tamp_reference_completed)):
                        pickable_exhausted.clear()
                    tamp_reference_completed = list(completed)
                    tamp_reference_xy = [p.xy.copy() for p in observed_poses]
                    tamp_last_active = current_idx
                if all(completed):
                    break
                if guarded_finish and total_step > base_scene_limit and min(observed_goals) < (.72 if unified_v25 else .80):
                    break
                unfinished = [i for i in range(n_objects) if not completed[i]]
                if unified_v25:
                    if len(unfinished) == 1:
                        u_i = unfinished[0]
                        if attempts[u_i] >= budgets[u_i]:
                            if total_step < base_scene_limit:
                                budgets[u_i] = attempts[u_i] + min(12, base_scene_limit - total_step)
                            elif total_step < max_total_replans and observed_goals[u_i] >= .75:
                                reserve = max_total_replans - total_step
                                budgets[u_i] = attempts[u_i] + reserve
                                finishing_reserves.add(u_i)
                                row['finishing_reserves'] += reserve
                    else:
                        for i in unfinished:
                            if ever_completed[i] and attempts[i] >= budgets[i]:
                                budgets[i] = attempts[i] + 8
                elif len(unfinished) == 1:
                    u_i = unfinished[0]
                    if attempts[u_i] >= budgets[u_i] and budgets[u_i] < max_replans_per_obj + 10 and total_step < max_total_replans:
                        budgets[u_i] = min(max_replans_per_obj + 10, budgets[u_i] + 10)
                    elif (finish_recovery and attempts[u_i] >= budgets[u_i] and u_i not in finishing_reserves
                          and observed_goals[u_i] >= .84 and total_step < max_total_replans):
                        # Reallocate unused scene slots to the last nearly aligned object.
                        reserve = min(6, max_total_replans - total_step)
                        budgets[u_i] += reserve
                        finishing_reserves.add(u_i)
                        row['finishing_reserves'] += reserve
                    elif (compact_terminal and u_i == current_idx and u_i in finishing_reserves
                          and u_i not in tail_reserves and attempts[u_i] >= budgets[u_i]
                          and escape_mode == 'fine_micro' and deadlock_queue and total_step < max_total_replans):
                        reserve = min(2, (len(deadlock_queue) + 9) // 10, max_total_replans - total_step)
                        budgets[u_i] += reserve
                        tail_reserves.add(u_i)
                        row['finishing_tail_slots'] += reserve

                if guarded_finish and min(observed_goals) >= .82:
                    for i in unfinished:
                        if attempts[i] >= budgets[i] and i not in scene_finishing_reserves:
                            reserve = min(6, max_total_replans - total_step + 1)
                            budgets[i] += reserve
                            scene_finishing_reserves.add(i)
                            row['scene_finishing_slots'] += reserve

                # A temporary NAMO park only needs to reach the target XY neighborhood.
                preferred_after_park = None
                park_done = (
                    parking_target is not None and current_idx is not None
                    and float(np.linalg.norm(observed_poses[current_idx].xy - parking_target.xy)) < .038
                )
                if ((parking_target is not None and park_deadline is not None) if unified_v28
                        else resume_after_park is not None) and attempts[current_idx] >= park_deadline:
                    park_done = True
                if park_done:
                    just_parked_idx = current_idx
                    parking_target = None
                    tamp_parking_action = None
                    if unified_v28:
                        park_deadline = None
                    preferred_after_park = resume_after_park
                    resume_after_park = None
                    # Reset current_idx so scheduler picks the newly unblocked OTHER object!
                    current_idx = None

                override_park = None
                yield_to = None
                tamp_pending_action = None
                if unified_v35:
                    schedule_tamp = (
                        current_idx is None or completed[current_idx]
                        or attempts[current_idx] >= budgets[current_idx]
                        or tamp_recheck_pick
                        or (parking_target is None and not deadlock_queue
                            and ((macro_stall >= 6 and (macro_stall - 6) % 4 == 0)
                                 or (anchor_stall >= 6 and (anchor_stall - 6) % 4 == 0)
                                 or swept_veto_streak >= 3)))
                    if schedule_tamp:
                        tamp_pending_action = plan_tamp_action(
                            observed_poses, geometries, targets, completed, attempts, budgets,
                            full_random=full_random, moved_blockers=moved_blockers,
                            broken_cycles=broken_cycles, pickable_exhausted=pickable_exhausted,
                            proactive_pick_counts=proactive_pick_counts,
                            allow_proactive_pick=(full_random or n_objects >= 3),
                            unified_v36=locals().get('unified_v36', False))
                        tamp_recheck_pick = False
                        if tamp_pending_action is None:
                            break
                        if (locals().get('unified_v36', False) and not full_random
                                and tamp_pending_action['mode'] == 'push'
                                and tamp_pending_action['reason'] == 'topological_unblocked'
                                and (current_idx is None or completed[current_idx]
                                     or attempts[current_idx] >= budgets[current_idx])):
                            # Preserve v32's proven normal-mode ordering for ordinary pushes.
                            mask_done = [completed[i] or attempts[i] >= budgets[i] for i in range(n_objects)]
                            tamp_pending_action['obj_idx'] = choose_v36_normal_push(
                                observed_poses, geometries, targets, mask_done, moved_blockers)
                if (not unified_v35 or (locals().get('unified_v36', False)
                        and current_idx is not None
                        and (tamp_pending_action is None
                             or (tamp_pending_action['mode'] == 'push'
                                 and tamp_pending_action['obj_idx'] == current_idx)))):
                    if (blocker_recovery and current_idx is not None and not completed[current_idx]
                            and parking_target is None and not deadlock_queue
                            and ((anchor_stall >= 7 or macro_stall >= 6 or swept_veto_streak >= 3) if unified_v28
                                 else anchor_stall >= (8 if unified_v25 else 10))
                            and (row['blocker_parks'] < ((4 if n_objects >= 3 else 3) if unified_v34
                                                         else (3 if n_objects >= 3 else 2)) if unified_v28
                                 else row['blocker_parks'] < 2 if unified_v25 else row['namo_parks'] < max_namo_parks)
                            and attempts[current_idx] < budgets[current_idx]):
                        a = current_idx
                        for i in rank_override_blockers(
                                a, completed, attempts, budgets, observed_poses, geometries, targets,
                                moved_blockers, yielded_objects,
                                severe_stall=(macro_stall >= 8 or anchor_stall >= 8 or swept_veto_streak >= 3),
                                unified_v25=unified_v25, unified_v29=unified_v29, unified_v34=unified_v34):
                            park = find_temporary_parking_pose(i, observed_poses, geometries, targets,
                                                               prefer_interior=unified_v28)
                            if park is not None:
                                override_park = (i, park)
                                resume_after_park = a
                                if unified_v29:
                                    budgets[i] = max(budgets[i], attempts[i] + 12)
                                park_deadline = min(budgets[i], attempts[i] + (12 if unified_v29 else 10))
                                moved_blockers.add(i)
                                row['blocker_parks'] += 1
                                break

                    if (adaptive_layout and current_idx is not None
                            and (override_park is None or not locals().get('unified_v36', False))
                            and parking_target is None and not completed[current_idx] and not deadlock_queue
                            and ((anchor_stall >= 7 or macro_stall >= 6 or swept_veto_streak >= 3) if unified_v28
                                 else anchor_stall >= (8 if unified_v24 else 9)) and observed_goals[current_idx] < .86):
                        if unified_v24:
                            from shapely.geometry import LineString

                            pose, goal = observed_poses[current_idx], targets[current_idx][1]
                            shape = geometries[current_idx].shape
                            active_poly = footprint(shape, pose.xy, pose.yaw)
                            goal_poly = footprint(shape, goal.xy, goal.yaw)
                            corridor = LineString([pose.xy, goal.xy]).buffer(.045)
                            blockers = []
                            for j in unfinished:
                                if unified_v29 and j in moved_blockers:
                                    continue
                                if j == current_idx or attempts[j] >= budgets[j] or (current_idx, j) in yielded_objects:
                                    continue
                                blocker = footprint(geometries[j].shape, observed_poses[j].xy, observed_poses[j].yaw)
                                distance = active_poly.distance(blocker)
                                if distance < .045 or corridor.intersects(blocker) or goal_poly.distance(blocker) < .014:
                                    blockers.append((distance, j))
                            if blockers:
                                yield_to = min(blockers)[1]
                        elif current_idx not in yielded_objects:
                            yield_to = next((i for i in unfinished if i != current_idx and attempts[i] < budgets[i]), None)
                if locals().get('unified_v36', False) and (override_park is not None or yield_to is not None):
                    # Hand control to the existing bounded v34 park/yield branches.
                    tamp_pending_action = None
                tamp_switch = (tamp_pending_action is not None and not (
                    tamp_pending_action['mode'] == 'push' and tamp_pending_action['obj_idx'] == current_idx
                    and parking_target is None))
                if (tamp_switch or override_park or yield_to is not None or current_idx is None
                        or completed[current_idx] or attempts[current_idx] >= budgets[current_idx]):
                    mask_done = [completed[i] or attempts[i] >= budgets[i] for i in range(n_objects)]
                    # Avoid immediately re-picking the just-parked object when another unblocked object exists
                    if tamp_pending_action is not None:
                        next_idx = tamp_pending_action['obj_idx']
                    elif override_park is not None:
                        next_idx = override_park[0]
                    elif yield_to is not None:
                        yielded_objects.add((current_idx, yield_to) if unified_v24 else current_idx)
                        row['early_yields'] += 1
                        next_idx = yield_to
                    elif preferred_after_park is not None and not mask_done[preferred_after_park]:
                        next_idx = preferred_after_park
                        just_parked_idx = None
                    elif just_parked_idx is not None and sum(not m for m in mask_done) > 1:
                        alt_mask = list(mask_done)
                        alt_mask[just_parked_idx] = True
                        next_idx = choose_next_object(observed_poses, geometries, targets, alt_mask, unified_v24, unified_v28,
                                                      unified_v29=unified_v29,
                                                      moved_blockers=moved_blockers if unified_v29 else ())
                        just_parked_idx = None
                    else:
                        next_idx = choose_next_object(observed_poses, geometries, targets, mask_done, unified_v24, unified_v28,
                                                      unified_v29=unified_v29,
                                                      moved_blockers=moved_blockers if unified_v29 else ())
                    if next_idx is None:
                        break
                    parking_target = None
                    if unified_v35 and tamp_pending_action is not None:
                        if tamp_pending_action['mode'] == 'cycle_break_push':
                            parking_target = tamp_pending_action['staging_pose']
                            budgets[next_idx] = max(budgets[next_idx], attempts[next_idx] + 12)
                            broken_cycles.add(tamp_pending_action['cycle_sig'])
                            moved_blockers.add(next_idx)
                            row['tamp_cycle_breaks'] += 1
                            row['tamp_cycle_break_pushes'] += 1
                            row['namo_parks'] += 1
                            tamp_parking_action = tamp_pending_action
                    elif unified_v35:
                        if override_park:
                            parking_target = override_park[1]
                            row['namo_parks'] += 1
                    else:
                        # Limit NAMO parking attempts to bound repeated scheduling.
                        if override_park is not None:
                            parking_target = override_park[1]
                            row['namo_parks'] += 1
                        elif use_subgoal and row['namo_parks'] < max_namo_parks:
                            fps = [footprint(geometries[j].shape, observed_poses[j].xy, observed_poses[j].yaw) for j in range(n_objects)]
                            g_poly = footprint(geometries[next_idx].shape, targets[next_idx][1].xy, targets[next_idx][1].yaw)
                            if should_initial_namo_park(next_idx, g_poly, fps, completed,
                                                        namo_parked_objects, unified_v30=unified_v30):
                                park = find_temporary_parking_pose(next_idx, observed_poses, geometries, targets,
                                                                   prefer_interior=unified_v28)
                                if park is not None:
                                    parking_target = park
                                    if unified_v30:
                                        namo_parked_objects.add(next_idx)
                                    row['namo_parks'] += 1
                    if unified_v28:
                        park_deadline = min(budgets[next_idx], attempts[next_idx] + 12) if parking_target is not None else None
                        swept_veto_streak = 0
                    active_goal_init = parking_target if parking_target is not None else targets[next_idx][1]
                    if use_subgoal:
                        sub_init, _, _ = compute_active_subgoal(
                            observed_poses[next_idx], active_goal_init, geometries[next_idx], scenes[next_idx]['bystanders'],
                            avoid_back_edge=unified_v28, keep_back_cap_relaxed=unified_v29,
                        )
                    else:
                        sub_init = active_goal_init
                    if unified_v30:
                        sub_init = clamp_back_wall_subgoal(sub_init, observed_poses[next_idx],
                                                          targets[next_idx][1], parking_target)
                    need_transit = (current_idx is None and float(np.linalg.norm(env.tip_position()[:2] - observed_poses[next_idx].xy)) > .14) or (
                        current_idx is not None and next_idx != current_idx
                    )
                    if need_transit and not (unified_v35 and tamp_pending_action is not None
                                             and tamp_pending_action['mode'] in
                                             ('cycle_break_pick', 'direct_pick_place')):
                        approach = find_safe_approach_xy(
                            env, observed_poses[next_idx], sub_init,
                            geometries[next_idx], scenes[next_idx]['bystanders'],
                        )
                        row['total_commands'] += safe_transit_and_descend(env, approach, descend=True)
                        scenes, robot, normals = observe_all(verify=unified_v25 and bool(finish_recheck_objects))
                    current_idx = next_idx
                    prev_active_pose = None
                    obj_stalled = 0
                    best_cov_obj = 0.0
                    no_best_gain = 0
                    best_se2_dist = float('inf')
                    best_se2_yaw = float('inf')
                    no_se2_prog = 0
                    deadlock_queue = []
                    escape_mode = None
                    escape_cooldown = 0
                    no_y_escape = 0
                    last_esc_tag = None
                    last_esc_pose = None
                    banned_esc_tags = {}
                    pinch_cooldown = 0
                    fine_micro_misses = 0
                    last_micro_pose = None
                    reposition_streak = 0
                    zero_command_streak = 0
                    escape_contact = None
                    rejected_contacts.clear()
                    last_clearance_pose = None
                    pose_anchor = None
                    anchor_stall = 0
                    obj_progress_anchor_cov = None
                    obj_progress_anchor_xy = None
                    steps_since_cov_gain = 0
                    macro_stall = 0
                    memory = Memory(geometries[current_idx].symmetry)
                    planner = mppi.MPPI(
                        None, targets[current_idx][1], seed + current_idx * 31, env.path_costs,
                        samples=24, iterations=2, horizon=20, contact_weight=0., precision=True,
                        geometry=geometries[current_idx], control_profile=PROFILE,
                    )

                if (unified_v35 and tamp_pending_action is not None
                        and tamp_pending_action['mode'] in ('cycle_break_pick', 'direct_pick_place')):
                    action = tamp_pending_action
                    b = action['obj_idx']
                    before_poses = env.poses().copy()
                    p_cmds, p_ok = execute_tamp_pick_candidates(
                        env, observed_poses[b], geometries[b], scenes[b]['bystanders'], action,
                        **(dict(tamp_high_carry=True) if locals().get('unified_v36', False) else {}))
                    if p_ok or p_cmds > 0:
                        wrist_commands, wrist_ok = restore_pusher_wrist(env, allow_joint_fallback=True)
                        row['wrist_restores'] = row.get('wrist_restores', 0) + 1
                        row['wrist_restore_failures'] = row.get('wrist_restore_failures', 0) + int(not wrist_ok)
                        p_cmds += wrist_commands
                        attempts[b] += 1
                        pickable_exhausted.clear()
                        row['pinch_rescues'] += int(p_ok)
                        if action['mode'] == 'cycle_break_pick':
                            row['tamp_cycle_breaks'] += 1
                            row['tamp_cycle_break_picks'] += 1
                            row['tamp_proactive_picks'] += 1
                            broken_cycles.add(action['cycle_sig'])
                            moved_blockers.add(b)
                            current_idx = None
                        else:
                            proactive_pick_counts[b] += int(p_ok)
                            row['tamp_proactive_picks'] += int(p_ok)
                            current_idx = b
                            tamp_recheck_pick = bool(p_ok and proactive_pick_counts[b] < 2)
                        # Lift transfers exceed the local tracker's convergence basin.
                        # Refit globally from RGB-D before deciding whether to descend.
                        observed_poses[b] = None
                        scenes, robot, normals = observe_all(verify=True)
                        post_obs_cov = phase(geometries[b], targets[b][1], observed_poses[b], control)['coverage']
                        if action['mode'] == 'direct_pick_place' and post_obs_cov >= completion_thresholds[b]:
                            tamp_recheck_pick = False
                        elif current_idx is not None and post_obs_cov < completion_thresholds[b]:
                            p_cmds += approach_tamp_object(
                                env, observed_poses[b], targets[b][1], geometries[b], scenes[b]['bystanders'])
                        after_poses = env.poses()
                        bys_drift_mm = max(
                            (float(np.linalg.norm(after_poses[j, :3, 3] - before_poses[j, :3, 3]) * 1000)
                             for j in range(n_objects) if j != b), default=0.0)
                        row['bystander_disturbances_over_10mm'] += int(bys_drift_mm > 10.0)
                        # Ground truth is telemetry only; control uses post_obs_cov above.
                        gt_cov, _, _ = object_coverage(env, b, geometries[b], targets[b][1])
                        log_tamp_step(stream, row, total_step, b, geometries[b], observed_poses[b],
                                      targets[b][1], gt_cov, action, p_cmds, p_ok,
                                      observed_coverage=post_obs_cov,
                                      completion_threshold=completion_thresholds[b],
                                      bystander_drift_mm=bys_drift_mm)
                        tamp_last_active = b
                        continue
                    pickable_exhausted.add(b)
                    if action['mode'] == 'cycle_break_pick':
                        # A declined lift must still prove that push-parking is accessible.
                        from pointworld_dp3.tamp_planner import find_tamp_staging_pose
                        push_stage, _ = find_tamp_staging_pose(
                            b, observed_poses, geometries, targets, completed, pickable=False)
                        if push_stage is not None:
                            parking_target = push_stage
                            budgets[b] = max(budgets[b], attempts[b] + 12)
                            park_deadline = min(budgets[b], attempts[b] + 12)
                            moved_blockers.add(b)
                            row['tamp_cycle_breaks'] += 1
                            row['tamp_cycle_break_pushes'] += 1
                            row['namo_parks'] += 1
                            tamp_parking_action = dict(action, mode='cycle_break_push', staging_pose=push_stage)
                        broken_cycles.add(action['cycle_sig'])
                    active_init = parking_target if parking_target is not None else targets[b][1]
                    row['total_commands'] += approach_tamp_object(
                        env, observed_poses[b], active_init, geometries[b], scenes[b]['bystanders'])
                    scenes, robot, normals = observe_all(verify=True)

                idx = current_idx
                sc = scenes[idx]
                geom = geometries[idx]
                final_goal = targets[idx][1]
                active_goal = parking_target if parking_target is not None else final_goal
                obs_pose = observed_poses[idx]
                edge_stage = None
                if adaptive_layout and parking_target is None:
                    if idx not in edge_stages:
                        candidate = interior_alignment_pose(obs_pose, final_goal, geom, sc['bystanders'])
                        edge_stages[idx] = (candidate, attempts[idx] + 12) if candidate is not None else (None, 0)
                        row['edge_alignment_stages'] += candidate is not None
                    edge_stage, deadline = edge_stages[idx]
                    if edge_stage is not None:
                        if (attempts[idx] >= deadline or np.linalg.norm(obs_pose.xy - final_goal.xy) < .042
                                or abs(folded(obs_pose.yaw - final_goal.yaw, geom.symmetry)) < .23):
                            edge_stages[idx] = (None, 0)
                            edge_stage = None
                        else:
                            active_goal = edge_stage
                if blocker_recovery:
                    if (pose_anchor is None or np.linalg.norm(obs_pose.xy - pose_anchor.xy) >= .007
                            or abs(folded(obs_pose.yaw - pose_anchor.yaw, geom.symmetry)) >= .10):
                        pose_anchor = obs_pose
                        anchor_stall = 0
                    else:
                        anchor_stall += 1
                if stall_recovery and last_clearance_pose is not None:
                    travel = float(np.linalg.norm(obs_pose.xy - last_clearance_pose.xy))
                    turn = abs(folded(obs_pose.yaw - last_clearance_pose.yaw, geom.symmetry))
                    if travel < .004 and turn < .05:
                        rejected_contacts.add(escape_contact)
                    else:
                        rejected_contacts.clear()
                    last_clearance_pose = None
                if phase_a_transfer and last_micro_pose is not None:
                    moved = np.linalg.norm(obs_pose.xy - last_micro_pose.xy)
                    turned = abs(folded(obs_pose.yaw - last_micro_pose.yaw, geom.symmetry))
                    fine_micro_misses = min(3, fine_micro_misses + 1) if moved < .002 and turned < .035 else 0
                    last_micro_pose = None
                y_drop_prev = None
                if prev_active_pose is not None:
                    y_drop_prev = float(prev_active_pose.xy[1] - obs_pose.xy[1])
                    unmoved = (
                        np.linalg.norm(obs_pose.xy - prev_active_pose.xy) < .002
                        and abs(folded(obs_pose.yaw - prev_active_pose.yaw, geom.symmetry)) < .035
                    )
                    obj_stalled = obj_stalled + 1 if unmoved else 0
                else:
                    obj_stalled = 0
                prev_active_pose = obs_pose
                tip = env.tip_position().copy()
                if use_subgoal:
                    subgoal, final_leg, _ = compute_active_subgoal(obs_pose, active_goal, geom, sc['bystanders'],
                                                                  avoid_back_edge=unified_v28, keep_back_cap_relaxed=unified_v29)
                else:
                    subgoal, final_leg = active_goal, True
                if unified_v30:
                    subgoal = clamp_back_wall_subgoal(subgoal, obs_pose, final_goal, parking_target)
                is_final = final_leg and edge_stage is None
                if not is_final:
                    row['subgoal_steps'] += 1
                goal = subgoal
                planner.goal = goal
                info = phase(geom, goal, obs_pose, control)
                if unified_v26:
                    (obj_progress_anchor_cov, obj_progress_anchor_xy,
                     steps_since_cov_gain, macro_stall) = update_observed_progress(
                        info['coverage'], obs_pose.xy, obj_progress_anchor_cov,
                        obj_progress_anchor_xy, steps_since_cov_gain, macro_stall,
                    )
                front_floor, rear_limit, lateral = None, None, None
                if guarded_finish:
                    # Allow valid near-edge targets and inward recovery for an object already outside the margin.
                    target_front = float(final_goal.world(geom.polygon)[:, 1].min())
                    front_cap = max(-.294, min(-.226, target_front - .022))
                    footprint_xy = obs_pose.world(geom.polygon)
                    observed_front = float(footprint_xy[:, 1].min())
                    if observed_front < front_cap + .060:
                        front_floor = front_cap if unified_v24 else min(front_cap, observed_front - .004)
                    if obs_pose.xy[1] > .065 or final_goal.xy[1] >= .085:
                        # Limit overshoot into the low-dexterity rear while preserving reachable goals.
                        rear_limit = max(.126, float(final_goal.xy[1]) + .016)
                        if not unified_v24:
                            rear_limit = max(rear_limit, float(obs_pose.xy[1]) + .004)
                    if unified_v30 and parking_target is None:
                        # Legacy controllers use center y; v30 uses the entire observed footprint.
                        goal_footprint = final_goal.world(geom.polygon)
                        rear_limit = back_wall_rear_limit(
                            max(.195, float(goal_footprint[:, 1].max()) + .018),
                            footprint_xy, goal_footprint, float(obs_pose.xy[1]), float(final_goal.xy[1]),
                            parking_target,
                        )
                    if adaptive_layout:
                        xmin, xmax = float(footprint_xy[:, 0].min()), float(footprint_xy[:, 0].max())
                        if xmin < -.170 or xmax > .170:
                            lateral = (-.238, .238) if unified_v24 else (min(-.238, xmin - .004), max(.238, xmax + .004))

                # Keep coarse brisk pushing through intermediate waypoints; engage fine precision only on final_goal!
                if not final_leg or parking_target is not None:
                    info['fine'] = False
                    info['fine_step'] = float(control.fine_limit(0.0))
                    info['commands'] = 6
                if (front_floor is not None and observed_front < front_cap + .021
                        and final_goal.xy[1] > obs_pose.xy[1] + .020):
                    info['commands'] = min(info['commands'], 3)
                commands = info['commands']
                memory.update(tip, obs_pose, info['coverage'], info['yaw_error'])
                active_pts = sc['points'][sc['object_mask']]
                sample = make_sample(geom, goal, obs_pose, tip, active_pts, info, memory, feature_rng,
                                     bystanders=sc['bystanders'] if unified_v27 else None,
                                     include_bystander_sectors=unified_v27)

                # Layer 3 Unified Contact-Aware Escaper (Limit Surface + Concave Hooking + 2-Step Pivot-then-Pull):
                #   - Proactive: back-edge deadzone (y >= 0.095 needing -y pull) -> 1-2 chunks out to y <= 0.075, then hand back to DP3+
                #   - Reactive: severe freeze (obj_stalled >= 5) or fine plateau (no_best_gain >= 6) or rotation stall (no_se2_prog >= 5)
                if escape_cooldown > 0:
                    escape_cooldown -= 1
                if pinch_cooldown > 0:
                    pinch_cooldown -= 1
                for k_b in list(banned_esc_tags):
                    banned_esc_tags[k_b] -= 1
                    if banned_esc_tags[k_b] <= 0:
                        del banned_esc_tags[k_b]
                if deadlock_queue and escape_mode == 'back_edge_escape' and float(obs_pose.xy[1]) <= .075:
                    deadlock_queue = []
                    escape_mode = None
                if not deadlock_queue and last_esc_tag is not None and last_esc_pose is not None:
                    moved_xy = float(np.linalg.norm(obs_pose.xy - last_esc_pose.xy))
                    moved_y = float(last_esc_pose.xy[1] - obs_pose.xy[1])
                    moved_ang = abs(folded(obs_pose.yaw - last_esc_pose.yaw, geom.symmetry))
                    if moved_xy < .008 and moved_ang < .14 and moved_y < .008:
                        banned_esc_tags[last_esc_tag] = 5
                    last_esc_tag = None
                    last_esc_pose = None
                obs_y = float(obs_pose.xy[1])
                goal_y = float((active_goal if unified_v28 and parking_target is not None else final_goal).xy[1])
                back_edge = obs_y >= .092 and goal_y < obs_y - (.025 if phase_a_transfer else .010)
                if phase_a_transfer:
                    back_edge |= obs_y >= .115 and goal_y < obs_y - .012
                goal_distance = float(np.linalg.norm(obs_pose.xy - final_goal.xy))
                near_rear_goal = (rear_goal_recovery and parking_target is None
                                  and goal_y >= .083 and goal_distance < .028)
                if near_rear_goal:
                    back_edge = False
                    if escape_mode == 'back_edge_escape':
                        deadlock_queue.clear()
                        escape_mode = None
                if use_subgoal and (parking_target is None or unified_v28) and back_edge:
                    if y_drop_prev is not None and y_drop_prev < .008:
                        no_y_escape += 1
                    else:
                        no_y_escape = 0
                else:
                    no_y_escape = 0
                if is_final and parking_target is None:
                    if info['coverage'] > best_cov_obj + .005:
                        best_cov_obj = info['coverage']
                        no_best_gain = 0
                    elif info['coverage'] >= .78:
                        no_best_gain += 1
                    else:
                        no_best_gain = 0
                    no_se2_prog = 0
                else:
                    no_best_gain = 0
                    d_fin = float(np.linalg.norm(obs_pose.xy - active_goal.xy))
                    y_fin = abs(folded(obs_pose.yaw - active_goal.yaw, geom.symmetry))
                    if d_fin < best_se2_dist - .008 or y_fin < best_se2_yaw - .12:
                        best_se2_dist = min(best_se2_dist, d_fin)
                        best_se2_yaw = min(best_se2_yaw, y_fin)
                        no_se2_prog = 0
                    else:
                        no_se2_prog += 1
                if unified_v26:
                    no_best_gain = steps_since_cov_gain
                used_micro = False
                deadlock_failed = False
                pinch_done = False
                recovery_mode = None
                terminal_torque_plan = False
                wrist_restore = None
                if (unified_v27 and (corner_reset_pull_allowed(
                        geom.shape, info['coverage'], macro_stall, steps_since_cov_gain, is_final,
                        obs_pose.xy, parking_target, pinch_cooldown, pinch_counts[idx],
                        unified_v33=unified_v33, unified_v34=unified_v34) if unified_v30 else (
                        is_final and parking_target is None and pinch_cooldown == 0
                        and (not unified_v29 or geom.shape not in PINCHABLE_SHAPES)
                        and ((.70 <= info['coverage'] < .91 and (macro_stall >= 12 or steps_since_cov_gain >= 14)
                              and (obs_y >= .095 or (abs(float(obs_pose.xy[0])) >= .145 and obs_y >= .060)))
                             if unified_v28 else (.72 <= info['coverage'] < .91 and macro_stall >= 12
                                                  and (obs_y >= .09 or abs(float(obs_pose.xy[0])) >= .14)))
                        and pinch_counts[idx] < 3))):
                    before_poses = env.poses().copy()
                    if unified_v31:
                        corner_dests = (
                            np.array([float(obs_pose.xy[0]) * .72, min(obs_y - .055, .055)]),
                            np.array([float(obs_pose.xy[0]) * .55, min(obs_y - .070, .030)]),
                        )
                        if unified_v34:
                            corner_dests += (np.array([float(obs_pose.xy[0]), min(obs_y - .060, .055)]),)
                        for corner_dest in corner_dests:
                            p_cmds, p_ok = execute_tilted_back_edge_pull(
                                env, obs_pose, corner_dest, geom, bystanders=sc['bystanders'],
                                wide_reach=True, corner_inward_offset=True, corner_angle_fallback=True,
                                robust_ik_seed=unified_v33 or unified_v34)
                            if p_ok or p_cmds > 0:
                                break
                    else:
                        pinch_counts[idx] += 1
                        p_cmds, p_ok = execute_tilted_back_edge_pull(
                            env, obs_pose, np.array([float(obs_pose.xy[0]) * .78, min(obs_y - .05, .065)]),
                            geom, bystanders=sc['bystanders'], short_stroke=False, wide_reach=True,
                            corner_inward_offset=unified_v29,
                        )
                    if unified_v35 and p_cmds > 0:
                        observed_poses[idx] = None
                    wrist_commands = 0
                    if not unified_v31 or p_cmds > 0:
                        if unified_v31:
                            pinch_counts[idx] += 1
                        wrist_commands, wrist_restore = restore_pusher_wrist(env, allow_joint_fallback=True)
                        row['wrist_restores'] += 1
                        row['wrist_restore_failures'] += not wrist_restore
                    edge_stages.pop(idx, None)
                    pinch_cooldown = 4 if unified_v31 and p_cmds == 0 else 5
                    if p_cmds or wrist_commands:
                        deadlock_queue.clear()
                        escape_mode = None
                        executed, used_micro, repositioned, shield_diags = p_cmds + wrist_commands, True, False, None
                        pinch_done = True
                        recovery_mode = 'corner_reset_pull'
                        if unified_v28:
                            steps_since_cov_gain = 0
                            macro_stall = 0
                if (not pinch_done and rear_micro_pull and is_final and parking_target is None and not deadlock_queue
                        and pinch_cooldown == 0 and short_pull_counts[idx] < 2
                        and ((short_rear_pull_allowed(obs_y, float(footprint_xy[:, 1].max()), goal_y,
                                                       info['coverage'], macro_stall, anchor_stall)) if unified_v28 else (
                            (no_best_gain >= 3 or anchor_stall >= 6 or (unified_v26 and macro_stall >= 6))
                        and ((.65 <= info['coverage'] < .925 and obs_y - goal_y > .006
                              and footprint_xy[:, 1].max() > .105) if unified_v26 else (
                            .70 <= info['coverage'] < .925 and info['yaw_error'] < .40
                            and .008 < obs_y - goal_y < .046 and abs(obs_pose.xy[0] - final_goal.xy[0]) < .025
                            and footprint_xy[:, 1].max() > .115))))):
                    before_poses = env.poses().copy()
                    short_pull_counts[idx] += 1
                    row['short_pull_attempts'] += 1
                    p_cmds, p_ok = execute_tilted_back_edge_pull(env, obs_pose, final_goal.xy, geom,
                                                                 bystanders=sc['bystanders'], short_stroke=True,
                                                                 wide_reach=unified_v26)
                    pinch_cooldown = 5
                    if p_cmds:
                        if unified_v35:
                            observed_poses[idx] = None
                        wrist_commands, wrist_restore = restore_pusher_wrist(env, allow_joint_fallback=unified_v26)
                        row['wrist_restores'] += 1
                        row['wrist_restore_failures'] += not wrist_restore
                        row['short_pulls'] += int(p_ok)
                        executed, used_micro, repositioned, shield_diags = p_cmds + wrist_commands, True, False, None
                        pinch_done = True
                        recovery_mode = 'short_rear_pull'
                # Layer 3b: Real-Physics Franka Top-Down Pinch-Pull Rescue (bystander-clear verified!)
                # v26 also catches front-edge and pocket stalls despite RGB-D jitter.
                if (not pinch_done and use_subgoal and (full_random or unified_v24)
                        and (parking_target is None or unified_v28) and not deadlock_queue
                        and pinch_counts[idx] < ((4 if geom.shape in PINCHABLE_SHAPES else 3)
                                                 if unified_v31 else (3 if unified_v26 else 2))
                        and pinch_cooldown == 0):
                    rescue_goal = active_goal if unified_v28 and parking_target is not None else final_goal
                    yaw_rem = abs(folded(rescue_goal.yaw - obs_pose.yaw, geom.symmetry))
                    need_p_back = (no_y_escape >= 2) or (
                        unified_v26 and obs_y >= .115 and goal_y < obs_y - .010 and macro_stall >= 5)
                    if unified_v28:
                        need_p_back = obs_y >= .115 and goal_y < obs_y - .015 and (no_y_escape >= 2 or macro_stall >= 5)
                    if unified_v29:
                        need_p_back = (no_y_escape >= 2) or (obs_y >= .110 and goal_y < obs_y - .012 and macro_stall >= 5)
                    need_p_front = unified_v26 and obs_y <= -.215 and goal_y > obs_y + .015 and macro_stall >= 6
                    need_p_rot = ((obj_stalled >= 5 or no_se2_prog >= 5 or (unified_v26 and macro_stall >= 7))
                                  and yaw_rem >= (.55 if unified_v26 else .60))
                    need_p_pocket = pinch_pocket_needed(
                        geom.shape, info['coverage'], macro_stall, swept_veto_streak, reposition_streak,
                        is_final, no_se2_prog, parking_target, unified_v26=unified_v26,
                        unified_v27=unified_v27, unified_v28=unified_v28, unified_v29=unified_v29,
                        unified_v31=unified_v31, unified_v33=unified_v33, unified_v34=unified_v34)
                    if parking_target is not None and unified_v28:
                        need_p_front = need_p_rot = False
                    lift_over_bystanders = need_p_front or need_p_pocket
                    if need_p_back or need_p_front or need_p_rot or need_p_pocket:
                        if lift_over_bystanders:
                            cand_dests = build_lift_destinations(rescue_goal.xy, subgoal.xy, unified_v31=unified_v31)
                        elif need_p_back:
                            cand_dests = build_back_destinations(
                                obs_pose.xy, rescue_goal.xy, geom.shape, unified_v34=unified_v34)
                        else:
                            cand_dests = build_rot_destinations(
                                obs_pose.xy, rescue_goal.xy, subgoal.xy, geom.shape, unified_v33=unified_v33 or unified_v34)
                        if unified_v27 and (lift_over_bystanders or need_p_back):
                            park = find_temporary_parking_pose(idx, observed_poses, geometries, targets,
                                                               prefer_interior=unified_v28)
                            if park is not None and should_append_park_dest(
                                    park.xy, obs_pose.xy, rescue_goal.xy, need_p_back, parking_target,
                                    unified_v32=unified_v32):
                                cand_dests.append(park.xy)
                        before_poses = env.poses().copy()
                        all_back_first = (unified_v34 and need_p_back and not lift_over_bystanders
                                          and geom.shape in PINCHABLE_SHAPES)
                        # The v34 helper owns the full destination search; share the
                        # existing wrist restoration and fresh-perception handling below.
                        for d_xy in (cand_dests[:1] if all_back_first else cand_dests):
                            if need_p_back and not lift_over_bystanders:
                                if all_back_first:
                                    p_cmds, p_ok = run_back_rescue_candidates(
                                        cand_dests,
                                        lambda dest, tamp_high_carry=locals().get('unified_v36', False): execute_top_down_pinch_pull(
                                            env, obs_pose, dest, rescue_goal.yaw, geom,
                                            bystanders=sc['bystanders'], high_lift=True,
                                            exact_dest_clearance=unified_v31, enforce_joint_limits=unified_v32,
                                            prefer_rotation_headroom=unified_v33 or unified_v34, tamp_pick_place=unified_v35,
                                            tamp_high_carry=tamp_high_carry),
                                        lambda dest: execute_tilted_back_edge_pull(
                                            env, obs_pose, dest, geom, bystanders=sc['bystanders'],
                                            wide_reach=True, corner_inward_offset=True,
                                            corner_angle_fallback=True, robust_ik_seed=True),
                                        geom.shape, unified_v34=True)
                                elif unified_v30:
                                    p_cmds, p_ok = execute_back_rescue_v30(
                                        env, obs_pose, d_xy, rescue_goal.yaw, geom, sc['bystanders'],
                                        unified_v31=unified_v31, unified_v32=unified_v32, unified_v33=unified_v33, unified_v34=unified_v34, unified_v35=unified_v35,
                                        unified_v36=locals().get('unified_v36', False))
                                else:
                                    p_cmds, p_ok = execute_tilted_back_edge_pull(
                                        env, obs_pose, d_xy, geom, bystanders=sc['bystanders'],
                                        wide_reach=unified_v26,
                                        corner_inward_offset=unified_v29,
                                        corner_angle_fallback=unified_v31,
                                    )
                                    if not p_ok and (not phase_a_transfer or p_cmds == 0):
                                        p_cmds, p_ok = execute_top_down_pinch_pull(
                                            env, obs_pose, d_xy, rescue_goal.yaw, geom, bystanders=sc['bystanders'],
                                            high_lift=unified_v26,
                                            enforce_joint_limits=unified_v32, tamp_pick_place=unified_v35,
                                            tamp_high_carry=locals().get('unified_v36', False),
                                        )
                            else:
                                p_cmds, p_ok = execute_top_down_pinch_pull(
                                    env, obs_pose, d_xy, rescue_goal.yaw, geom, bystanders=sc['bystanders'],
                                    high_lift=unified_v26,
                                    exact_dest_clearance=unified_v31,
                                    enforce_joint_limits=unified_v32,
                                    prefer_rotation_headroom=unified_v33 or unified_v34,
                                    tamp_pick_place=unified_v35,
                                    tamp_high_carry=locals().get('unified_v36', False),
                                )
                            if resilient_recovery and p_cmds:
                                wrist_commands, wrist_restore = restore_pusher_wrist(env, allow_joint_fallback=unified_v26)
                                row['wrist_restores'] += 1
                                row['wrist_restore_failures'] += not wrist_restore
                                p_cmds += wrist_commands
                            if unified_v35 and (p_ok or p_cmds > 0):
                                # Also invalidate partial pulls that defer observation to the next turn.
                                observed_poses[idx] = None
                            if phase_a_transfer and p_cmds and not p_ok:
                                # Discard stale RGB-D after a partially executed pull.
                                pinch_done = True
                                pinch_cooldown = 4
                                executed, used_micro, repositioned, shield_diags = p_cmds, True, False, None
                                break
                            if p_ok:
                                pinch_done = True
                                pinch_counts[idx] += 1
                                row['pinch_rescues'] += 1
                                pinch_cooldown = 4
                                obj_stalled = 0
                                no_best_gain = 0
                                no_se2_prog = 0
                                no_y_escape = 0
                                if unified_v32:
                                    macro_stall = 0
                                    steps_since_cov_gain = 0
                                    anchor_stall = 0
                                    reposition_streak = 0
                                memory.stagnant = 0
                                scenes_a, _, _ = observe_all(verify=unified_v25 and bool(finish_recheck_objects))
                                sub_a, _, _ = compute_active_subgoal(
                                    observed_poses[idx], active_goal if unified_v28 else final_goal, geom, scenes_a[idx]['bystanders'],
                                    avoid_back_edge=unified_v28, keep_back_cap_relaxed=unified_v29,
                                )
                                if unified_v30:
                                    sub_a = clamp_back_wall_subgoal(sub_a, observed_poses[idx], final_goal, parking_target)
                                app_a = find_safe_approach_xy(
                                    env, observed_poses[idx], sub_a, geom, scenes_a[idx]['bystanders'],
                                )
                                executed = p_cmds + safe_transit_and_descend(env, app_a, descend=True)
                                used_micro = True
                                repositioned = False
                                shield_diags = None
                                break
                if not pinch_done:
                    proactive_back = (use_subgoal and (parking_target is None or unified_v28) and not deadlock_queue
                                      and escape_cooldown == 0 and no_y_escape >= 2)
                    fine_plateau = (is_final and parking_target is None and info['coverage'] >= .78
                                    and (no_best_gain >= 4 or obj_stalled >= 4))
                    if phase_a_transfer:
                        fine_plateau = (is_final and parking_target is None and .80 <= info['coverage'] < .945
                                        and escape_cooldown == 0 and (no_best_gain >= 3 or obj_stalled >= 3))
                    torque_reserve = (terminal_alignment and idx in finishing_reserves and not deadlock_queue
                                      and is_final and parking_target is None and escape_cooldown <= 1
                                      and .80 <= info['coverage'] < .945
                                      and float(np.linalg.norm(obs_pose.xy - final_goal.xy)) < .022
                                      and .12 <= info['yaw_error'] < .45)
                    if (resilient_recovery and fine_plateau and (geom.shape == 'rectangle' or near_rear_goal)
                            and abs(folded(obs_pose.yaw - final_goal.yaw, geom.symmetry)) >= .12):
                        torque_reserve = True
                    fine_plateau |= torque_reserve
                    reactive_stuck = (
                        not deadlock_queue
                        and (
                            obj_stalled >= 5
                            or fine_plateau
                            or ((not is_final or parking_target is not None) and no_se2_prog >= 5)
                        )
                    )
                    repeated_stall = stall_recovery and (reposition_streak >= 2 or obj_stalled >= 7
                                                         or (not is_final and no_se2_prog >= 9)
                                                         or (blocker_recovery and not is_final and anchor_stall >= 6))
                    if proactive_back or reactive_stuck or (repeated_stall and not deadlock_queue):
                        req_mode = 'back_edge_escape' if proactive_back else 'deadlock'
                        dq_goal = final_goal if (is_final and parking_target is None) else goal
                        q_pts, esc_tag = None, None
                        if repeated_stall and not fine_plateau and not proactive_back and finger_footprint is not None:
                            q_pts, contact_key = plan_clearance_escape(
                                tip, obs_pose, dq_goal, planner, env, geom, sc['bystanders'], finger_footprint,
                                rejected_contacts=rejected_contacts,
                            )
                            if q_pts is not None:
                                escape_contact, esc_tag = contact_key, 'clearance_escape'
                        if not proactive_back and fine_plateau:
                            micro_options = {
                                'target_cov_bonus': .94,
                                'stroke_boost': .002 * fine_micro_misses,
                                'short_fine_micro': True,
                                'finger_footprint': finger_footprint,
                            } if phase_a_transfer else {}
                            q_fine = None
                            if torque_reserve:
                                q_fine = plan_deadlock_push_queue(
                                    tip, obs_pose, final_goal, planner, env, geom, bystanders=sc['bystanders'],
                                    terminal_alignment=True, compact_terminal=compact_terminal, **micro_options,
                                )
                                if q_fine is not None:
                                    row['terminal_alignment_plans'] += 1
                                    terminal_torque_plan = True
                            if q_fine is None:
                                q_fine = plan_deadlock_push_queue(
                                    tip, obs_pose, final_goal, planner, env, geom, bystanders=sc['bystanders'],
                                    **micro_options,
                                )
                            if q_fine is not None and len(q_fine):
                                q_pts, esc_tag = q_fine, 'fine_micro'
                        if q_pts is None:
                            q_pts, esc_tag = plan_contact_escape_queue(
                                tip, obs_pose, dq_goal, final_goal, planner, env, geom,
                                bystanders=sc['bystanders'], mode=req_mode, exclude_tags=banned_esc_tags.keys(),
                            )
                        if q_pts is not None and len(q_pts):
                            deadlock_queue = list(q_pts)
                            escape_mode = req_mode
                            escape_cooldown = 3 if proactive_back else 2
                            if phase_a_transfer and esc_tag == 'fine_micro':
                                escape_mode = 'fine_micro'
                                escape_cooldown = 2 if torque_reserve else 3
                            if esc_tag == 'clearance_escape':
                                escape_mode = esc_tag
                                escape_cooldown = 3
                            last_esc_tag = esc_tag
                            last_esc_pose = obs_pose
                            obj_stalled = 0
                            no_best_gain = 0
                            no_se2_prog = 0
                            no_y_escape = 0
                            if esc_tag in ('oblique', 'hook', 'pivot2'):
                                row[f'escape_{esc_tag}'] += 1
                        elif reactive_stuck:
                            deadlock_failed = True

                    chosen_path = None
                    relaxed_swept = False
                    chosen_k = -1
                    shield_diags = None
                    if deadlock_queue:
                        footprint_micro = phase_a_transfer and escape_mode in ('fine_micro', 'clearance_escape')
                        check_4a = shield is not None and bystander_near_active(active_pts, sc['bystanders'], shield.trigger_radius)
                        prefix = len(deadlock_queue) if footprint_micro and not check_4a else commands
                        if stall_recovery and footprint_micro and check_4a:
                            # Match the shield's maximum evaluated prefix exactly.
                            prefix = min(10, len(deadlock_queue))
                        take = deadlock_queue[:prefix]
                        pad = [take[-1]] * (prefix - len(take))
                        dq_path = np.vstack([tip.astype(np.float32), np.asarray(take + pad, np.float32)])
                        dq_safe = workspace_path_safe(dq_path, front_floor, rear_limit, lateral, obs_pose, geom, final_goal)
                        if footprint_micro:
                            margin = float(np.linalg.norm(finger_footprint, axis=1).max()) + .004
                            dq_safe = dq_safe and not (geometric_bystander_collision(dq_path[None], sc['bystanders'], prefix, margin=margin)[0]
                                           or swept_object_bystander_collision(dq_path[None], obs_pose, geom,
                                                                                sc['bystanders'], prefix)[0])
                        if dq_safe and check_4a:
                            q_before, v_before = shield.queries, shield.vetoes
                            vetoed, risk_arr, shield_diags = shield.evaluate(
                                dq_path[None], tip, prefix, sc, robot, normals, base,
                            )
                            row['shield4a_queries'] += shield.queries - q_before
                            row['shield4a_vetoes'] += shield.vetoes - v_before
                            if vetoed[0] and risk_arr[0] >= shield.hard_bystander_diff_m:
                                dq_safe = False
                        if dq_safe:
                            recovery_mode = escape_mode
                            deadlock_queue = deadlock_queue[prefix:]
                            if not deadlock_queue:
                                escape_mode = None
                                if recovery_mode == 'fine_micro':
                                    last_micro_pose = obs_pose
                                elif recovery_mode == 'clearance_escape':
                                    last_clearance_pose = obs_pose
                            commands = prefix
                            chosen_path = dq_path
                            chosen_k = -2
                            used_micro = True
                            row['micro_recoveries'] += 1
                        else:
                            if escape_mode == 'clearance_escape':
                                rejected_contacts.add(escape_contact)
                            deadlock_queue = []
                            escape_mode = None

                    if chosen_path is None:
                        # Layer 1 + Layer 2b: DP3+ proposals + Pre-emptive Viability Barrier (anti-back-edge overshoot!)
                        active_student = select_active_student(
                            student, triangle_student, edge_student, geom, obs_pose, final_goal, full_random,
                            bystander_student=bystander_student if unified_v27 else None,
                            near_bystander=unified_v27 and float(sample['state'][32:40].min()) < .80,
                            unified_v28=unified_v28, sample=sample, n_objects=n_objects,
                            swept_veto_streak=swept_veto_streak,
                        )
                        paths, order = active_student.propose(sample, tip, obs_pose, info, planner, generator)
                        if use_subgoal and parking_target is None:
                            order, vb_n = viability_barrier_filter(paths, order, obs_pose, final_goal, geom, commands)
                            row['viability_vetoes'] += int(vb_n)
                        landing_bad = mppi.landing_collision(paths, obs_pose, geom.distance)
                        geo_bad = geometric_bystander_collision(paths, sc['bystanders'], commands)
                        swept_bad = swept_object_bystander_collision(paths, obs_pose, geom, sc['bystanders'], commands)
                        row['geo_vetoes'] += int(geo_bad.sum())
                        row['swept_vetoes'] += int(swept_bad.sum())

                        # Collect diverse geometrically-safe & IK-feasible candidates across ALL samples
                        safe_candidates = []
                        for index in order:
                            if landing_bad[index] or geo_bad[index] or swept_bad[index]:
                                continue
                            if (workspace_path_safe(paths[index, :commands + 1], front_floor, rear_limit, lateral,
                                                    obs_pose, geom, final_goal)
                                    and env.path_costs(paths[index:index + 1, :commands + 1])[0] < 500.):
                                cand_end = paths[index, commands]
                                if not safe_candidates or min(
                                    float(np.linalg.norm(cand_end - paths[c_i, commands])) for c_i in safe_candidates
                                ) >= .006 or len(safe_candidates) < 2:
                                    safe_candidates.append(int(index))
                                if len(safe_candidates) >= 6:
                                    break
                        clean_candidates = bool(safe_candidates)
                        relaxed_swept = False
                        relaxed_clearance = relaxed_swept_clearance(
                            shield, reposition_streak, unified_v25=unified_v25, unified_v33=unified_v33)
                        if not safe_candidates and relaxed_clearance is not None:
                            swept_relaxed = swept_object_bystander_collision(
                                paths, obs_pose, geom, sc['bystanders'], commands, clearance=relaxed_clearance,
                            )
                            for index in order:
                                if landing_bad[index] or geo_bad[index] or swept_relaxed[index]:
                                    continue
                                if (workspace_path_safe(paths[index, :commands + 1], front_floor, rear_limit, lateral,
                                                        obs_pose, geom, final_goal)
                                        and env.path_costs(paths[index:index + 1, :commands + 1])[0] < 500.):
                                    safe_candidates.append(int(index))
                                    if len(safe_candidates) >= 4:
                                        break
                            relaxed_swept = bool(safe_candidates)
                        elif not safe_candidates and not unified_v24:
                            for index in order:
                                if landing_bad[index] or geo_bad[index] or (repeated_stall and swept_bad[index]):
                                    continue
                                if (workspace_path_safe(paths[index, :commands + 1], front_floor, rear_limit, lateral, obs_pose, geom)
                                        and env.path_costs(paths[index:index + 1, :commands + 1])[0] < 500.):
                                    safe_candidates.append(int(index))
                                    if len(safe_candidates) >= 6:
                                        break

                        if memory.stagnant >= 3 and len(safe_candidates) > 1:
                            moving = [c_i for c_i in safe_candidates if float(np.linalg.norm(paths[c_i, commands] - tip)) >= .0045]
                            if moving:
                                safe_candidates = moving + [c_i for c_i in safe_candidates if c_i not in moving]
                        if phase_a_transfer and is_final and parking_target is None and .80 <= info['coverage'] < .945:
                            moving = [c_i for c_i in safe_candidates if np.linalg.norm(paths[c_i, commands] - tip) >= .0035]
                            if moving:
                                safe_candidates = moving
                            else:
                                no_best_gain += 1
                        cand_paths = paths[safe_candidates] if safe_candidates else np.zeros((0, paths.shape[1], 3), np.float32)

                        if len(cand_paths):
                            if shield is not None and (
                                relaxed_swept or bystander_near_active(active_pts, sc['bystanders'], shield.trigger_radius)
                            ):
                                q_before, v_before = shield.queries, shield.vetoes
                                vetoed, risk_arr, shield_diags = shield.evaluate(
                                    cand_paths, tip, commands, sc, robot, normals, base,
                                )
                                row['shield4a_queries'] += shield.queries - q_before
                                row['shield4a_vetoes'] += shield.vetoes - v_before
                                for k_i in range(len(cand_paths)):
                                    if not vetoed[k_i]:
                                        chosen_path = cand_paths[k_i]
                                        chosen_k = k_i
                                        break
                                if chosen_path is None and not relaxed_swept:
                                    best_k = int(np.argmin(risk_arr))
                                    if risk_arr[best_k] < shield.hard_bystander_diff_m:
                                        chosen_path = cand_paths[best_k]
                                        chosen_k = best_k
                                        row['shield4a_soft_fallbacks'] += 1
                            else:
                                chosen_path = cand_paths[0]
                                chosen_k = 0

                        if unified_v28 and swept_bad.sum() >= max(1, len(order) // 2) and (
                                not clean_candidates or chosen_path is None):
                            swept_veto_streak += 1

                    # Reposition ONLY if shields/IK blocked everything, deadlock failed, or intermediate subgoal still stalled after DQ
                    need_repos = (
                        chosen_path is None
                        or (not repeated_stall and deadlock_failed)
                        or (not repeated_stall and (not is_final or parking_target is not None) and obj_stalled >= 6)
                    )
                    repositioned = False
                    if (rear_goal_recovery and need_repos and is_final and parking_target is None
                            and info['coverage'] >= .89 and goal_distance < .012 and idx not in endgame_reobserved):
                        # Remove gripper occlusion before a lateral move near a nearly aligned object.
                        before_poses = env.poses().copy()
                        executed, wrist_restore = restore_pusher_wrist(
                            env, force_transit=True, allow_joint_fallback=unified_v26,
                        )
                        endgame_reobserved.add(idx)
                        row['endgame_reobservations'] += 1
                        row['wrist_restores'] += 1
                        row['wrist_restore_failures'] += not wrist_restore
                        deadlock_queue.clear()
                        escape_mode = None
                        recovery_mode = 'endgame_reobserve'
                    elif need_repos:
                        repositioned = True
                        deadlock_queue = []
                        row['repositions'] += 1
                        approach = find_safe_approach_xy(env, obs_pose, goal, geom, sc['bystanders'], avoid_xy=tip)
                        before_poses = env.poses().copy()
                        executed = safe_transit_and_descend(env, approach, descend=True)
                        memory.stagnant = 0
                        if not stall_recovery:
                            obj_stalled = 0
                    else:
                        before_poses = env.poses().copy()
                        executed = 0
                        for step_i in range(1, commands + 1):
                            duration = .1
                            if (compact_terminal and recovery_mode == 'fine_micro'
                                    and min(chosen_path[step_i - 1, 2], chosen_path[step_i, 2]) >= .795):
                                distance = float(np.linalg.norm(chosen_path[step_i] - chosen_path[step_i - 1]))
                                duration = max(duration, distance / .28)
                            if not env.move_tip(chosen_path[step_i], duration):
                                break
                            executed += 1
                        env.settle()
                        if unified_v33:
                            if executed and not relaxed_swept and macro_stall == 0:
                                swept_veto_streak = 0
                        elif unified_v28 and executed and not relaxed_swept:
                            swept_veto_streak = 0
                        if phase_a_transfer and executed < commands and escape_mode in ('fine_micro', 'clearance_escape'):
                            deadlock_queue = []
                            escape_mode = None
                if unified_v28 and pinch_done and p_ok and executed:
                    swept_veto_streak = 0
                if resilient_recovery:
                    zero_command_streak = 0 if executed else zero_command_streak + 1
                    row['zero_command_steps'] += not executed
                    if zero_command_streak in ((2, 4, 7, 12) if unified_v26 else (2, 6)) and wrist_restore is None:
                        wrist_commands, wrist_restore = restore_pusher_wrist(
                            env, force_transit=True, allow_joint_fallback=unified_v26,
                        )
                        executed += wrist_commands
                        row['wrist_restores'] += 1
                        row['wrist_restore_failures'] += not wrist_restore
                        if wrist_restore:
                            deadlock_queue.clear()
                            escape_mode = None
                            memory.stagnant = 0
                            recovery_mode = 'wrist_restore'
                if stall_recovery:
                    reposition_streak = reposition_streak + 1 if repositioned else 0

                attempts[idx] += 1
                if unified_v35:
                    tamp_last_active = idx
                row['total_replans'] = total_step
                row['total_commands'] += executed
                # Simulator-state telemetry is independent of controller decisions.
                pre_action_bystanders = [before_poses[j, :3, 3] for j in range(n_objects) if j != idx]
                detail = dict(
                    observed_xy=obs_pose.xy.tolist(), observed_yaw=obs_pose.yaw,
                    subgoal_xy=goal.xy.tolist(), goal_xy=final_goal.xy.tolist(),
                    bystander_xy=[p.xy.tolist() for j,p in enumerate(observed_poses) if j != idx],
                    observed_coverage=float(info['coverage']), recovery_mode=recovery_mode,
                    reposition_streak=reposition_streak, object_stalled=obj_stalled,
                    anchor_stall=anchor_stall,
                    **(dict(swept_veto_streak=swept_veto_streak, park_deadline=park_deadline) if unified_v28 else {}),
                    **(dict(macro_stall=macro_stall, steps_since_cov_gain=steps_since_cov_gain,
                            obj_progress_anchor_cov=obj_progress_anchor_cov) if unified_v26 else {}),
                    terminal_torque_plan=terminal_torque_plan,
                ) if stall_recovery else {}
                if unified_v35:
                    tamp_step_action = tamp_parking_action if parking_target is not None else tamp_pending_action
                    detail.update(tamp_mode=tamp_step_action['mode'] if tamp_step_action else 'push',
                                  tamp_reason=tamp_step_action['reason'] if tamp_step_action else '',
                                  tamp_cycle_sig=tamp_step_action['cycle_sig'] if tamp_step_action else None)
                after_poses = env.poses()
                post_action_bystanders = [after_poses[j, :3, 3] for j in range(n_objects) if j != idx]
                cov_i, ok_i, _ = object_coverage(env, idx, geom, final_goal)
                bys_drift_mm = max(
                    (float(np.linalg.norm(after - before) * 1000)
                     for before, after in zip(pre_action_bystanders, post_action_bystanders)),
                    default=0.0,
                )
                if bys_drift_mm > 10.0:
                    row['bystander_disturbances_over_10mm'] += 1

                if resilient_recovery and wrist_restore is not None:
                    detail['wrist_restored'] = wrist_restore
                stream.write(json.dumps(dict(
                    step=total_step, active_object=idx, shape=geom.shape, executed=executed,
                    coverage=round(cov_i, 4), completed=ok_i, repositioned=repositioned,
                    used_micro=used_micro, is_subgoal=not is_final, is_park=parking_target is not None,
                    bystander_drift_mm=round(bys_drift_mm, 2),
                    shield_diags=shield_diags,
                    **detail,
                )) + '\n')
                stream.flush()
                print(f'MULTI{n_objects}_V3', seed, total_step, f'obj{idx}:{geom.shape}',
                      round(cov_i, 3), f'drift={round(bys_drift_mm, 1)}mm',
                      'REPOS' if repositioned else '', flush=True)

        covs, oks = [], []
        for i in range(n_objects):
            c, ok, _ = object_coverage(env, i, geometries[i], targets[i][1])
            covs.append(round(c, 4))
            oks.append(ok)
        row['per_object_coverage'] = covs
        row['objects_succeeded'] = int(sum(oks))
        row['all_success'] = bool(all(oks))
        if row['all_success']:
            row['status'] = 'success'
    except (RuntimeError, ValueError, AssertionError) as exc:
        row.update(all_success=False, status='error', error=str(exc))
    finally:
        env.close()
    row['wall_s'] = time.monotonic() - started
    return row


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--robotwin', type=Path, required=True)
    p.add_argument('--policy', type=str, required=True)
    p.add_argument('--triangle-policy', type=str, default=None)
    p.add_argument('--edge-policy', type=str, default=None)
    p.add_argument('--bystander-policy', type=str, default=None)
    p.add_argument('--controller-preset', choices=('unified_v24', 'unified_v25', 'unified_v26', 'unified_v27', 'unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36'), default=None)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--n-objects', type=int, choices=[2, 3], default=2)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--shapes', nargs='+', default=list(TRAIN_SHAPES))
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--shield-4a', action='store_true')
    p.add_argument('--use-subgoal', action='store_true')
    p.add_argument('--cross-table', action='store_true')
    p.add_argument('--full-random', action='store_true')
    p.add_argument('--phase-a-transfer', action='store_true')
    p.add_argument('--stall-recovery', action='store_true')
    p.add_argument('--blocker-recovery', action='store_true')
    p.add_argument('--finish-recovery', action='store_true')
    p.add_argument('--terminal-alignment', action='store_true')
    p.add_argument('--compact-terminal', action='store_true')
    p.add_argument('--resilient-recovery', action='store_true')
    p.add_argument('--rear-goal-recovery', action='store_true')
    p.add_argument('--guarded-finish', action='store_true')
    p.add_argument('--confirm-finish', action='store_true')
    p.add_argument('--unrestricted-layout', action='store_true')
    p.add_argument('--adaptive-layout', action='store_true')
    p.add_argument('--rear-micro-pull', action='store_true')
    p.add_argument('--checkpoint-4a', type=Path, default=Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt')
    p.add_argument('--delta-4a', type=Path, default=Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt')
    p.add_argument('--max-new', type=int, default=4)
    a = p.parse_args(argv)
    if a.controller_preset in ('unified_v24', 'unified_v25', 'unified_v26', 'unified_v27', 'unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36'):
        for option in ('use_subgoal', 'phase_a_transfer', 'stall_recovery', 'blocker_recovery', 'finish_recovery',
                       'terminal_alignment', 'compact_terminal', 'resilient_recovery', 'rear_goal_recovery',
                       'guarded_finish', 'adaptive_layout', 'rear_micro_pull'):
            setattr(a, option, True)
    else:
        if a.phase_a_transfer and not (a.full_random and a.use_subgoal and a.n_objects == 2):
            p.error('--phase-a-transfer requires two-object full-random subgoal evaluation')
        if a.stall_recovery and not a.phase_a_transfer:
            p.error('--stall-recovery requires --phase-a-transfer')
        if a.blocker_recovery and not a.stall_recovery:
            p.error('--blocker-recovery requires --stall-recovery')
        if a.finish_recovery and not a.blocker_recovery:
            p.error('--finish-recovery requires --blocker-recovery')
        if a.terminal_alignment and not a.finish_recovery:
            p.error('--terminal-alignment requires --finish-recovery')
        if a.compact_terminal and not a.terminal_alignment:
            p.error('--compact-terminal requires --terminal-alignment')
        if a.resilient_recovery and not a.compact_terminal:
            p.error('--resilient-recovery requires --compact-terminal')
        if a.rear_goal_recovery and not a.resilient_recovery:
            p.error('--rear-goal-recovery requires --resilient-recovery')
        if a.guarded_finish and not a.rear_goal_recovery:
            p.error('--guarded-finish requires --rear-goal-recovery')
        if a.confirm_finish and not a.guarded_finish:
            p.error('--confirm-finish requires --guarded-finish')
        if a.unrestricted_layout and not (a.full_random and a.n_objects == 2):
            p.error('--unrestricted-layout requires --full-random with two objects')
        if a.adaptive_layout and not (a.unrestricted_layout and a.guarded_finish and not a.confirm_finish):
            p.error('--adaptive-layout requires --unrestricted-layout and --guarded-finish without --confirm-finish')
        if a.rear_micro_pull and not a.adaptive_layout:
            p.error('--rear-micro-pull requires --adaptive-layout')
    return a


def main():
    a = parse_args()
    unified_v36 = a.controller_preset == 'unified_v36'
    unified_v35 = a.controller_preset in ('unified_v35', 'unified_v36')
    unified_v34 = a.controller_preset in ('unified_v34', 'unified_v35', 'unified_v36')
    unified_v33 = a.controller_preset == 'unified_v33'
    unified_v32 = a.controller_preset in ('unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v31 = a.controller_preset in ('unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v30 = a.controller_preset in ('unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v29 = a.controller_preset in ('unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v28 = a.controller_preset in ('unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v27 = a.controller_preset in ('unified_v27', 'unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v26 = a.controller_preset in ('unified_v26', 'unified_v27', 'unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v25 = a.controller_preset in ('unified_v25', 'unified_v26', 'unified_v27', 'unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    unified_v24 = a.controller_preset in ('unified_v24', 'unified_v25', 'unified_v26', 'unified_v27', 'unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36')
    max_replans_per_obj = 42 if a.full_random else (38 if unified_v24 else (36 if a.cross_table else 30))
    pin_renderer()
    from pointworld_robotwin.perception import GripperSurface
    from pointworld_robotwin_train.scale_collect import task_factory
    from pointworld_robotwin_train.shape_spectrum import register_shapes
    register_shapes()
    factory = task_factory(a.robotwin.resolve(), a.root.resolve() / 'assets', list(ORDER))
    gripper = GripperSurface(a.robotwin.resolve() / 'assets/embodiments/franka-panda/panda.urdf', points_per_link=95)
    finger_footprint = closed_panda_footprint(a.robotwin.resolve()) if a.phase_a_transfer else None
    student = Student(a.policy, samples=a.samples)
    triangle_student = Student(a.triangle_policy, samples=a.samples) if a.triangle_policy is not None else None
    edge_student = Student(a.edge_policy, samples=a.samples) if a.edge_policy is not None else None
    bystander_student = Student(a.bystander_policy, samples=a.samples) if a.bystander_policy is not None else None
    shield = PointWorldSafetyShield(a.checkpoint_4a, a.delta_4a, output=a.output) if a.shield_4a else None
    a.output.mkdir(parents=True, exist_ok=True)
    completed = 0
    for seed in a.seeds:
        trial = a.output / f'multi{a.n_objects}-{seed}' / 'trial.json'
        if trial.exists():
            continue
        if completed >= a.max_new:
            raise SystemExit(75)
        row = run_multi_object_episode(
            factory, a.robotwin.resolve(), gripper, student, shield, seed, a.shapes, a.n_objects, a.output,
            max_replans_per_obj=max_replans_per_obj,
            use_subgoal=a.use_subgoal, cross_table=a.cross_table, full_random=a.full_random,
            finger_footprint=finger_footprint,
            stall_recovery=a.stall_recovery,
            blocker_recovery=a.blocker_recovery,
            finish_recovery=a.finish_recovery,
            terminal_alignment=a.terminal_alignment,
            compact_terminal=a.compact_terminal,
            resilient_recovery=a.resilient_recovery,
            rear_goal_recovery=a.rear_goal_recovery,
            guarded_finish=a.guarded_finish,
            confirm_finish=a.confirm_finish,
            unrestricted_layout=a.unrestricted_layout,
            adaptive_layout=a.adaptive_layout,
            rear_micro_pull=a.rear_micro_pull,
            triangle_student=triangle_student,
            edge_student=edge_student,
            unified_v24=unified_v24,
            unified_v25=unified_v25,
            unified_v26=unified_v26,
            unified_v27=unified_v27,
            unified_v28=unified_v28,
            unified_v29=unified_v29,
            unified_v30=unified_v30,
            unified_v31=unified_v31,
            unified_v32=unified_v32,
            unified_v33=unified_v33,
            unified_v34=unified_v34,
            unified_v35=unified_v35,
            unified_v36=unified_v36,
            bystander_student=bystander_student,
        )
        atomic(trial, row)
        completed += 1
        print('MULTI_EPISODE', json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
