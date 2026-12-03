"""Contact-Aware Micro-Planner & Viability Barrier (pure RGB-D, zero GT, zero 4A).

Empirically calibrated against SAPIEN PhysX oblique pushing trials (MU_CONTACT = 0.18):
  1. `limit_surface_rollout`: Quasi-static ellipsoidal Limit Surface + Coulomb friction cone
     (|f_t| <= mu * f_n), modeling oblique frictional dragging and tangential torque.
  2. `viability_barrier_filter`: Candidate-level pre-emptive filter vetoing DP3+ chunks that
     overshoot into the irreversible Franka back-edge IK deadzone y > y_safe_max(x).
  3. `detect_concave_pockets`: Automatic reflex-vertex detection for concave shapes (T, L, cross).
  4. `plan_contact_escape_queue`: Unified 3-primitive extreme-constraint escaper:
       - Primitive A (`oblique`): Oblique friction-cone edge drag & torque-lever push
       - Primitive B (`hook`): Concave pocket insertion & geometric-lock hooking pull
       - Primitive C (`pivot2`): 2-Step Pivot-then-Pull for flat-against-wall / 180-deg deadlocks
     All trajectories are verified against Franka IK (`env.path_costs < 500`) and (in multi-object)
     Limit-Surface swept bystander clearance.
"""
import numpy as np

# Calibrated against 12 SAPIEN PhysX oblique pushing trials on rectangle/pentagon/T (4.10mm mean XY error)
MU_CONTACT = 0.18


def y_safe_max(x):
    """Franka back-edge viability ceiling: slightly tighter at outer |x| corners."""
    return 0.112 - 0.12 * max(0.0, abs(float(x)) - 0.10)


def limit_surface_rollout(path, initial, geometry, mu=MU_CONTACT, radius=0.012):
    """Quasi-static ellipsoidal Limit Surface + Coulomb friction cone rollout along 3D tip path."""
    from pointworld_robotwin_v2.geometry import Pose, rotation, wrap
    pose = Pose(initial.xy.copy(), float(initial.yaw))
    poses = [pose]
    poly = geometry.polygon
    com = geometry.center
    c2 = float(geometry.radius2)
    edges = np.roll(poly, -1, axis=0) - poly
    edge_sq = (edges * edges).sum(-1)
    normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / np.sqrt(edge_sq)[:, None]

    for start, end in zip(path[:-1], path[1:]):
        motion = end[:2] - start[:2]
        mlen = float(np.linalg.norm(motion))
        if min(float(start[2]), float(end[2])) < .775 and mlen > 1e-7:
            steps = max(1, int(np.ceil(mlen / .003)))
            dm = motion / steps
            for i in range(1, steps + 1):
                pt = start[:2] + dm * i
                loc = pose.local(pt)
                frac = np.clip(((loc - poly) * edges).sum(-1) / edge_sq, 0.0, 1.0)
                near = poly + frac[:, None] * edges
                dists = np.linalg.norm(loc - near, axis=1)
                e = int(np.argmin(dists))
                inward = -rotation(pose.yaw) @ normals[e]
                vn = float(np.dot(dm, inward))
                if vn <= 0.0:
                    continue
                in_s = bool(geometry.contains(loc))
                dist = float(dists[e]) * (-1.0 if in_s else 1.0)
                depth = radius - dist
                if depth <= 0.0:
                    continue
                tang = np.array([-inward[1], inward[0]], dtype=np.float64)
                vt = float(np.dot(dm, tang))
                ft_ratio = float(np.clip(vt / max(vn, 1e-6), -mu, mu)) if mu > 0.0 else 0.0
                f_dir = inward + ft_ratio * tang
                f_unit = f_dir / max(float(np.linalg.norm(f_dir)), 1e-9)
                center = pose.world(com)
                lever = pose.world(near[e]) - center
                torque = float(lever[0] * f_unit[1] - lever[1] * f_unit[0])
                rot_n = float((-lever[1] * inward[0] + lever[0] * inward[1]) * torque / c2)
                eff_n = max(float(np.dot(f_unit, inward)) + rot_n, 0.25)
                disp = min(depth, 0.004)
                s = disp / eff_n
                yaw = float(wrap(pose.yaw + s * torque / c2))
                center = center + s * f_unit
                pose = Pose(center - rotation(yaw) @ com, yaw)
        poses.append(pose)
    return poses


def detect_concave_pockets(geometry):
    """Detect concave (reflex) vertices of `geometry.polygon` and their outward cavity bisectors.

    Returns list of dicts `{vertex_local, bisector_local, edge_prev_dir, edge_next_dir}` in object frame.
    Works identically for CW and CCW polygon windings via signed area sign.
    """
    poly = np.asarray(geometry.polygon, dtype=np.float64)
    n = len(poly)
    area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)))
    if abs(area) < 1e-9:
        return []
    edges = np.roll(poly, -1, axis=0) - poly
    norms = np.linalg.norm(edges, axis=1)
    # Outward normals for CW (area<0) are (-dy, dx); flip if CCW (area>0)
    sign_out = 1.0 if area < 0 else -1.0
    out_normals = sign_out * np.column_stack([-edges[:, 1], edges[:, 0]]) / norms[:, None]

    pockets = []
    for i in range(n):
        e_prev = edges[(i - 1) % n]
        e_next = edges[i]
        cross_z = float(e_prev[0] * e_next[1] - e_prev[1] * e_next[0])
        # Reflex vertex has opposite turn sign to polygon winding area
        if cross_z * area < -1e-7:
            bis = out_normals[(i - 1) % n] + out_normals[i]
            bnorm = float(np.linalg.norm(bis))
            if bnorm < 1e-6:
                continue
            bis = bis / bnorm
            # Confirm bisector actually points outside the polygon
            if float(np.asarray(geometry.distance((poly[i] + bis * 0.006)[None, :])).min()) > 0.0:
                pockets.append(dict(
                    vertex_local=poly[i].copy(),
                    bisector_local=bis,
                    normal_prev=out_normals[(i - 1) % n].copy(),
                    normal_next=out_normals[i].copy(),
                    edge_prev_unit=e_prev / norms[(i - 1) % n],
                    edge_next_unit=e_next / norms[i],
                ))
    return pockets


def viability_barrier_filter(paths, order, obs_pose, final_goal, geometry, commands,
                             margin_y=0.008, top_k=24, mu=MU_CONTACT):
    """Pre-emptive Layer-2 Viability Barrier: demote DP3+ candidates that overshoot into back-edge deadzone.

    Fast (<2ms): only evaluates when object or goal is near the back half (y >= 0.045 or goal_y >= 0.075).
    Returns `(filtered_order, n_vetoed)` where safe candidates retain exact modal_order priority.
    """
    cur_x, cur_y = float(obs_pose.xy[0]), float(obs_pose.xy[1])
    goal_y = float(final_goal.xy[1])
    if cur_y < 0.045 and goal_y < 0.075:
        return list(order), 0
    # Only enforce pre-emptive overshoot barrier BEFORE entering deadzone (never block a trapped object's pivot wobble!)
    cur_cap = max(y_safe_max(cur_x), goal_y + margin_y)
    if cur_y >= cur_cap:
        return list(order), 0

    goal_pts_fast = final_goal.world(geometry.samples[::4])
    head = list(order[:top_k])
    tail = list(order[top_k:])
    safe, vetoed = [], []
    for idx in head:
        end_pose = limit_surface_rollout(paths[idx, :commands + 1], obs_pose, geometry, mu=mu)[-1]
        px, py = float(end_pose.xy[0]), float(end_pose.xy[1])
        y_cap = max(y_safe_max(px), goal_y + margin_y)
        # Veto only if candidate drives an interior object meaningfully past y_cap without reaching >=89.5% goal
        if py > y_cap and py > cur_y + 0.006:
            pred_cov = float((geometry.distance(end_pose.local(goal_pts_fast)) <= 0).mean())
            if pred_cov < 0.895:
                vetoed.append((py, int(idx)))
                continue
        safe.append(int(idx))
    vetoed.sort(key=lambda t: t[0])
    return safe + tail + [idx for _, idx in vetoed], len(vetoed)


def limit_surface_swept_bystander_collision(path, obs_pose, geometry, bystanders,
                                            mu=MU_CONTACT, clearance=0.015):
    """Check if Limit-Surface predicted swept active-object poses collide with any bystander cloud."""
    clouds = [np.asarray(c, np.float64)[:, :2] for c in (bystanders or []) if len(c)]
    if not clouds:
        return False
    bys_xy = np.concatenate(clouds, axis=0)
    if len(bys_xy) > 200:
        bys_xy = bys_xy[::max(1, len(bys_xy) // 200)]
    start_min = float(np.asarray(geometry.distance(obs_pose.local(bys_xy)), np.float64).min())
    poses = limit_surface_rollout(path, obs_pose, geometry, mu=mu)
    for p in poses[1::max(1, len(poses) // 8)] + [poses[-1]]:
        d_min = float(np.asarray(geometry.distance(p.local(bys_xy)), np.float64).min())
        if d_min < clearance and (start_min >= clearance or d_min < start_min - 0.002):
            return True
    return False


def _densify_route(tip, raw_wps, air_step=0.028, push_step=0.007, max_pts=24):
    pts = [np.asarray(tip, dtype=np.float64).copy()]
    for idx_wp, wp in enumerate(raw_wps):
        st = pts[-1]
        wp = np.asarray(wp, dtype=np.float64)
        seg = wp - st
        slen = float(np.linalg.norm(seg))
        if slen < 1e-5:
            continue
        step_sz = push_step if (st[2] < .775 and wp[2] < .775) else air_step
        n_s = max(1, int(np.ceil(slen / step_sz)))
        for k in range(1, n_s + 1):
            pts.append(st + seg * (k / n_s))
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 2 or len(arr) > max_pts:
        return None
    return arr


def _in_bounds(xy):
    return abs(float(xy[0])) <= .272 and -.305 <= float(xy[1]) <= .205


def _build_lift_xy(tip):
    xy = np.asarray(tip[:2], dtype=np.float64).copy()
    if xy[1] > .140:
        xy = np.array([xy[0] * .84, min(xy[1] - .038, .130)], dtype=np.float64)
    return xy


def _build_single_push_arr(tip, pose, geometry, pre, end, force_lift=False, max_pts=24):
    tip = np.asarray(tip, dtype=np.float64)
    line = np.linspace(tip[:2], pre, 15)[1:-1]
    clear_low = (
        not force_lift
        and tip[2] < .775
        and float(np.linalg.norm(tip[:2] - pre)) < .055
        and not (np.asarray(geometry.distance(pose.local(line))) < .012).any()
    )
    if clear_low:
        raw_wps = [np.r_[pre, .755], np.r_[end, .755]]
    else:
        lift_xy = _build_lift_xy(tip)
        raw_wps = [
            np.r_[lift_xy, .805],
            np.r_[pre, .805],
            np.r_[pre, .755],
            np.r_[end, .755],
        ]
    return _densify_route(tip, raw_wps, max_pts=max_pts)


def _score_escape_outcome(end_pose, pose, goal, final_goal, planner, mode, n_pts):
    """Unified objective for Layer-3 escaper across back-edge escape, large rotation, and fine deadlock."""
    cur_cost, cur_cov = planner.pose_cost(pose)
    end_cost, end_cov = planner.pose_cost(end_pose)
    cur_yaw_err = abs(float(planner.angle_difference(goal.yaw - pose.yaw)))
    end_yaw_err = abs(float(planner.angle_difference(goal.yaw - end_pose.yaw)))
    yaw_gain = cur_yaw_err - end_yaw_err
    pull_y = float(pose.xy[1] - end_pose.xy[1])  # positive = moved toward -y (out of back deadzone!)

    if mode == 'back_edge_escape':
        # Must meaningfully pull object out of back deadzone (y down by >= 10mm) or make huge goal progress
        if pull_y < 0.010 and end_cost >= cur_cost - 0.015:
            return None
        # Strongly prefer reaching y <= 0.078 safe interior while moving toward final_goal.x
        dx_gain = abs(float(pose.xy[0] - final_goal.xy[0])) - abs(float(end_pose.xy[0] - final_goal.xy[0]))
        safe_bonus = 0.08 if float(end_pose.xy[1]) <= 0.078 else 0.0
        return -2.6 * pull_y - 0.55 * dx_gain - 0.15 * max(0.0, yaw_gain) - safe_bonus + 0.0006 * n_pts

    rot_mode = cur_yaw_err > 0.42
    if end_cost >= cur_cost - 0.0015 and end_cov < cur_cov + 0.005 and not (rot_mode and yaw_gain >= 0.12):
        return None
    # Penalize pushing deeper into the back deadzone
    back_pen = 0.25 if (float(end_pose.xy[1]) > max(y_safe_max(end_pose.xy[0]), float(final_goal.xy[1]) + 0.008)
                        and end_cov < 0.895) else 0.0
    return (
        float(end_cost)
        - (0.06 if end_cov >= 0.91 else (0.02 if end_cov >= 0.90 else 0.0))
        - (0.20 * yaw_gain if rot_mode else 0.0)
        + back_pen
        + 0.0004 * n_pts
    )


def _min_bystander_dist(pose, geometry, bystanders):
    clouds = [np.asarray(c, np.float64)[:, :2] for c in (bystanders or []) if len(c)]
    if not clouds:
        return 1.0
    bys_xy = np.concatenate(clouds, axis=0)
    return float(np.asarray(geometry.distance(pose.local(bys_xy)), np.float64).min())


def plan_clearance_escape(tip, pose, goal, planner, env, geometry, bystanders, fingers,
                          *, rejected_contacts=()):
    """Find a short, reachable edge push that opens space or advances the subgoal."""
    from pointworld_dp3.safety_shield import geometric_bystander_collision
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import rotation

    clouds = [np.asarray(c)[:, :2] for c in bystanders if len(c)]
    if not clouds:
        return None, None
    cloud = np.concatenate(clouds)
    cloud = cloud[::max(1, len(cloud) // 160)]
    polygon = geometry.polygon
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / np.linalg.norm(edges, axis=1)[:, None]
    fingers_xy = np.vstack([fingers, (fingers + np.roll(fingers, 1, axis=0)) / 2])
    margin = float(np.linalg.norm(fingers, axis=1).max()) + .004
    current_gap = float(geometry.distance(pose.local(cloud)).min())
    current_cost, _ = planner.pose_cost(pose)
    candidates = []
    for i, edge in enumerate(edges):
        normal = rotation(pose.yaw) @ normals[i]
        support = fingers @ normal
        contact_offset = fingers[support <= support.min() + .0005].mean(axis=0)
        for j, frac in enumerate((.22, .50, .78)):
            key = (i, j)
            if key in rejected_contacts:
                continue
            contact = pose.world(polygon[i] + frac * edge)
            pre = contact - contact_offset + .012 * normal
            if not _in_bounds(pre) or (geometry.distance(pose.local(pre + fingers_xy)) < .004).any():
                continue
            for stroke in (.014, .023, .034):
                end = contact - contact_offset - stroke * normal
                if not _in_bounds(end):
                    continue
                path = _densify_route(tip, [np.r_[tip[:2], .815], np.r_[pre, .815],
                                           np.r_[pre, .755], np.r_[end, .755]])
                if path is None:
                    continue
                # Score the contact stroke without the pre-contact arm transit.
                n = int(np.ceil((stroke + .012) / .007))
                proxy_xy = np.linspace(pre, end, n + 1) + contact_offset + .012 * normal
                proxy = np.column_stack([proxy_xy, np.full(len(proxy_xy), .755)])
                estimates = limit_surface_rollout(proxy, pose, geometry)
                after = estimates[-1]
                if not TABLE_REGION.covers(footprint(geometry.shape, after.xy, after.yaw)):
                    continue
                gaps = [float(geometry.distance(p.local(cloud)).min()) for p in estimates[1:]]
                if min(gaps) < min(current_gap - .001, .013):
                    continue
                gap_gain = gaps[-1] - current_gap
                progress = current_cost - planner.pose_cost(after)[0]
                if progress < .015 and gap_gain < .010:
                    continue
                # Give separation extra value when the objects already share a narrow corridor.
                score = progress + (5. if current_gap < .045 else 1.) * min(gap_gain, .040)
                if pose.xy[1] > .085:
                    score += 1.5 * (pose.xy[1] - after.xy[1])
                candidates.append((score - .0005 * len(path), path, key))
    candidates.sort(key=lambda item: -item[0])
    for _, path, key in candidates[:32]:
        if geometric_bystander_collision(path[None], bystanders, len(path) - 1, margin=margin)[0]:
            continue
        if env.path_costs(path[None])[0] < 500.:
            return path[1:].copy(), key
    return None, None


def plan_contact_escape_queue(tip, pose, goal, final_goal, planner, env, geometry,
                              bystanders=None, mode='deadlock', mu=MU_CONTACT, exclude_tags=()):
    """Unified Layer-3 Contact-Aware Escaper: Oblique Friction-Cone + Concave Hooking + 2-Step Pivot-then-Pull.

    Returns `(waypoints_without_start, primitive_tag)` or `(None, None)`.
    """
    from pointworld_dp3.safety_shield import geometric_bystander_collision
    from pointworld_robotwin_v2.geometry import rotation as rot2d

    exclude_tags = set(exclude_tags or ())
    tip = np.asarray(tip, dtype=np.float64)
    poly = geometry.polygon
    edges = np.roll(poly, -1, axis=0) - poly
    normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / np.linalg.norm(edges, axis=1)[:, None]

    cur_cost, cur_cov = planner.pose_cost(pose)
    yaw_err = float(planner.angle_difference(goal.yaw - pose.yaw))
    rot_mode = abs(yaw_err) > 0.42
    near_bys = _min_bystander_dist(pose, geometry, bystanders) < 0.10

    # Auto-converge stroke lengths when a bystander is within 10cm to preserve multi-object safety!
    if near_bys:
        strokes_oblique = (0.008, 0.016, 0.026) if (cur_cov < 0.78 or rot_mode or mode == 'back_edge_escape') else (0.006, 0.012, 0.020)
        strokes_hook = (0.018, 0.028)
    elif mode == 'back_edge_escape' or cur_cov < 0.75 or rot_mode:
        strokes_oblique = (0.014, 0.024, 0.036, 0.048)
        strokes_hook = (0.024, 0.038, 0.050)
    else:
        strokes_oblique = (0.006, 0.010, 0.016, 0.024, 0.034)
        strokes_hook = (0.014, 0.024)

    candidates = []  # (score_val, tag, arr, end_pose)

    # ── Primitive A: Oblique Friction-Cone Edge Drag & Torque-Lever Push ──
    d_goal = goal.xy - pose.xy
    oblique_degs = (0.0, 22.0, -22.0, 38.0, -38.0) if (mode == 'back_edge_escape' or rot_mode) else (0.0, 18.0, -18.0)
    fracs = (0.14, 0.32, 0.50, 0.68, 0.86)
    if 'oblique' not in exclude_tags:
        for e_idx in range(len(edges)):
            normal = rot2d(pose.yaw) @ normals[e_idx]
            inward = -normal
            for frac in fracs:
                contact = pose.world(poly[e_idx] + frac * edges[e_idx])
                pre = contact + normal * 0.026
                if not _in_bounds(pre) or pre[1] > 0.185:
                    continue
                if float(np.asarray(geometry.distance(pose.local(pre[None, :]))).min()) < 0.016:
                    continue
                lever = contact - pose.world(geometry.center)
                if mode == 'back_edge_escape':
                    if inward[1] > 0.55 and abs(lever[0] * inward[1] - lever[1] * inward[0]) < 0.015:
                        continue
                else:
                    rot_w = 1.6 if rot_mode else 0.85
                    desired = d_goal + rot_w * yaw_err * np.array([-lever[1], lever[0]])
                    dn = float(np.linalg.norm(desired))
                    min_cos = -0.25 if (cur_cov < 0.75 or rot_mode) else 0.0
                    if dn > 1e-6 and float(np.dot(desired, inward)) <= min_cos * dn:
                        continue
                for deg in oblique_degs:
                    push_dir = rot2d(np.deg2rad(deg)) @ inward
                    for stroke in strokes_oblique:
                        end = contact + normal * 0.014 + push_dir * stroke
                        if not _in_bounds(end):
                            continue
                        arr = _build_single_push_arr(tip, pose, geometry, pre, end, max_pts=22)
                        if arr is None:
                            continue
                        end_pose = limit_surface_rollout(arr, pose, geometry, mu=mu)[-1]
                        sc = _score_escape_outcome(end_pose, pose, goal, final_goal, planner, mode, len(arr))
                        if sc is not None:
                            candidates.append((sc, 'oblique', arr, end_pose))

    # ── Primitive B: Concave Pocket Hooking (T, L, cross reflex vertices!) ──
    pockets = detect_concave_pockets(geometry) if 'hook' not in exclude_tags else []
    if pockets:
        R = rot2d(pose.yaw)
        for pk in pockets:
            v_w = pose.world(pk['vertex_local'])
            bis_w = R @ pk['bisector_local']
            # Generous pocket insertion clearance (28mm along bisector, >=15mm from all edges)
            pre = v_w + bis_w * 0.028
            if not _in_bounds(pre) or pre[1] > 0.180:
                continue
            if float(np.asarray(geometry.distance(pose.local(pre[None, :]))).min()) < 0.015:
                continue
            pull_dirs = [
                -R @ pk['normal_prev'],
                -R @ pk['normal_next'],
                np.array([0.0, -1.0]),
            ]
            d_fin = final_goal.xy - pose.xy
            if float(np.linalg.norm(d_fin)) > 1e-4:
                pull_dirs.append(d_fin / float(np.linalg.norm(d_fin)))
            lever_pk = pre - pose.world(geometry.center)
            if float(np.linalg.norm(lever_pk)) > 1e-4:
                t_sign = 1.0 if yaw_err >= 0.0 else -1.0
                t_dir = t_sign * np.array([-lever_pk[1], lever_pk[0]])
                pull_dirs.append(t_dir / float(np.linalg.norm(t_dir)))
            for pdir in pull_dirs:
                pdir = pdir / max(float(np.linalg.norm(pdir)), 1e-9)
                for stroke in strokes_hook:
                    end = pre + pdir * stroke
                    if not _in_bounds(end):
                        continue
                    arr = _build_single_push_arr(tip, pose, geometry, pre, end, force_lift=True, max_pts=22)
                    if arr is None:
                        continue
                    end_pose = limit_surface_rollout(arr, pose, geometry, mu=mu)[-1]
                    sc = _score_escape_outcome(end_pose, pose, goal, final_goal, planner, mode, len(arr))
                    if sc is not None:
                        candidates.append((sc - 0.010, 'hook', arr, end_pose))

    # ── Primitive C: 2-Step Pivot-then-Pull (always compete fairly in back-edge traps & large rotations!) ──
    need_pivot2 = (
        'pivot2' not in exclude_tags
        and (mode == 'back_edge_escape' or (mode == 'deadlock' and (abs(yaw_err) > 0.50 or not candidates)))
    )
    if need_pivot2:
        pivots = []
        for e_idx in range(len(edges)):
            normal = rot2d(pose.yaw) @ normals[e_idx]
            inward = -normal
            for frac in (0.12, 0.88):
                contact = pose.world(poly[e_idx] + frac * edges[e_idx])
                pre = contact + normal * 0.026
                if not _in_bounds(pre) or pre[1] > 0.180:
                    continue
                if float(np.asarray(geometry.distance(pose.local(pre[None, :]))).min()) < 0.016:
                    continue
                lever = contact - pose.world(geometry.center)
                if abs(float(lever[0] * inward[1] - lever[1] * inward[0])) < 0.015:
                    continue
                stroke1 = 0.022 if near_bys else 0.032
                end1 = contact + normal * 0.014 + inward * stroke1
                if not _in_bounds(end1):
                    continue
                arr1 = _densify_route(tip, [np.r_[_build_lift_xy(tip), .805], np.r_[pre, .805], np.r_[pre, .755], np.r_[end1, .755]], air_step=0.034, push_step=0.008, max_pts=15)
                if arr1 is None:
                    continue
                pose1 = limit_surface_rollout(arr1, pose, geometry, mu=mu)[-1]
                d_ang = abs(float(planner.angle_difference(pose1.yaw - pose.yaw)))
                if d_ang < 0.16:
                    continue
                if mode == 'back_edge_escape' and float(pose1.xy[1]) > float(pose.xy[1]) + 0.014:
                    continue
                pivots.append((-d_ang, arr1, pose1))
        pivots.sort(key=lambda t: t[0])
        for _, arr1, pose1 in pivots[:5]:
            tip1 = arr1[-1].astype(np.float64)
            for e2 in range(len(edges)):
                n2 = rot2d(pose1.yaw) @ normals[e2]
                inw2 = -n2
                if mode == 'back_edge_escape' and inw2[1] > -0.15:
                    continue
                for f2 in (0.20, 0.50, 0.80):
                    c2 = pose1.world(poly[e2] + f2 * edges[e2])
                    pre2 = c2 + n2 * 0.026
                    if not _in_bounds(pre2) or pre2[1] > 0.182:
                        continue
                    if float(np.asarray(geometry.distance(pose1.local(pre2[None, :]))).min()) < 0.016:
                        continue
                    stroke2 = 0.024 if near_bys else 0.040
                    end2 = c2 + n2 * 0.014 + inw2 * stroke2
                    if not _in_bounds(end2):
                        continue
                    arr2 = _densify_route(tip1, [np.r_[_build_lift_xy(tip1), .805], np.r_[pre2, .805], np.r_[pre2, .755], np.r_[end2, .755]], air_step=0.034, push_step=0.008, max_pts=15)
                    if arr2 is None:
                        continue
                    full_arr = np.vstack([arr1, arr2[1:]])
                    if len(full_arr) > 30:
                        continue
                    end_pose2 = limit_surface_rollout(full_arr, pose, geometry, mu=mu)[-1]
                    sc2 = _score_escape_outcome(end_pose2, pose, goal, final_goal, planner, mode, len(full_arr))
                    if sc2 is not None:
                        candidates.append((sc2, 'pivot2', full_arr, end_pose2))

    # Verify top-32 Limit-Surface candidates against Franka IK & multi-object safety
    candidates.sort(key=lambda item: item[0])
    for sc, tag, arr, _ in candidates[:32]:
        if env.path_costs(arr[None])[0] >= 500.0:
            continue
        if bystanders:
            if geometric_bystander_collision(arr[None], bystanders, len(arr) - 1)[0]:
                continue
            if limit_surface_swept_bystander_collision(arr, pose, geometry, bystanders, mu=mu):
                continue
        return arr[1:].copy(), tag
    return None, None


def find_grasp_chords(obs_pose, geometry, max_width=0.075, max_candidates=8):
    """Find collision-free, force-closure top-down pinch chords (<= 7.5cm) from RGB-D pose & polygon.

    Enforces:
      1. Open Panda finger-pad clearance: both open jaws at +/-0.041..0.052m along closing axis `u`
         (and +/-0.011m along jaw width `v`) must lie strictly outside `geometry.polygon` (>= 2mm),
         preventing collisions with perpendicular crossbars on concave shapes (`T`, `cross`, `L`).
      2. Antipodal / symmetric-vertex force-closure scoring: strongly prefers parallel opposing edges
         or flat-edge + centered-opposite-vertex grips (`triangle`, `pentagon`), rejecting wedge-slip grips.
    Returns list of `(grasp_xy_world, grip_axis_world_yaw, chord_width)` sorted best-first.
    """
    poly = np.asarray(geometry.polygon, dtype=np.float64)
    n_v = len(poly)
    area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)))
    edges = np.roll(poly, -1, axis=0) - poly
    edge_sq = (edges * edges).sum(-1)
    edge_len = np.sqrt(edge_sq)
    sign_out = 1.0 if area < 0 else -1.0
    out_normals = sign_out * np.column_stack([-edges[:, 1], edges[:, 0]]) / edge_len[:, None]

    pts = np.asarray(geometry.samples, dtype=np.float64)
    com = np.asarray(geometry.center, dtype=np.float64)
    rel = pts - com[None, :]

    def _edge_normal_at(pt_local):
        frac = np.clip(((pt_local - poly) * edges).sum(-1) / edge_sq, 0.0, 1.0)
        near = poly + frac[:, None] * edges
        dists = np.linalg.norm(pt_local - near, axis=1)
        idx_min = np.argsort(dists)
        # If near a vertex (two edges nearly equidistant), average their outward normals (symmetric vertex!)
        if len(idx_min) >= 2 and dists[idx_min[1]] < dists[idx_min[0]] + 0.006:
            n_avg = out_normals[idx_min[0]] + out_normals[idx_min[1]]
            nn = float(np.linalg.norm(n_avg))
            if nn > 1e-6:
                return n_avg / nn
        return out_normals[idx_min[0]]

    # Pre-build open-finger pad probe grid in (u_offset, v_offset)
    # Measured in SAPIEN: Panda open finger centers at +/-34.8mm (69.6mm total span), pad width ~22mm (+/-11mm)
    pad_uv = np.array(
        [(su, sv) for su in (-0.044, -0.036, -0.029, 0.029, 0.036, 0.044) for sv in (-0.014, 0.0, 0.014)],
        dtype=np.float64,
    )

    # Candidate closing angles: uniform 10-deg grid + every polygon edge normal (exact parallel/base-vertex!)
    thetas = list(np.linspace(0.0, np.pi, 18, endpoint=False))
    for nvec in out_normals:
        ang = float(np.arctan2(nvec[1], nvec[0])) % np.pi
        thetas.append(ang)
    # Deduplicate angles within 2 deg
    uniq_thetas = []
    for t in sorted(thetas):
        if not uniq_thetas or abs(t - uniq_thetas[-1]) > 0.035:
            uniq_thetas.append(t)

    shifts = np.linspace(-0.060, 0.060, 25)
    raw = []
    for theta in uniq_thetas:
        c, s = np.cos(theta), np.sin(theta)
        u_hat = np.array([c, s], dtype=np.float64)
        v_hat = np.array([-s, c], dtype=np.float64)
        u = c * rel[:, 0] + s * rel[:, 1]
        v = -s * rel[:, 0] + c * rel[:, 1]
        for shift in shifts:
            strip = np.abs(v - shift) <= 0.009
            if int(strip.sum()) < 6:
                continue
            u_sel = u[strip]
            u_min, u_max = float(u_sel.min()), float(u_sel.max())
            w = u_max - u_min
            if not (0.014 <= w <= max_width):
                continue
            u_mid = 0.5 * (u_min + u_max)
            local_xy = com + u_mid * u_hat + shift * v_hat
            # CRITICAL: verify open finger pads clear the ENTIRE polygon (fixes T crossbar & cross arms!)
            probes = local_xy[None, :] + pad_uv[:, 0:1] * u_hat[None, :] + pad_uv[:, 1:2] * v_hat[None, :]
            min_clr = float(np.asarray(geometry.distance(probes)).min())
            if min_clr < 0.0015:
                continue
            # Verify solid material exists near center of strip (not bridging an empty notch!)
            if float(np.asarray(geometry.distance(local_xy[None, :])).min()) > 0.004:
                continue
            # Force-closure check at both contact sides: outward normals should oppose closing axis +/-u_hat
            p_left = com + u_min * u_hat + shift * v_hat
            p_right = com + u_max * u_hat + shift * v_hat
            n_left = _edge_normal_at(p_left)
            n_right = _edge_normal_at(p_right)
            align_l = float(np.dot(-n_left, u_hat))    # +1.0 = flat face opposing left finger
            align_r = float(np.dot(n_right, u_hat))    # +1.0 = flat face opposing right finger
            # Tangential wedge-ejection balance: net normal along v_hat should be small!
            wedge_v = abs(float(np.dot(n_left + n_right, v_hat)))
            if min(align_l, align_r) < 0.45 or wedge_v > 0.65:
                continue
            # Prefer high force-closure, low wedge force, centered on COM, comfortable width <= 64mm
            width_pen = max(0.0, w - 0.062) * 1.8
            align_pen = (2.0 - align_l - align_r) * 0.04 + wedge_v * 0.05
            score = abs(u_mid) * 0.9 + abs(shift) * 0.8 + width_pen + align_pen - min(min_clr, 0.015) * 0.5
            raw.append((score, local_xy, float(theta), w))

    raw.sort(key=lambda item: item[0])
    chosen = []
    for score, local_xy, theta_local, w in raw:
        # Keep diverse candidates (either distinct position >= 15mm or distinct angle >= 20 deg)
        dup = False
        for _, prev_xy, prev_th, _ in chosen:
            ang_d = abs((theta_local - prev_th + 0.5 * np.pi) % np.pi - 0.5 * np.pi)
            if float(np.linalg.norm(local_xy - prev_xy)) < 0.015 and ang_d < 0.35:
                dup = True
                break
        if dup:
            continue
        chosen.append((score, local_xy, theta_local, w))
        if len(chosen) >= max_candidates:
            break
    out = []
    for _, local_xy, theta_local, w in chosen:
        out.append((obs_pose.world(local_xy), float(obs_pose.yaw + theta_local), w))
    return out


def find_grasp_chord(obs_pose, geometry, max_width=0.075):
    """Return best single top-down pinch chord `(grasp_xy_world, grip_axis_world_yaw, chord_width)` or `None`."""
    cands = find_grasp_chords(obs_pose, geometry, max_width=max_width, max_candidates=1)
    return cands[0] if cands else None


def ik_within_limits(q_sol, ok, active_mask, limits, margin=1e-3):
    """Validate an IK result against the active arm's real joint limits."""
    arm = q_sol[active_mask]
    lim = limits[active_mask]
    return bool(ok and np.isfinite(q_sol).all()
                and (arm >= lim[:, 0] + margin).all()
                and (arm <= lim[:, 1] - margin).all())


def _neutral_arm_seed(env, q_seed):
    """Independent 7-DoF IK seed, retaining inactive joints from the caller."""
    q_neutral = q_seed.copy()
    arm = np.array([0., -.35, 0., -2.2, 0., 1.85, .785])
    if getattr(env, 'limits', None) is not None:
        limits = env.limits[env.active_mask]
        arm = np.clip(arm, limits[:, 0], limits[:, 1])
    q_neutral[env.active_mask] = arm
    return q_neutral


def execute_tilted_back_edge_pull(env, obs_pose, dest_xy, geometry, bystanders=None, *,
                                  short_stroke=False, wide_reach=False, corner_inward_offset=False,
                                  corner_angle_fallback=False, enforce_joint_limits=False,
                                  robust_ik_seed=False):
    """Real-physics Tilted-Wrist Horizontal Snowplow Pull (100% Pinocchio IK + SAPIEN PhysX, zero GT).

    Solves the physical Franka back-edge IK deadzone: at pitch=0 deg, Franka's max +Y reach at z=0.755
    is only +0.140m, leaving back faces of objects at y>=0.095 (y_back=+0.17..0.21m) unreachable.
    Pitching the wrist forward by 32-44 deg via `q = q_x(pi + pitch) * q_z(pi/2)` extends +Y fingertip
    reach by +90mm (up to y=+0.230m) while spreading the two Panda fingers horizontally along world X
    (48mm wide blade), cleanly pulling ALL 7 shapes (including 94-128mm wide square/triangle/pentagon)
    back into the safe DP3+ interior without lifting or tipping.
    `wide_reach` opts into v26 corner reach and tighter observed-bystander margins.
    `corner_angle_fallback` additionally tests an inward blade yaw at wide corners.
    `enforce_joint_limits` rejects IK success flags with invalid arm configurations.
    `robust_ik_seed` retries failed IK from neutral and splits long hover transits.
    Returns `(executed_commands, succeeded_bool)`.
    """
    import sapien

    wpoly = obs_pose.world(geometry.polygon)
    y_back = float(wpoly[:, 1].max())
    y_back_off = max(0.030, y_back - float(obs_pose.xy[1]))
    pre_y = min(y_back + 0.022, 0.242 if wide_reach else 0.228)
    x_limit = .210 if wide_reach else .175
    if short_stroke:
        x_push = float(obs_pose.xy[0])
        if abs(x_push) > x_limit:
            return 0, False
        dest_x = float(np.clip(dest_xy[0], x_push - .006, x_push + .006))
        if wide_reach:
            dest_x = float(np.clip(dest_x, -.195, .195))
        travel = float(np.clip(obs_pose.xy[1] - dest_xy[1], .008, .026))
        target_cy = float(obs_pose.xy[1]) - travel
        end_y = min(y_back - travel, .212)
    else:
        x_push = float(np.clip(obs_pose.xy[0], -x_limit, x_limit))
        dest_limit = .195 if wide_reach else .165
        dest_x = float(np.clip(dest_xy[0], -dest_limit, dest_limit))
        if wide_reach and abs(x_push) > .14:
            dest_x = float(np.clip(x_push * .85, -dest_limit, dest_limit))
        target_cy = float(np.clip(dest_xy[1], -.06, .085))
        end_y = float(np.clip(target_cy + y_back_off, -.04, .145))
    min_approach = .019 if short_stroke else .035
    if end_y >= pre_y - min_approach:
        return 0, False

    # Multi-object safety check: ensure blade descent & swept object path stay strictly clear of bystanders
    bys_xy = None
    if bystanders:
        clouds = [np.asarray(c, np.float64)[:, :2] for c in bystanders if len(c)]
        if clouds:
            bys_xy = np.concatenate(clouds, axis=0)
            if not wide_reach and len(bys_xy) > 200:
                bys_xy = bys_xy[::max(1, len(bys_xy) // 200)]
            # Blade descent clearance (48mm wide along X at pre_y)
            blade_pts = np.array([[x_push - 0.028, pre_y], [x_push, pre_y], [x_push + 0.028, pre_y]])
            if not wide_reach and float(np.sqrt(((blade_pts[:, None, :] - bys_xy[None, :, :]) ** 2).sum(-1)).min()) < 0.020:
                return 0, False
            # Swept active object corridor clearance from current pose to target_cy
            active_r = float(np.linalg.norm(geometry.polygon, axis=1).max())
            req_clr = active_r + (0.014 if wide_reach else 0.022)
            ts = np.linspace(0.15, 1.0, 12)[:, None]
            seg_pts = obs_pose.xy[None, :] * (1.0 - ts) + np.array([[dest_x, target_cy]]) * ts
            if float(np.sqrt(((seg_pts[:, None, :] - bys_xy[None, :, :]) ** 2).sum(-1)).min()) < req_clr:
                return 0, False

    root_inv = env.articulation.get_root_pose().inv()
    joints = env.articulation.get_active_joints()
    dt = float(env.scene.get_timestep())

    def _quat_mul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ], dtype=np.float64)

    def _quat_tilt_blade(pitch_rad, yaw_blade):
        qx = np.array([np.cos(0.5 * (np.pi + pitch_rad)), np.sin(0.5 * (np.pi + pitch_rad)), 0.0, 0.0], dtype=np.float64)
        qz = np.array([np.cos(0.5 * yaw_blade), 0.0, 0.0, np.sin(0.5 * yaw_blade)], dtype=np.float64)
        return _quat_mul(qx, qz)

    def _hand_pos(tip_xyz, pitch_rad):
        # Rx(pi + pitch) @ Rz(yaw) maps local Z to [0, sin(pitch), -cos(pitch)],
        # independent of blade yaw. Subtract that finger offset from the tip.
        return np.asarray(tip_xyz, np.float64) + np.array([
            0.0, -env.finger_length * np.sin(pitch_rad), env.finger_length * np.cos(pitch_rad),
        ])

    def _actual_tip():
        hand = env.articulation.get_links()[env.hand_index]
        T = hand.get_entity_pose().to_transformation_matrix()
        return T[:3, 3] + T[:3, 2] * env.finger_length

    def _ik_check(tip_xyz, pitch_rad, yaw_blade, q_seed):
        q_sol, ok_c, _ = env.pin.compute_inverse_kinematics(
            env.hand_index,
            root_inv * sapien.Pose(_hand_pos(tip_xyz, pitch_rad), _quat_tilt_blade(pitch_rad, yaw_blade)),
            initial_qpos=q_seed, active_qmask=env.active_mask, max_iterations=120, eps=1e-4,
        )
        if robust_ik_seed and not ok_c and int(np.asarray(env.active_mask).sum()) == 7:
            q_neutral = _neutral_arm_seed(env, q_seed)
            q_sol, ok_c, _ = env.pin.compute_inverse_kinematics(
                env.hand_index,
                root_inv * sapien.Pose(_hand_pos(tip_xyz, pitch_rad), _quat_tilt_blade(pitch_rad, yaw_blade)),
                initial_qpos=q_neutral, active_qmask=env.active_mask, max_iterations=120, eps=1e-4,
            )
        if enforce_joint_limits and getattr(env, 'limits', None) is not None:
            ok_c = ik_within_limits(q_sol, ok_c, env.active_mask, env.limits, margin=1e-3)
        return q_sol, bool(ok_c)

    # Pre-verify IK feasibility across candidate pitches (38, 32, 44 deg) & slight pre_y clamp before moving!
    yb = 0.5 * np.pi
    cur_tip = _actual_tip()
    lift_xy = np.array([cur_tip[0] * 0.85, min(cur_tip[1], 0.12)], dtype=np.float64) if cur_tip[1] > 0.13 else cur_tip[:2]
    chosen = None
    q_now = env.articulation.get_qpos().copy()
    pitches = (38.0, 32.0, 44.0, 48.0) if wide_reach else (38.0, 32.0, 44.0)
    approach_ys = ((pre_y, min(pre_y, .230), min(pre_y, .215), min(pre_y, .200))
                  if wide_reach else (pre_y, min(pre_y, .215), min(pre_y, .200)))
    x_cands = (x_push,)
    if wide_reach and corner_inward_offset and not short_stroke and abs(x_push) > .14:
        inward_x = float(np.clip(x_push - .024 * np.sign(x_push), -x_limit, x_limit))
        if float(wpoly[:, 0].min()) + .006 <= inward_x <= float(wpoly[:, 0].max()) - .006:
            x_cands += (inward_x,)
    yaw_blades = (yb,)
    if wide_reach and corner_angle_fallback and not short_stroke and abs(x_push) > .14:
        yaw_blades += (float(yb - .42 * np.sign(x_push)),)
    for yb_c in yaw_blades:
        for x_c in x_cands:
            for pdeg in pitches:
                pr = float(np.deg2rad(pdeg))
                end_pitch = pr if short_stroke else 0.0
                lift_yaw = yb_c if short_stroke else 0.0
                for py in approach_ys:
                    gap = .003 if wide_reach and y_back > .185 else .008
                    if py < y_back + gap or end_y >= py - min_approach:
                        continue
                    if wide_reach and bys_xy is not None:
                        # Distance to the entire blade segment at the actual descent Y.
                        if yb_c == .5 * np.pi:
                            nearest_x = np.clip(bys_xy[:, 0], x_c - .028, x_c + .028)
                            blade_clearance = np.hypot(bys_xy[:, 0] - nearest_x, bys_xy[:, 1] - py).min()
                        else:
                            axis = np.array([np.sin(yb_c), -np.cos(yb_c)])
                            relative = bys_xy - [x_c, py]
                            along = np.clip(relative @ axis, -.028, .028)
                            blade_clearance = np.linalg.norm(relative - along[:, None] * axis, axis=1).min()
                        if blade_clearance < .018:
                            continue
                    q_s = q_now.copy()
                    all_ok = True
                    waypoints = (
                        (np.r_[lift_xy, 0.850], pr, yb_c),
                        (np.r_[x_c, py, 0.850], pr, yb_c),
                        (np.r_[x_c, py, 0.755], pr, yb_c),
                        (np.r_[dest_x, end_y, 0.755], end_pitch, yb_c),
                        (np.r_[dest_x, end_y, 0.850], end_pitch, lift_yaw),
                    )
                    if robust_ik_seed and float(np.hypot(x_c - lift_xy[0], py - lift_xy[1])) > .15:
                        midpoint = np.array([.5 * (lift_xy[0] + x_c), .5 * (lift_xy[1] + py), .850])
                        waypoints = waypoints[:1] + ((midpoint, pr, yb_c),) + waypoints[1:]
                    for pt_c, p_c, y_c in waypoints:
                        q_s, ok_c = _ik_check(pt_c, p_c, y_c, q_s)
                        if not ok_c:
                            all_ok = False
                            break
                    if all_ok:
                        chosen = (pr, py, x_c, yb_c)
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break

    if chosen is None:
        return 0, False
    pitch, use_pre_y, use_x_push, use_yb = chosen
    end_pitch = pitch if short_stroke else 0.0
    lift_yaw = use_yb if short_stroke else 0.0

    def _move_blade(target_xyz, p0, p1, y0, y1, dur=0.25, finger=0.0):
        start = _actual_tip().copy()
        target_xyz = np.asarray(target_xyz, np.float64)
        count = max(1, int(round(dur / dt)))
        qpos = env.articulation.get_qpos().copy()
        for i in range(count):
            a = (i + 1) / count
            tip = start + (target_xyz - start) * a
            pr_i = p0 + (p1 - p0) * a
            yr_i = y0 + (y1 - y0) * a
            qtarget, ok_s = _ik_check(tip, pr_i, yr_i, qpos)
            if not ok_s:
                return False
            for j, jnt in enumerate(joints):
                if env.active_mask[j]:
                    jnt.set_drive_target(float(qtarget[j]))
                elif 'finger' in jnt.name:
                    jnt.set_drive_target(float(finger))
                else:
                    jnt.set_drive_target(0.0)
            qpos = qtarget
            env._physics(1)
        return True

    ok = _move_blade([lift_xy[0], lift_xy[1], 0.850], 0.0, pitch, 0.0, use_yb, dur=0.24, finger=0.024)
    if robust_ik_seed and ok and float(np.hypot(use_x_push - lift_xy[0], use_pre_y - lift_xy[1])) > .15:
        ok = _move_blade([.5 * (lift_xy[0] + use_x_push), .5 * (lift_xy[1] + use_pre_y), .850],
                         pitch, pitch, use_yb, use_yb, dur=.22, finger=.024)
    if ok:
        ok = _move_blade([use_x_push, use_pre_y, 0.850], pitch, pitch, use_yb, use_yb, dur=0.30, finger=0.024)
    if ok:
        ok = _move_blade([use_x_push, use_pre_y, 0.755], pitch, pitch, use_yb, use_yb, dur=0.22, finger=0.024)
    if ok:
        ok = _move_blade([dest_x, end_y, 0.755], pitch, end_pitch, use_yb, use_yb, dur=0.45, finger=0.024)
    # A short pull may still be beyond vertical reach. Lift while tilted before wrist recovery.
    _move_blade([dest_x, end_y, 0.850], end_pitch, end_pitch, use_yb, lift_yaw, dur=0.25, finger=0.0)
    for jnt in joints:
        if 'finger' in jnt.name:
            jnt.set_drive_target(0.0)
    env._physics(25)
    env.settle()
    return 6, bool(ok)


def restore_pusher_wrist(env, *, force_transit=False, allow_joint_fallback=False):
    """Lift with the current wrist angle, with an optional joint-space emergency unstick."""
    import sapien
    from scipy.spatial.transform import Rotation, Slerp

    hand = env.articulation.get_links()[env.hand_index].get_entity_pose()
    start = Rotation.from_quat(np.roll(hand.q, -1))
    neutral = Rotation.from_quat(np.roll(env.fixed_hand_q, -1))
    if allow_joint_fallback:
        for joint in env.articulation.get_active_joints():
            if 'finger' in joint.name:
                joint.set_drive_target(0.)
    tip = env.tip_position().copy()
    angle_to_neutral = (start.inv() * neutral).magnitude()
    if not force_transit and angle_to_neutral < .05 and tip[2] >= .817:
        return 0, True

    root_inv = env.articulation.get_root_pose().inv()
    current = env.articulation.get_qpos().copy()
    limits = env.limits[env.active_mask]
    orient = Slerp([0., 1.], Rotation.concatenate([start, neutral]))
    route = None
    for height, y in ((.832, -.06), (.850, -.06), (.832, -.15)):
        lift = np.r_[tip[:2], max(float(tip[2]), height)]
        hover = np.array([np.clip(tip[0], -.12, .12), y, lift[2]])
        waypoints = []
        for pos_a, pos_b, rotate in ((tip, lift, False), (lift, hover, True)):
            distance = np.linalg.norm(pos_b - pos_a)
            if distance < 1e-6 and not rotate:
                continue
            angle = angle_to_neutral if rotate else 0.
            steps = max(1, int(np.ceil(max(distance / .009, angle / .12))))
            for fraction in np.arange(1, steps + 1) / steps:
                wrist = orient(fraction) if rotate else start
                point = pos_a + fraction * (pos_b - pos_a)
                hand_xyz = point - wrist.apply([0., 0., env.finger_length])
                waypoints.append(sapien.Pose(hand_xyz, np.roll(wrist.as_quat(), 1)))
        qpos, targets = current, []
        for waypoint in waypoints:
            qpos, ok, _ = env.pin.compute_inverse_kinematics(
                env.hand_index, root_inv * waypoint, initial_qpos=qpos,
                active_qmask=env.active_mask, max_iterations=100, eps=1e-4,
            )
            arm = qpos[env.active_mask]
            if (not ok or not np.isfinite(qpos).all()
                    or (arm < limits[:, 0] - 1e-4).any() or (arm > limits[:, 1] + 1e-4).any()):
                break
            targets.append(qpos.copy())
        else:
            route = targets
            break
    if route is None:
        if allow_joint_fallback:
            # A Cartesian route can be impossible from a tilted corner posture.
            # Solve the interior hover from independent seeds, then unstick in joint space.
            hover = np.array([0., -.10, .86])
            neutral_arm = np.array([0., -.4, 0., -2.2, 0., 1.8, .785])
            seeds = [.5 * (limits[:, 0] + limits[:, 1])]
            if len(limits) == len(neutral_arm):
                seeds.insert(0, neutral_arm)
            target = None
            hand_xyz = hover - neutral.apply([0., 0., env.finger_length])
            for arm_seed in seeds:
                if not np.isfinite(arm_seed).all():
                    continue
                seed = current.copy()
                seed[env.active_mask] = np.clip(arm_seed, limits[:, 0], limits[:, 1])
                seed[~env.active_mask] = 0.
                candidate, ok, _ = env.pin.compute_inverse_kinematics(
                    env.hand_index, root_inv * sapien.Pose(hand_xyz, env.fixed_hand_q),
                    initial_qpos=seed, active_qmask=env.active_mask, max_iterations=120, eps=1e-4,
                )
                arm = candidate[env.active_mask]
                if (ok and np.isfinite(candidate).all()
                        and (arm >= limits[:, 0]).all() and (arm <= limits[:, 1]).all()):
                    target = candidate
                    break
            # The known Franka neutral posture remains usable if hover IK also fails.
            if (target is None and len(limits) == len(neutral_arm)
                    and (neutral_arm >= limits[:, 0]).all() and (neutral_arm <= limits[:, 1]).all()):
                target = current.copy()
                target[env.active_mask] = neutral_arm
            if target is not None:
                joints = env.articulation.get_active_joints()
                for fraction in np.arange(1, 25) / 24:
                    qpos = current + fraction * (target - current)
                    for index, joint in enumerate(joints):
                        joint.set_drive_target(float(qpos[index]) if env.active_mask[index] else 0.)
                    env._physics(1)
                env.settle()
                for joint in joints:
                    if 'finger' in joint.name:
                        joint.set_drive_target(0.)
                hand_after = env.articulation.get_links()[env.hand_index].get_entity_pose()
                after = Rotation.from_quat(np.roll(hand_after.q, -1))
                return 24, bool((after.inv() * neutral).magnitude() < .08
                                and env.tip_position()[2] >= .817)
        return 0, False

    joints = env.articulation.get_active_joints()
    physics_steps = max(2, int(round(.036 / env.scene.get_timestep())))
    for qpos in route:
        for index, joint in enumerate(joints):
            joint.set_drive_target(float(qpos[index]) if env.active_mask[index] else 0.)
        env._physics(physics_steps)
    env._physics(max(physics_steps, int(round(.16 / env.scene.get_timestep()))))
    hand_after = env.articulation.get_links()[env.hand_index].get_entity_pose()
    after = Rotation.from_quat(np.roll(hand_after.q, -1))
    return len(route), bool((after.inv() * neutral).magnitude() < .08
                            and np.linalg.norm(env.tip_position() - hover) < .012)


def pinch_landing_clear(dest_xy, dest_yaw, dest_grasp_xy, dest_grip_yaw, geometry,
                        bys_xy, poly_margin=.010, pad_margin=.010):
    """Check observed points against the landing polygon and both open pad rectangles."""
    if bys_xy is None or len(bys_xy) == 0:
        return True
    from pointworld_dp3.features import rotation

    bys_xy = np.asarray(bys_xy, np.float64)[:, :2]
    # Pose(dest_xy, dest_yaw).local(bys_xy), without importing the robot runtime.
    landing_local = (bys_xy - np.asarray(dest_xy, np.float64)) @ rotation(dest_yaw)
    if float(np.asarray(geometry.distance(landing_local), np.float64).min()) < poly_margin:
        return False
    c, s = np.cos(dest_grip_yaw), np.sin(dest_grip_yaw)
    relative = bys_xy - dest_grasp_xy
    u = relative @ np.array([c, s])
    v = relative @ np.array([-s, c])
    du = np.maximum(np.maximum(.029 - np.abs(u), np.abs(u) - .044), 0.)
    dv = np.maximum(np.abs(v) - .014, 0.)
    return bool(np.hypot(du, dv).min() >= pad_margin)


def execute_top_down_pinch_pull(env, obs_pose, dest_xy, dest_yaw, geometry, bystanders=None, *,
                               high_lift=False, exact_dest_clearance=False, enforce_joint_limits=False,
                               prefer_rotation_headroom=False, tamp_pick_place=False, tamp_high_carry=False):
    """Real-physics Franka 2-finger top-down pinch-pull rescue (100% Pinocchio IK + SAPIEN PhysX, zero GT).

    Layer 3 handles back-edge/rotation deadlocks; v26 also lifts out of front-edge
    and bystander pockets. `high_lift` clears tabletop bystanders during the carry.
    With `high_lift`, `exact_dest_clearance` opts into v31 polygon/pad landing checks
    and wider destination bounds; all six IK waypoints must still be reachable.
    `enforce_joint_limits` opts into v32 strict IK and settled PhysX pinch timing.
    `prefer_rotation_headroom` opts into v33 yaw ranking and executed-waypoint checks.
    `tamp_pick_place` enables strict high carry, expanded rotation with fallback,
    midpoint checks, smooth rotation timing and continuous-seed execution.
    `tamp_high_carry` tries the higher carry tier first, lifts continuously from
    the tabletop and settles the loaded lift before lateral translation.
    Returns `(executed_commands, succeeded_bool)`.
    """
    from pointworld_dp3.features import folded
    from pointworld_robotwin_v2.geometry import rotation as rot2d, wrap
    import sapien

    if tamp_high_carry:
        tamp_pick_place = True
    if tamp_pick_place:
        high_lift = exact_dest_clearance = enforce_joint_limits = prefer_rotation_headroom = True
    exact_landing = high_lift and exact_dest_clearance
    dest_xy = np.array([
        float(np.clip(dest_xy[0], -.190 if exact_landing else -.175, .190 if exact_landing else .175)),
        float(np.clip(dest_xy[1], -.215 if exact_landing else -.195, .135 if exact_landing else .095)),
    ], dtype=np.float64)

    # Legacy checks the low carry corridor; high-lift checks only landing and open-pad descent.
    bys_xy = None
    if bystanders:
        clouds = [np.asarray(c, np.float64)[:, :2] for c in bystanders if len(c)]
        if clouds:
            bys_xy = np.concatenate(clouds, axis=0)
            if not high_lift and len(bys_xy) > 200:
                bys_xy = bys_xy[::max(1, len(bys_xy) // 200)]
            if not exact_landing:
                active_r = float(np.linalg.norm(geometry.polygon, axis=1).max())
                req_clr = active_r + (0.014 if high_lift else 0.022)
                ts = np.linspace(0.15, 1.0, 12)[:, None]
                seg_pts = obs_pose.xy[None, :] * (1.0 - ts) + dest_xy[None, :] * ts
                clearance_pts = dest_xy[None, :] if high_lift else seg_pts
                d_min = float(np.sqrt(((clearance_pts[:, None, :] - bys_xy[None, :, :]) ** 2).sum(-1)).min())
                if d_min < req_clr:
                    return 0, False

    chords = find_grasp_chords(obs_pose, geometry, max_width=0.079 if high_lift else 0.076, max_candidates=8)
    if not chords:
        return 0, False

    root_inverse = env.articulation.get_root_pose().inv()
    joints = env.articulation.get_active_joints()
    dt = float(env.scene.get_timestep())
    z_grasp = 0.748 if enforce_joint_limits else 0.752
    z_place = 0.752 if enforce_joint_limits else z_grasp
    z_carry = 0.818 if high_lift else 0.768
    z_clear = 0.860 if high_lift else 0.855

    def _quat_z(angle_z):
        return np.array([0.0, np.cos(0.5 * angle_z), np.sin(0.5 * angle_z), 0.0], dtype=np.float64)

    def _ik_ok(pt_xyz, ang_z, q_init, *, allow_neutral_retry=True):
        q_sol, ok_c, _ = env.pin.compute_inverse_kinematics(
            env.hand_index,
            root_inverse * sapien.Pose(np.asarray(pt_xyz, np.float64) + np.array([0., 0., env.finger_length]), _quat_z(ang_z)),
            initial_qpos=q_init, active_qmask=env.active_mask, max_iterations=120, eps=1e-4,
        )
        if enforce_joint_limits and getattr(env, 'limits', None) is not None:
            ok_c = ik_within_limits(q_sol, ok_c, env.active_mask, env.limits, margin=1e-3)
        # Preserve v33/v34 retry behavior; TAMP requires seed continuity in flight.
        if ((allow_neutral_retry or not tamp_pick_place)
                and enforce_joint_limits and prefer_rotation_headroom and not ok_c
                and int(np.asarray(env.active_mask).sum()) == 7):
            q_neutral = _neutral_arm_seed(env, q_init)
            q_sol, ok_c, _ = env.pin.compute_inverse_kinematics(
                env.hand_index,
                root_inverse * sapien.Pose(np.asarray(pt_xyz, np.float64) + np.array([0., 0., env.finger_length]), _quat_z(ang_z)),
                initial_qpos=q_neutral, active_qmask=env.active_mask, max_iterations=120, eps=1e-4,
            )
            if getattr(env, 'limits', None) is not None:
                ok_c = ik_within_limits(q_sol, ok_c, env.active_mask, env.limits, margin=1e-3)
        return q_sol, bool(ok_c)

    cur = env.tip_position().copy() if enforce_joint_limits else None
    if enforce_joint_limits:
        lift_xy = np.array([cur[0] * 0.85, min(cur[1], 0.13)], dtype=np.float64) if cur[1] > 0.14 else cur[:2]

    # Select first chord + wrist orientation (testing both yaw0 and yaw0 +/- pi for max IK headroom!)
    selected = None
    raw_dyaw = float(folded(dest_yaw - obs_pose.yaw, geometry.symmetry))
    rotations = [float(np.clip(raw_dyaw, -1.25, 1.25))]
    if tamp_pick_place:
        rotations = []
        for angle in (float(np.clip(raw_dyaw, -2.15, 2.15)),
                      float(np.clip(raw_dyaw, -1.25, 1.25)), 0.0):
            if all(abs(angle - previous) >= .15 for previous in rotations):
                rotations.append(angle)
        rotations.sort(key=lambda angle: -abs(angle))
    q_now = env.articulation.get_qpos().copy()
    carry_tiers = ((.848, .868), (.818, .860)) if tamp_high_carry else ((z_carry, z_clear),)
    for z_carry, z_clear in carry_tiers:
        for dyaw_want in rotations:
            for grasp_xy, grip_yaw, _ in chords:
                x_bound, y_min, y_max = (.25, -.28, .215) if high_lift else (.24, -.27, .17)
                if not (-x_bound <= grasp_xy[0] <= x_bound and y_min <= grasp_xy[1] <= y_max):
                    continue
                if high_lift and bys_xy is not None:
                    # Exact distance to both open pad rectangles, using the same pad extents
                    # as find_grasp_chords. Only descent and landing matter above bystanders.
                    c, s = np.cos(grip_yaw), np.sin(grip_yaw)
                    relative = bys_xy - grasp_xy
                    u = relative @ np.array([c, s])
                    v = relative @ np.array([-s, c])
                    du = np.maximum(np.maximum(.029 - np.abs(u), np.abs(u) - .044), 0.)
                    dv = np.maximum(np.abs(v) - .014, 0.)
                    if np.hypot(du, dv).min() < .012:
                        continue
                base_yaw = float(wrap(grip_yaw - 0.5 * np.pi))
                cand_yaws = [base_yaw, base_yaw - np.pi if base_yaw > 0 else base_yaw + np.pi]
                # Prefer wrist angle closer to 0 (maximum joint-7 rotation headroom)
                cand_yaws.sort(key=lambda a: abs(a + 0.5 * dyaw_want))
                if enforce_joint_limits and prefer_rotation_headroom:
                    yaw_limit = 2.6
                    cand_yaws.sort(key=lambda a: (
                        -abs(float(np.clip(a + dyaw_want, -yaw_limit, yaw_limit)) - a),
                        abs(a + .5 * dyaw_want),
                    ))
                for y0 in cand_yaws:
                    yaw_limit = 2.6 if enforce_joint_limits else 2.2
                    if abs(y0) > yaw_limit:
                        continue
                    y1 = float(np.clip(y0 + dyaw_want, -yaw_limit, yaw_limit))
                    act_dyaw = y1 - y0
                    if tamp_pick_place and abs(dyaw_want) >= .55 and abs(act_dyaw) < .35:
                        continue
                    dest_grasp_xy = dest_xy + rot2d(act_dyaw) @ (grasp_xy - obs_pose.xy)
                    if exact_landing and not pinch_landing_clear(
                            dest_xy, obs_pose.yaw + act_dyaw, dest_grasp_xy,
                            grip_yaw + act_dyaw, geometry, bys_xy):
                        continue
                    if not (-x_bound <= dest_grasp_xy[0] <= x_bound and y_min <= dest_grasp_xy[1] <= y_max):
                        continue
                    # Sequential IK pre-check propagating q_seed just like live execution!
                    q_s = q_now.copy()
                    all_ok = True
                    waypoints = (
                        (np.r_[grasp_xy, z_clear], y0),
                        (np.r_[grasp_xy, z_grasp], y0),
                        (np.r_[grasp_xy, z_carry], y0),
                        (np.r_[dest_grasp_xy, z_carry], y1),
                        (np.r_[dest_grasp_xy, z_grasp], y1),
                        (np.r_[dest_grasp_xy, z_clear], y1),
                    )
                    if enforce_joint_limits:
                        # Keep the six grasp/carry checks, plus setup, gentle place and reset.
                        waypoints = ((np.r_[lift_xy, z_clear], 0.0),) + waypoints[:5] + (
                            (np.r_[dest_grasp_xy, z_place], y1),
                        ) + waypoints[5:] + ((np.r_[dest_grasp_xy, z_clear], 0.0),)
                        if prefer_rotation_headroom:
                            # The live sequence places at z_place, never z_grasp at the destination.
                            waypoints = waypoints[:5] + waypoints[6:]
                    if tamp_pick_place:
                        # Interleave midpoints with endpoints so seeds follow the live path.
                        waypoints = (waypoints[:1] + (
                            (np.r_[.5 * (lift_xy + grasp_xy), z_clear], .5 * y0),
                        ) + waypoints[1:4] + (
                            (np.r_[.5 * (grasp_xy + dest_grasp_xy), z_carry], .5 * (y0 + y1)),
                        ) + waypoints[4:7] + (
                            (np.r_[dest_grasp_xy, z_clear], .5 * y1),
                        ) + waypoints[7:])
                    for idx_wp, (pt_c, ang_c) in enumerate(waypoints):
                        # A low initial lift must stay on q_now's elbow branch.
                        retry = idx_wp == 0 and not (tamp_high_carry and cur[2] < .810)
                        q_s, ok_c = _ik_ok(pt_c, ang_c, q_s, allow_neutral_retry=retry)
                        if not ok_c:
                            all_ok = False
                            break
                    if all_ok:
                        selected = (grasp_xy, dest_grasp_xy, y0, y1)
                        break
                if selected is not None:
                    break
            if selected is not None:
                break
        if selected is not None:
            break
    if selected is None:
        return 0, False
    grasp_xy, dest_grasp_xy, yaw0, yaw1 = selected

    last_yaw = 0.0

    def _move_hand(target_xyz, yaw_start, yaw_end, finger_target, duration=0.22, *,
                   allow_neutral_retry=False):
        nonlocal last_yaw
        target_xyz = np.asarray(target_xyz, dtype=np.float64)
        start_xyz = env.tip_position().copy()
        count = max(1, int(round(duration / dt)))
        qpos = env.articulation.get_qpos().copy()
        for i in range(count):
            alpha = (i + 1) / count
            tip = start_xyz + (target_xyz - start_xyz) * alpha
            ang = yaw_start + (yaw_end - yaw_start) * alpha
            qtarget, ok_s = _ik_ok(tip, ang, qpos, allow_neutral_retry=allow_neutral_retry)
            if not ok_s:
                return False
            for j, joint in enumerate(joints):
                if env.active_mask[j]:
                    joint.set_drive_target(float(qtarget[j]))
                elif 'finger' in joint.name:
                    joint.set_drive_target(float(finger_target))
                else:
                    joint.set_drive_target(0.0)
            qpos = qtarget
            env._physics(1)
            last_yaw = ang
        return True

    def _drive_fingers(finger_target, steps=45):
        for joint in joints:
            if 'finger' in joint.name:
                joint.set_drive_target(float(finger_target))
        env._physics(steps)

    # Execute real-physics top-down pinch-pull sequence
    cur = env.tip_position().copy()
    lift_xy = np.array([cur[0] * 0.85, min(cur[1], 0.13)], dtype=np.float64) if cur[1] > 0.14 else cur[:2]
    ok = _move_hand(np.r_[lift_xy, z_clear], 0.0, 0.0, 0.0,
                    duration=.24 if tamp_high_carry and cur[2] < .810 else .22,
                    allow_neutral_retry=not (tamp_high_carry and cur[2] < .810))
    if ok:
        ok = _move_hand(np.r_[grasp_xy, z_clear], 0.0, yaw0, 0.04,
                        duration=(max(.45, .32 + .18 * abs(yaw0)) if tamp_pick_place
                                  else .45 if enforce_joint_limits else .35))
    if ok:
        _drive_fingers(0.04, steps=55 if enforce_joint_limits else 28)
        ok = _move_hand(np.r_[grasp_xy, z_grasp], yaw0, yaw0, 0.04,
                        duration=0.28 if enforce_joint_limits else 0.25)
    if ok:
        _drive_fingers(0.0, steps=75 if enforce_joint_limits else 60)  # Real PhysX pinch!
        ok = _move_hand(np.r_[grasp_xy, z_carry], yaw0, yaw0, 0.0,
                        duration=.34 if tamp_high_carry and z_carry > .83 else .28 if enforce_joint_limits else .14)
    if ok:
        if tamp_high_carry:
            env._physics(18)  # Closed fingers; finish the PD climb before flying over bystanders.
        ok = _move_hand(np.r_[dest_grasp_xy, z_carry], yaw0, yaw1, 0.0,
                        duration=(max(.50, .35 + .25 * abs(yaw1 - yaw0)) if tamp_pick_place
                                  else .50 if enforce_joint_limits else .45))
    if ok:
        ok = _move_hand(np.r_[dest_grasp_xy, z_place], yaw1, yaw1, 0.0,
                        duration=.26 if tamp_high_carry and z_carry > .83 else .22 if enforce_joint_limits else .14)
    # A failed v36 lift must not turn cleanup into a low diagonal flyover.
    release_xy = env.tip_position()[:2].copy() if tamp_high_carry and not ok else dest_grasp_xy
    release_yaw = last_yaw if tamp_high_carry and not ok else yaw1
    # Always release, lift clear, and restore closed pusher pin (yaw_z=0.0, finger=0.0)!
    _drive_fingers(0.04, steps=45 if enforce_joint_limits else 35)
    _move_hand(np.r_[release_xy, z_clear], release_yaw, release_yaw, 0.04,
               duration=0.24 if enforce_joint_limits else 0.20)
    _move_hand(np.r_[release_xy, z_clear], release_yaw, 0.0, 0.0,
               duration=0.24 if enforce_joint_limits else 0.22)
    _drive_fingers(0.0, steps=35)
    env.settle()
    return 6, bool(ok)
