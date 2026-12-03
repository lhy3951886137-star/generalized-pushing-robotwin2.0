"""Two-layer Safety Shield for multi-object pushing (v4: Active-Trajectory 4A Shield + Swept Footprint).

Layer 1 (Geometric & Swept-Object Shield, <1ms, always active in multi-object mode):
  - Tip-vs-bystander cloud proximity check (16mm margin at low z).
  - Active-object swept-push polygon collision check along estimated translation stroke.

Layer 2 (Active-Trajectory PointWorld 4A Physical Safety Shield, optional `--shield-4a`):
  - Frozen PointWorld 4A NEVER ranks or controls single-object pushing.
  - In multi-object scenes, activates ONLY when a bystander is within `trigger_radius` (13cm)
    of the active object.
  - Why Active-Trajectory instead of reading `future[:, bys_mask]`:
      Empirical diagnostics on v2/v3 proved that because PointWorld 4A (`scale-4a-v1`) was
      fine-tuned exclusively on single-object pushes, its PTv3 global self-attention bleeds
      19–53mm of hallucinated motion onto bystander points whenever the gripper moves (causing
      48–63% false vetoes even with hold-differencing), while its predicted ACTIVE object
      motion & Z-lift (`p50=0.33mm`) are clean and accurate.
  - Therefore, Layer 2 enforces `motion_contact` prior on `obj_mask`, projects 4A's predicted
    active-object motion onto a clean planar rigid transform `(R, t)` via SVD (capturing
    off-center torque rotational arm-swing that translation-only heuristics miss!), and vetoes
    ONLY when:
      (a) 4A's predicted rigid active-object trajectory penetrates within `penetration_m` (8mm)
          of stationary bystander points (`scene0[bys_mask]`) while strictly reducing clearance
          by >= 2mm on >= 3 bystander points; OR
      (b) 4A predicts unstable vertical lift/flip (`active_lift_p95_m > 15mm`).
"""
from pathlib import Path
import numpy as np


def geometric_bystander_collision(paths, bystanders, commands, margin=.016, z_limit=.795):
    """True for each candidate path whose tip enters `margin` of any bystander cloud at low z."""
    paths = np.asarray(paths, np.float64)
    if not bystanders:
        return np.zeros(len(paths), dtype=bool)
    clouds = [np.asarray(c, np.float64) for c in bystanders if len(c)]
    if not clouds:
        return np.zeros(len(paths), dtype=bool)
    all_bystanders = np.concatenate(clouds, axis=0)
    prefix = paths[:, :commands + 1]
    mids = .5 * (prefix[:, :-1] + prefix[:, 1:])
    pts = np.concatenate([prefix, mids], axis=1)
    low = pts[:, :, 2] < z_limit
    blocked = np.zeros(len(paths), dtype=bool)
    margin2 = margin * margin
    for i in range(len(paths)):
        active_pts = pts[i, low[i]]
        if not len(active_pts):
            continue
        diff = active_pts[:, None, :] - all_bystanders[None, :, :]
        d2 = (diff * diff).sum(-1)
        if float(d2.min()) < margin2:
            blocked[i] = True
    return blocked


def swept_object_bystander_collision(paths, active_pose, geometry, bystanders, commands, clearance=.008):
    """Exact first-order polygon sweep check: does a low contact push drive the active object into a bystander?"""
    from pointworld_robotwin_v2.geometry import Pose
    paths = np.asarray(paths, np.float64)
    if not bystanders:
        return np.zeros(len(paths), dtype=bool)
    clouds = [np.asarray(c, np.float64) for c in bystanders if len(c)]
    if not clouds:
        return np.zeros(len(paths), dtype=bool)
    bys_xy = np.concatenate(clouds, axis=0)[:, :2]
    bys_xy = bys_xy[::max(1, len(bys_xy) // 160)]
    d0 = np.asarray(geometry.distance(active_pose.local(bys_xy)), np.float64)
    blocked = np.zeros(len(paths), dtype=bool)
    for i in range(len(paths)):
        pref = paths[i, :commands + 1]
        low_mask = pref[:, 2] < .778
        if low_mask.sum() < 2:
            continue
        low_pts = pref[low_mask]
        dists = np.asarray(geometry.distance(active_pose.local(low_pts[:, :2])), np.float64)
        if float(dists.min()) > .022:
            continue
        stroke = low_pts[-1, :2] - low_pts[0, :2]
        slen = float(np.linalg.norm(stroke))
        if slen < .004:
            continue
        to_obj = active_pose.xy - low_pts[0, :2]
        if float(np.dot(stroke, to_obj)) <= 0.:
            continue
        for frac in (.35, .70, 1.0):
            shifted_pose = Pose(active_pose.xy + (frac * .75) * stroke, active_pose.yaw)
            d_frac = np.asarray(geometry.distance(shifted_pose.local(bys_xy)), np.float64)
            if bool(((d_frac < clearance) & (d_frac < d0 - .001)).any()):
                blocked[i] = True
                break
    return blocked


def bystander_near_active(active_cloud, bystanders, trigger_radius=.13):
    """True if any bystander point is within `trigger_radius` (XY) of the active object."""
    if not bystanders:
        return False
    clouds = [np.asarray(c, np.float64) for c in bystanders if len(c)]
    if not clouds:
        return False
    a = np.asarray(active_cloud, np.float64)[:, :2]
    b = np.concatenate(clouds, axis=0)[:, :2]
    a = a[::max(1, len(a) // 128)]
    b = b[::max(1, len(b) // 256)]
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return bool(float(d2.min()) < trigger_radius * trigger_radius)


def rigid_active_bystander_penetration(src_xy, dst_xy, bys_xy, penetration_m=.008, min_closer_m=.002, min_pts=3):
    """Project `src_xy -> dst_xy` to a 2D planar rigid transform (R, t) and test swept penetration into `bys_xy`.

    Pure torch (CPU/CUDA). Returns `(penetrated: bool, min_pred_dist_m: float, pred_theta_deg: float, pred_trans_mm: float, risk_m: float)`.
    """
    import torch
    if len(src_xy) < 4 or len(bys_xy) == 0:
        return False, 1.0, 0.0, 0.0, 0.0
    src_mean = src_xy.mean(0)
    dst_mean = dst_xy.mean(0)
    src_c = src_xy - src_mean
    dst_c = dst_xy - dst_mean
    u, _, vh = torch.linalg.svd(src_c.T @ dst_c)
    rot2 = vh.T @ u.T
    if torch.linalg.det(rot2) < 0:
        vh = vh.clone()
        vh[-1] *= -1
        rot2 = vh.T @ u.T
    theta = torch.atan2(rot2[1, 0], rot2[0, 0])
    trans = dst_mean - src_mean
    # Subsample for fast exact distance checks
    s_step = max(1, len(src_xy) // 192)
    b_step = max(1, len(bys_xy) // 256)
    src_sub = src_xy[::s_step]
    src_c_sub = src_c[::s_step]
    bys_sub = bys_xy[::b_step]
    d0 = torch.cdist(src_sub, bys_sub).amin(dim=0)  # (M_bys,)

    penetrated = False
    worst_dist = float(d0.min().item())
    max_risk = 0.0
    for frac in (0.5, 1.0):
        ang = theta * frac
        ca, sa = torch.cos(ang), torch.sin(ang)
        rot_f = torch.stack([torch.stack([ca, -sa]), torch.stack([sa, ca])])
        pts_f = src_c_sub @ rot_f.T + src_mean + trans * frac
        d_f = torch.cdist(pts_f, bys_sub).amin(dim=0)
        closer = (d_f < d0 - min_closer_m)
        hit = closer & (d_f < penetration_m)
        if int(hit.sum().item()) >= min_pts:
            penetrated = True
            hit_min = float(d_f[hit].min().item())
            worst_dist = min(worst_dist, hit_min)
            max_risk = max(max_risk, penetration_m - hit_min)
        elif bool(closer.any()):
            worst_dist = min(worst_dist, float(d_f[closer].min().item()))
    theta_deg = float(torch.rad2deg(theta).item())
    trans_mm = float(torch.linalg.norm(trans).item() * 1000.0)
    return penetrated, worst_dist, theta_deg, trans_mm, max_risk


class PointWorldSafetyShield:
    """Physics-grounded Active-Trajectory PointWorld 4A collision & stability veto."""

    def __init__(self, checkpoint, delta, output=None, batch_size=2,
                 penetration_m=.008, active_lift_m=.015, hard_risk_m=.008,
                 contact_radius_m=.014, trigger_radius=.13):
        import sys
        import torch
        pw_runtime = Path.home() / 'pointworld-robotwin/PointWorld-runtime'
        pw_vendor = Path.home() / 'pointworld-robotwin/pointworld-vendor'
        for p in (pw_vendor, pw_runtime):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from pointworld_robotwin_train.benchmark import ObservedContactDynamics
        from pointworld_robotwin_train.finetune import load_delta
        self.torch = torch
        load_dir = Path(output) / 'shield4a-load' if output is not None else Path('/tmp/pw-shield4a-load')
        self.model = ObservedContactDynamics(
            pw_runtime, str(checkpoint), load_dir, batch_size=batch_size,
        )
        load_delta(self.model, Path(delta))
        self.model.model.eval().requires_grad_(False)
        self.penetration_m = float(penetration_m)
        self.active_lift_m = float(active_lift_m)
        self.hard_bystander_diff_m = float(hard_risk_m)
        self.contact_radius_m = float(contact_radius_m)
        self.trigger_radius = float(trigger_radius)
        self.queries = 0
        self.vetoes = 0

    def evaluate(self, paths, tip, commands, scene, robot, normals, base):
        """Return (vetoed_bool_array, risk_m_array, diagnostics_list) via 4A active-object rigid sweep."""
        torch = self.torch
        paths = np.asarray(paths, np.float32)
        n = len(paths)
        if n == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64), []
        self.queries += 1
        self.model.observe(scene, robot, normals, base)

        c = min(int(commands), 10)
        chunk_paths = np.zeros((n, 11, 3), np.float32)
        chunk_paths[:, 0] = tip
        chunk_paths[:, 1:c + 1] = paths[:, 1:c + 1]
        chunk_paths[:, c + 1:] = paths[:, c:c + 1]

        tip_t = self.model.tensor(tip)
        paths_t = self.model.tensor(chunk_paths)
        obj_mask = self.model.object_mask
        has_obj = bool(obj_mask.any())
        base_rot = self.model.base_rotation

        # Use ONLY actual bystander objects from `scene['bystanders']` (excludes table surface points!)
        bys_clouds = [np.asarray(b, np.float32) for b in scene.get('bystanders', []) if len(b)]
        has_bys = bool(bys_clouds)
        active0_m = self.model.scene0[obj_mask]
        # Convert both active0 and predicted active endpoints to true world coordinates for exact comparison with bys0_w
        active0_w = (active0_m + self.model.shift) @ base_rot.T + self.model.base_translation
        bys0_w = self.model.tensor(np.concatenate(bys_clouds, axis=0)) if has_bys else active0_w[:0]

        # Contact prior: check if swept robot gripper comes within contact_radius_m of active object
        delta_all = (paths_t[:, :c + 1] - tip_t) @ base_rot
        robot_all = self.model.robot0[None, None, ::2] + delta_all[:, :, None]  # (n, c+1, R/2, 3)
        obj_stride = max(1, len(active0_m) // 256)
        contact_mask = np.zeros(n, dtype=bool)
        if has_obj:
            min_tip_dist = torch.cdist(
                robot_all.reshape(n, -1, 3),
                active0_m[None, ::obj_stride].expand(n, -1, -1),
            ).amin(dim=(1, 2))
            contact_mask = (min_tip_dist < self.contact_radius_m).cpu().numpy()

        # Run frozen PointWorld 4A ONLY on candidates that actually contact the active object!
        contact_ids = np.flatnonzero(contact_mask)
        pred_endpoints = {}
        if len(contact_ids):
            with torch.inference_mode():
                for start in range(0, len(contact_ids), self.model.batch_size):
                    sub_ids = contact_ids[start:start + self.model.batch_size]
                    sub = paths_t[sub_ids]
                    b = len(sub)
                    scene0 = self.model.scene0[None].expand(b, -1, -1).clone()
                    normal0 = self.model.scene_normals[None].expand(b, -1, -1).clone()
                    delta_tip = (sub - tip_t) @ base_rot
                    robot_flow = self.model.robot0[None, None] + delta_tip[:, :, None]
                    future = self.model._chunk(scene0, robot_flow, normal0)
                    end_obj_w = (future[:, c, obj_mask] + self.model.shift) @ base_rot.T + self.model.base_translation
                    for local_j, idx in enumerate(sub_ids):
                        pred_endpoints[int(idx)] = end_obj_w[local_j]

        vetoed = np.zeros(n, dtype=bool)
        risk_arr = np.zeros(n, dtype=np.float64)
        diags = []
        for idx in range(n):
            if not contact_mask[idx] or not has_obj:
                diags.append(dict(
                    contact=False, penetrated=False, min_pred_dist_mm=999.0,
                    pred_theta_deg=0.0, pred_trans_mm=0.0, active_lift_p95_mm=0.0, vetoed=False,
                ))
                continue
            pred_w = pred_endpoints[idx]
            active_lift = float(torch.quantile(pred_w[:, 2] - active0_w[:, 2], .95).item())
            penetrated, min_dist, theta_deg, trans_mm, pen_risk = (
                rigid_active_bystander_penetration(
                    active0_w[:, :2], pred_w[:, :2], bys0_w[:, :2],
                    penetration_m=self.penetration_m,
                )
                if has_bys else (False, 1.0, 0.0, 0.0, 0.0)
            )
            lift_bad = active_lift > self.active_lift_m
            bad = bool(penetrated or lift_bad)
            risk_m = float(pen_risk + max(0.0, active_lift - self.active_lift_m))
            vetoed[idx] = bad
            risk_arr[idx] = risk_m
            if bad:
                self.vetoes += 1
            diags.append(dict(
                contact=True,
                penetrated=bool(penetrated),
                min_pred_dist_mm=round(min_dist * 1000.0, 2),
                pred_theta_deg=round(theta_deg, 1),
                pred_trans_mm=round(trans_mm, 1),
                active_lift_p95_mm=round(active_lift * 1000.0, 2),
                vetoed=bool(bad),
            ))
        return vetoed, risk_arr, diags
