"""Strict SE(2)-invariant object-frame features with multi-scale fine signals and 1-step history.

Everything the policy sees is expressed in the frame of the student's own RGB-D
registered object pose:
  - observed cloud in object frame (256, 3)
  - known goal CAD cloud in object frame (256, 3)
  - 32-dim local-relative state vector:
      [0:5]   coarse goal error: goal_local_xy/0.1, sin(k*delta), cos(k*delta), delta/0.5
      [5:8]   zoomed fine-phase goal error: tanh(goal_local_xy/0.015), tanh(delta/0.12)
      [8:15]  tip geometry: tip_local_xy/0.1, (tip_z-TOP)/0.05, gap/0.05, tanh(gap/0.015), away_xy
      [15:21] contract & memory flags: coverage, fine, cmd==3, fine_step/0.02, rotation, stagnant/3
      [21:28] 1-step student observation history (pure RGB-D + tip, no GT):
              has_prev, tanh(prev_obj_dxy_local/0.02), tanh(prev_obj_dyaw/0.20),
              tanh(prev_tip_dxy_local/0.04), tanh(prev_tip_dz/0.02)
      [28:32] clipped object-frame wall clearances along local (+x, -x, +y, -y), saturating at 1.0
              in the interior (>8cm from table edges) so interior states are 100% SE(2)-invariant.
Simulator ground-truth poses NEVER enter here.
"""
import numpy as np

TOP = .7705
STATE_DIM = 32
BYSTANDER_SECTORS = 8
STATE_DIM_BYSTANDER = 40
CLOUD_POINTS = 256
HORIZON = 6
TABLE_BOUNDS = (-.25, .25, -.30, .22)  # xmin, xmax, ymin, ymax matching shapes.TABLE_REGION


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def folded(angle, order):
    return float(wrap(angle * order)) / order


def phase(geometry, goal, pose, control):
    """Cadence and step caps of the adaptive contract, from the registered pose only."""
    coverage = float((geometry.distance(pose.local(goal.world(geometry.samples))) <= 0).mean())
    yaw_error = abs(folded(pose.yaw - goal.yaw, geometry.symmetry))
    fine = bool(np.linalg.norm(pose.xy - goal.xy) < .04 and yaw_error < .4)
    fine |= bool(coverage >= control.servo_coverage and yaw_error < control.servo_yaw_radians)
    if coverage >= control.short_prefix_coverage:
        fine = True
    return dict(
        coverage=coverage,
        yaw_error=yaw_error,
        fine=fine,
        fine_step=float(control.fine_limit(coverage)),
        commands=int(control.execution_commands(coverage, fine)),
    )


class Memory:
    """Student-only hysteresis & 1-step observation delta between decisions."""

    def __init__(self, symmetry):
        self.symmetry = symmetry
        self.rotation = False
        self.stagnant = 0
        self.previous = None
        self.has_prev = False
        self.prev_obj_local = np.zeros(3, np.float64)   # dx_local, dy_local, dyaw
        self.prev_tip_local = np.zeros(3, np.float64)   # dtip_x_local, dtip_y_local, dtip_z

    def update(self, tip, pose, coverage, yaw_error):
        self.rotation = bool(yaw_error > (np.pi / 6 if self.rotation else np.pi / 3))
        tip = np.asarray(tip, float)
        state = np.r_[tip, pose.xy, pose.yaw, coverage]
        if self.previous is not None:
            old = self.previous
            unchanged = (
                np.linalg.norm(state[:3] - old[:3]) < .003
                and np.linalg.norm(state[3:5] - old[3:5]) < .0015
                and abs(folded(state[5] - old[5], self.symmetry)) < .03
                and abs(state[6] - old[6]) < .005
            )
            self.stagnant = self.stagnant + 1 if unchanged else 0
            # Express last-step object & tip motion in the CURRENT object frame (SE(2)-invariant!)
            inv_rot = rotation(pose.yaw).T
            d_obj_xy = inv_rot @ (pose.xy - old[3:5])
            d_obj_yaw = folded(pose.yaw - old[5], self.symmetry)
            d_tip_xy = inv_rot @ (tip[:2] - old[:2])
            d_tip_z = tip[2] - old[2]
            self.has_prev = True
            self.prev_obj_local = np.array([d_obj_xy[0], d_obj_xy[1], d_obj_yaw], np.float64)
            self.prev_tip_local = np.array([d_tip_xy[0], d_tip_xy[1], d_tip_z], np.float64)
        else:
            self.has_prev = False
            self.prev_obj_local = np.zeros(3, np.float64)
            self.prev_tip_local = np.zeros(3, np.float64)
        self.previous = state


def nearest_boundary(geometry, local_xy):
    relative = np.asarray(local_xy, float) - geometry.polygon
    ratio = np.clip((relative * geometry.edges).sum(-1) / geometry.edge_sq, 0, 1)
    offsets = np.asarray(local_xy, float) - (geometry.polygon + ratio[:, None] * geometry.edges)
    return offsets[int(np.argmin(np.linalg.norm(offsets, axis=1)))]


def wall_clearances(pose, scale=.08):
    """Clipped distance to table rectangle along object's local (+x, -x, +y, -y) rays."""
    xmin, xmax, ymin, ymax = TABLE_BOUNDS
    x, y = float(pose.xy[0]), float(pose.xy[1])
    basis = rotation(pose.yaw)
    rays = (basis[:, 0], -basis[:, 0], basis[:, 1], -basis[:, 1])
    out = []
    for dx, dy in rays:
        t = scale
        if dx > 1e-6:
            t = min(t, (xmax - x) / dx)
        elif dx < -1e-6:
            t = min(t, (xmin - x) / dx)
        if dy > 1e-6:
            t = min(t, (ymax - y) / dy)
        elif dy < -1e-6:
            t = min(t, (ymin - y) / dy)
        out.append(float(np.clip(t / scale, 0., 1.)))
    return out


def state_vector(geometry, goal, pose, tip, info, memory):
    order = geometry.symmetry
    delta = folded(goal.yaw - pose.yaw, order)
    goal_local = pose.local(goal.xy)
    tip_local = pose.local(np.asarray(tip, float)[:2])
    offset = nearest_boundary(geometry, tip_local)
    length = float(np.linalg.norm(offset))
    away = offset / length if length > 1e-6 else np.zeros(2)
    gap = float(geometry.distance(tip_local))
    walls = wall_clearances(pose)
    return np.array([
        # [0:5] coarse goal error in object frame
        goal_local[0] / .1,
        goal_local[1] / .1,
        np.sin(order * delta),
        np.cos(order * delta),
        delta / .5,
        # [5:8] zoomed fine-phase error (high SNR in the last 1cm!)
        np.tanh(goal_local[0] / .015),
        np.tanh(goal_local[1] / .015),
        np.tanh(delta / .12),
        # [8:15] tip geometry in object frame
        tip_local[0] / .1,
        tip_local[1] / .1,
        (float(tip[2]) - TOP) / .05,
        gap / .05,
        np.tanh(gap / .015),
        away[0],
        away[1],
        # [15:21] contract & memory flags
        info['coverage'],
        float(info['fine']),
        float(info['commands'] == 3),
        info['fine_step'] / .02,
        float(memory.rotation),
        min(memory.stagnant, 3) / 3.,
        # [21:28] 1-step student observation history in current object frame
        float(memory.has_prev),
        np.tanh(memory.prev_obj_local[0] / .02),
        np.tanh(memory.prev_obj_local[1] / .02),
        np.tanh(memory.prev_obj_local[2] / .20),
        np.tanh(memory.prev_tip_local[0] / .04),
        np.tanh(memory.prev_tip_local[1] / .04),
        np.tanh(memory.prev_tip_local[2] / .02),
        # [28:32] clipped wall clearances (1.0 everywhere in interior)
        walls[0], walls[1], walls[2], walls[3],
    ], np.float32)


def resample(points, count, rng):
    points = np.asarray(points)
    if len(points) == 0:
        raise ValueError('Empty observed object cloud')
    if len(points) >= count:
        index = rng.choice(len(points), count, replace=False)
    else:
        index = np.r_[np.arange(len(points)), rng.choice(len(points), count - len(points))]
    return points[index]


def object_frame(points, pose):
    points = np.asarray(points, np.float64)
    return np.column_stack([pose.local(points[:, :2]), points[:, 2] - TOP]).astype(np.float32)


def goal_cloud(geometry, goal):
    xy = goal.world(geometry.samples[np.linspace(0, len(geometry.samples) - 1, CLOUD_POINTS, dtype=int)])
    return np.column_stack([xy, np.full(CLOUD_POINTS, .771)])


def action_scale(fine):
    return .01 if fine else .02


def encode_chunk(commands, tip, pose, fine):
    """Executed command targets -> per-command displacements in the object frame."""
    commands = np.asarray(commands, np.float64).reshape(-1, 3)
    steps = np.diff(np.vstack([np.asarray(tip, np.float64), commands]), axis=0)[:HORIZON]
    target = np.zeros((HORIZON, 3), np.float32)
    mask = np.zeros(HORIZON, bool)
    scale = action_scale(fine)
    target[:len(steps), :2] = (steps[:, :2] @ rotation(pose.yaw)) / scale
    target[:len(steps), 2] = steps[:, 2] / scale
    mask[:len(steps)] = True
    return target, mask


def decode_chunk(values, tip, pose, fine):
    """Inverse of encode_chunk for any leading batch shape: world command targets."""
    values = np.asarray(values, np.float64) * action_scale(fine)
    steps = np.concatenate([values[..., :2] @ rotation(pose.yaw).T, values[..., 2:]], -1)
    return np.asarray(tip, np.float64) + np.cumsum(steps, axis=-2)


def bystander_sector_clearances(geometry, pose, bystanders, n_sectors=8, scale=.14):
    """Boundary clearance in object-frame sectors, using RGB-D clouds only."""
    out = np.ones(n_sectors, dtype=np.float32)
    if bystanders is None or len(bystanders) == 0:
        return out
    clouds = [np.asarray(c, dtype=np.float64)[:, :2] for c in bystanders if len(c)]
    if not clouds:
        return out
    loc = pose.local(np.concatenate(clouds))
    clr = np.maximum(0., np.asarray(geometry.distance(loc), dtype=np.float64))
    ang = np.arctan2(loc[:, 1], loc[:, 0])
    width = 2 * np.pi / n_sectors
    sectors = np.floor(((ang + width / 2) % (2 * np.pi)) / width).astype(int) % n_sectors
    for k in range(n_sectors):
        if np.any(sectors == k):
            out[k] = float(np.clip(clr[sectors == k].min() / scale, 0., 1.))
    return out


def make_sample(geometry, goal, pose, tip, points, info, memory, rng, commands=None,
                bystanders=None, include_bystander_sectors=False):
    """One decision state as the policy sees it; `commands` adds the supervised chunk."""
    row = dict(
        cloud=object_frame(resample(points, CLOUD_POINTS, rng), pose),
        goal=object_frame(goal_cloud(geometry, goal), pose),
        state=state_vector(geometry, goal, pose, tip, info, memory),
        fine=np.bool_(info['fine']),
        commands=np.int16(info['commands']),
        coverage=np.float32(info['coverage']),
        stagnant=np.int16(memory.stagnant),
        tip=np.asarray(tip, np.float32),
        pose=np.r_[pose.xy, pose.yaw].astype(np.float32),
        goal_pose=np.r_[goal.xy, goal.yaw].astype(np.float32),
    )
    if include_bystander_sectors:
        row['state'] = np.concatenate([
            row['state'], bystander_sector_clearances(geometry, pose, bystanders),
        ]).astype(np.float32)
    if commands is not None:
        row['target'], row['mask'] = encode_chunk(commands, tip, pose, info['fine'])
    return row


def legalize(targets, tip, planner, pose, commands):
    """Workspace clipping and step caps of the controller; only the executed prefix moves."""
    targets = np.asarray(targets, np.float32)
    start = np.broadcast_to(np.asarray(tip, np.float32), (len(targets), 1, 3))
    paths = np.concatenate([start, targets], 1)
    paths = np.concatenate([paths, np.repeat(paths[:, -1:], planner.horizon - HORIZON, 1)], 1)
    paths[:, :, 0] = np.clip(paths[:, :, 0], -.29, .29)
    paths[:, :, 1] = np.clip(paths[:, :, 1], -.33, .23)
    paths[:, 1:, 2] = np.clip(paths[:, 1:, 2], .755, .84)
    paths = planner.legal_paths(paths, pose)
    paths[:, commands + 1:] = paths[:, commands:commands + 1]
    return paths


def modal_order(prefixes, radius):
    """Samples ordered by local mode density, then centrality (never averaging modes)."""
    paths = np.asarray(prefixes, float)
    distances = np.sqrt(np.mean(np.sum((paths[:, None] - paths[None]) ** 2, axis=-1), axis=-1))
    neighbors = distances <= radius
    support = neighbors.sum(-1)
    local = (distances * neighbors).sum(-1) / support
    return np.lexsort((np.arange(len(paths)), local, -support))
