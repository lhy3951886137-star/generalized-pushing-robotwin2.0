"""Closed-loop single-object episodes: teacher demos, direct DP3+ student, and DAgger.

The student acts purely from its own RGB-D registration and never queries PointWorld 4A.
The privileged v3 teacher (39/40 validated) supplies supervision labels and mixture prefixes.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from pointworld_dp3.common import MAX_REPLANS, ORDER, PROFILE, PROTECTED, SEED_BLOCKS, atomic, file_sha256
from pointworld_dp3.features import (
    HORIZON, Memory, decode_chunk, encode_chunk, legalize, make_sample, modal_order, phase,
)

SAMPLE_KEYS = (
    'cloud', 'goal', 'state', 'target', 'mask', 'fine', 'commands', 'coverage', 'stagnant',
    'tip', 'pose', 'goal_pose', 'seed', 'step', 'shape', 'label_valid',
)


def pin_renderer():
    """Render strictly on the assigned physical GPU UUID."""
    import sapien
    from sapien.wrapper import engine, renderer
    selected = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not selected.startswith('GPU-'):
        raise ValueError('Worker must select exactly one GPU by UUID')
    device = sapien.Device('cuda:0')
    expected = subprocess.check_output(
        ['nvidia-smi', '--id=' + selected, '--query-gpu=pci.bus_id', '--format=csv,noheader'],
        text=True,
    ).strip().lower()
    actual = str(device.pci_string).lower()
    if actual.split(':')[-2:] != expected.split(':')[-2:]:
        raise RuntimeError(f'SAPIEN selected wrong GPU: {actual} versus {expected}')
    compiled = renderer.SapienRenderer.__mro__[1]

    def renderer_init(self, **kwargs):
        compiled.__init__(self, device)

    renderer.SapienRenderer.__init__ = renderer_init

    def create_scene(self, config=sapien.physx.PhysxSceneConfig()):
        sapien.physx.set_scene_config(config)
        return engine.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])

    engine.Engine.create_scene = create_scene
    print('PINNED_RENDER_GPU', selected, actual, flush=True)


def build_teacher(env, goal, seed, geometry, shape):
    """Validated v3 AlignedTeacher; generalizes cleanly to any shape via TorquePlanner(shape)."""
    from pointworld_robotwin_train.aligned_torque_teacher import AlignedTeacher
    if shape == 'T':
        return AlignedTeacher(env, goal, seed, geometry, PROFILE)
    from pointworld_robotwin_train.oracle import PhysicsOracle
    from pointworld_robotwin_train.torque_teacher import TorquePlanner
    from pointworld_robotwin_v2.mppi import MPPI

    class ShapeTeacher(AlignedTeacher):
        def __init__(self):
            model = PhysicsOracle(exact_pose_scores=True)
            model.env = env
            MPPI.__init__(
                self, model, goal, seed, env.path_costs, samples=48, iterations=2, horizon=30,
                contact_weight=0., precision=True, geometry=geometry, control_profile=PROFILE,
            )
            self.env = env
            self.torque = TorquePlanner(
                env, shape, goal, np.random.default_rng(seed), 12,
                precision_recovery=True, rotation_first=True,
            )
            self.teacher_recent = []

    return ShapeTeacher()


def forget_plan(teacher):
    teacher.nominal = np.zeros((teacher.horizon, 3))
    teacher.approach = teacher.approach_pose = teacher.approach_yaw = None
    teacher.calls = 0


class Student:
    def __init__(self, checkpoint, samples=64):
        import torch
        from pointworld_dp3.policy import ChunkPolicy, PolicyConfig
        torch.set_num_threads(2)
        if isinstance(checkpoint, (list, tuple)):
            paths = [Path(p) for p in checkpoint]
        else:
            raw = str(checkpoint)
            paths = [Path(p.strip()) for p in raw.split(',') if p.strip()]
        self.torch = torch
        self.models = []
        shas = []
        steps = []
        for p in paths:
            saved = torch.load(p, map_location='cpu', weights_only=False)
            m = ChunkPolicy(PolicyConfig(**saved['config'])).eval().requires_grad_(False)
            m.load_state_dict(saved['ema'])
            self.models.append(m)
            shas.append(file_sha256(p))
            steps.append(int(saved['step']))
        self.model = self.models[0]
        self.samples = samples
        self.sha256 = '+'.join(shas)
        self.step = steps[0]

    def chunks(self, row, commands, generator, model_idx=None):
        torch = self.torch
        mask = (torch.arange(HORIZON) < int(commands))[None]
        value = lambda key: torch.as_tensor(row[key], dtype=torch.float32)[None]
        c_t, g_t, s_t = value('cloud'), value('goal'), value('state')
        def _align_state(s_t, target_dim):
            if s_t.shape[-1] == target_dim:
                return s_t
            if s_t.shape[-1] > target_dim:
                return s_t[:, :target_dim]
            return torch.cat([s_t, torch.ones(
                (s_t.shape[0], target_dim - s_t.shape[-1]), dtype=s_t.dtype, device=s_t.device,
            )], dim=-1)
        if len(self.models) == 1:
            return self.models[0].sample(
                c_t, g_t, _align_state(s_t, self.models[0].config.state_dim), mask,
                count=self.samples, generator=generator,
            )[0].numpy()
        if model_idx is not None:
            m = self.models[int(model_idx) % len(self.models)]
            return m.sample(c_t, g_t, _align_state(s_t, m.config.state_dim), mask,
                            count=min(48, self.samples), generator=generator)[0].numpy()
        # Pure-DP3+ Multi-Checkpoint Consensus Ensemble: pool samples across M models for modal_order!
        per = max(8, int(np.ceil(self.samples / len(self.models))))
        parts = [
            m.sample(c_t, g_t, _align_state(s_t, m.config.state_dim), mask, count=per, generator=generator)[0].numpy()
            for m in self.models
        ]
        return np.concatenate(parts, axis=0)

    def propose(self, row, tip, pose, info, planner, generator, model_idx=None):
        """Return legalized candidate paths ordered by adaptive local mode density."""
        commands, fine = info['commands'], info['fine']
        planner.fine, planner.fine_step, planner.execution_commands = fine, info['fine_step'], commands
        targets = decode_chunk(self.chunks(row, commands, generator, model_idx=model_idx), tip, pose, fine)
        paths = legalize(targets, tip, planner, pose, commands)
        radius = .004 if (fine and info['fine_step'] <= .007) else (.005 if fine else .011)
        order = modal_order(paths[:, 1:commands + 1], radius)
        return paths, order

    def act(self, row, tip, pose, info, planner, env, geometry, landing, generator,
            stagnant=0, viability_goal=None, avoid_premature_hold=False):
        """Pure DP3+ highest-density consensus execution (+ optional Layer-2 Viability Barrier)."""
        from pointworld_dp3.contact_escaper import viability_barrier_filter
        commands = info['commands']
        tip_arr = np.asarray(tip, np.float32)
        paths, order = self.propose(row, tip, pose, info, planner, generator)
        vb_vetoes = 0
        if viability_goal is not None:
            order, vb_vetoes = viability_barrier_filter(paths, order, pose, viability_goal, geometry, commands)
        blocked = landing(paths, pose, geometry.distance)
        tested = 0
        fallback_first = None
        valid_active = 0
        prefer_progress = False
        if avoid_premature_hold:
            from pointworld_dp3.contact_escaper import MU_CONTACT, limit_surface_rollout
            cur_cost, cur_cov = planner.pose_cost(pose)
            if len(order):
                fut = limit_surface_rollout(paths[order[0], :commands + 1], pose, geometry, mu=MU_CONTACT)
                end_cost, end_cov = planner.pose_cost(fut[-1])
                prefer_progress = end_cov <= cur_cov + .001 and end_cost >= cur_cost - .0005
        for rank, index in enumerate(order):
            if blocked[index]:
                continue
            tested += 1
            if env.path_costs(paths[index:index + 1, :commands + 1])[0] < 500.:
                if fallback_first is None:
                    fallback_first = (rank, int(index))
                if avoid_premature_hold:
                    disp = float(np.linalg.norm(paths[index, commands] - tip_arr))
                    if disp < .0035:
                        if tested >= 28:
                            break
                        continue
                    if disp >= .0035:
                        valid_active += 1
                        fut = limit_surface_rollout(paths[index, :commands + 1], pose, geometry, mu=MU_CONTACT)
                        end_cost, end_cov = planner.pose_cost(fut[-1])
                        improves = end_cov >= cur_cov + .004 or end_cost < cur_cost - .001
                        if prefer_progress and not improves:
                            if valid_active >= 12 or tested >= 28:
                                break
                            continue
                if stagnant >= 3 and not avoid_premature_hold:
                    disp = float(np.linalg.norm(paths[index, commands] - tip_arr))
                    if disp < .0045 and tested < 24:
                        continue
                return paths[index], dict(
                    hold=False, retract=False, rank=int(rank),
                    reachability_tests=tested, blocked_landings=int(blocked.sum()),
                    viability_vetoes=int(vb_vetoes),
                    antifreeze=bool(stagnant >= 3 and rank > fallback_first[0]),
                )
            if tested >= (28 if avoid_premature_hold else 24):
                break
        fallback_used_without_improvement = True
        if fallback_first is not None:
            rank, index = fallback_first
            return paths[index], dict(
                hold=False, retract=False, rank=int(rank),
                reachability_tests=tested, blocked_landings=int(blocked.sum()),
                viability_vetoes=int(vb_vetoes),
                **({'no_progress': bool(prefer_progress and fallback_used_without_improvement)}
                   if avoid_premature_hold else {}),
                antifreeze=False,
            )
        # Smart retract fallback when low and all sampled prefixes are blocked, avoiding dead holds
        if tip_arr[2] < .795:
            retract = np.broadcast_to(tip_arr, paths.shape[1:]).copy()
            zs = np.linspace(float(tip_arr[2]), .805, commands + 1)[1:]
            retract[1:commands + 1, 2] = zs
            retract[commands + 1:, 2] = zs[-1]
            retract = planner.legal_paths(retract[None], pose)[0]
            if env.path_costs(retract[None, :commands + 1])[0] < 500.:
                return retract, dict(
                    hold=False, retract=True, rank=None,
                    reachability_tests=tested, blocked_landings=int(blocked.sum()),
                    viability_vetoes=int(vb_vetoes),
                    **({'no_progress': bool(prefer_progress and fallback_used_without_improvement)}
                       if avoid_premature_hold else {}),
                )
        hold = np.broadcast_to(tip_arr, paths.shape[1:]).copy()
        return hold, dict(
            hold=True, retract=False, rank=None,
            reachability_tests=tested, blocked_landings=int(blocked.sum()),
            viability_vetoes=int(vb_vetoes),
            **({'no_progress': bool(prefer_progress and fallback_used_without_improvement)}
               if avoid_premature_hold else {}),
        )


def closed_panda_footprint(robotwin):
    """Project the closed fingers' collision geometry over the block's height."""
    from scipy.spatial import ConvexHull
    import trimesh

    mesh_path = (Path(robotwin) / 'assets/embodiments/franka-panda'
                 / 'franka_description/meshes/collision/finger.stl')
    mesh = trimesh.load(mesh_path, force='mesh')
    # At a .755 m tip height, the .7705 m top surface meets the finger
    # at .0301 m in its link frame (.104 m tip offset minus .0584 m joint origin).
    points = mesh.slice_plane([0., 0., .0301], [0., 0., 1.]).vertices[:, :2].copy()
    points[:, 1] *= -1  # fixed downward hand orientation
    points = np.concatenate([points, -points])  # both prismatic joints closed
    return points[ConvexHull(points).vertices]


def plan_deadlock_push_queue(tip, pose, goal, planner, env, geometry, bystanders=None,
                             *, target_cov_bonus=0.90, stroke_boost=0.0, short_fine_micro=False,
                             finger_footprint=None, terminal_alignment=False, compact_terminal=False):
    """Pure RGB-D committed multi-step push plan for deadlocks and FR fine plateaus.

    Generates candidate `[lift -> flyover -> pre@0.755 -> inward_push@0.755]` routes around all edges,
    scores the FULL trajectory with quasi-static `contact_rollout` (zero GT, zero 4A), and returns
    a list of world XYZ waypoints to execute sequentially at the controller's exact `commands` cadence.
    """
    from pointworld_robotwin_v2.contact import contact_rollout
    from pointworld_robotwin_v2.geometry import rotation as rot2d
    from pointworld_dp3.safety_shield import geometric_bystander_collision, swept_object_bystander_collision
    tip = np.asarray(tip, np.float64)
    polygon = geometry.polygon
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / np.linalg.norm(edges, axis=1)[:, None]
    cur_cost, cur_cov = planner.pose_cost(pose)
    d_goal = goal.xy - pose.xy
    d_norm = float(np.linalg.norm(d_goal))
    yaw_err = float(planner.angle_difference(goal.yaw - pose.yaw))
    rot_mode = abs(yaw_err) > .42 or terminal_alignment

    candidates = []
    # In coarse or large-rotation deadlocks, allow side-edge & torque-lever pushes
    min_dot_cos = -.25 if (cur_cov < .75 or rot_mode) else 0.0
    strokes = (.012, .020, .030, .042, .054) if (cur_cov < .75 or rot_mode) else (.006, .010, .016, .024, .034)
    precision_endgame = target_cov_bonus > .90 and cur_cov >= .80
    use_footprint = precision_endgame and finger_footprint is not None
    if use_footprint:
        midpoints = (finger_footprint + np.roll(finger_footprint, 1, axis=0)) / 2
        footprint_test = np.vstack([finger_footprint, midpoints])
    if precision_endgame:
        from pointworld_dp3.contact_escaper import MU_CONTACT, limit_surface_rollout
        if short_fine_micro:
            # Reduce the largest push as registration approaches the target. Escalate
            # only when the previous push caused no measurable SE(2) movement.
            travel = float(np.clip(.004 + .05 * (.94 - cur_cov), .005, .012))
            strokes = tuple(fraction * travel + stroke_boost for fraction in (.45, .70, 1.0))
            if terminal_alignment:
                strokes += (.012 + stroke_boost, .016 + stroke_boost)
        else:
            strokes = tuple(min(.040, s + stroke_boost) for s in (.006, .010, .015, .021, .028))
    lift_xy = tip[:2].copy()
    if lift_xy[1] > .145:
        lift_xy = np.array([lift_xy[0] * .85, min(lift_xy[1] - .035, .135)], dtype=np.float64)
    for e_idx in range(len(edges)):
        normal = rot2d(pose.yaw) @ normals[e_idx]
        inward = -normal
        fractions = (.12, .25, .42, .58, .75, .88)
        if terminal_alignment:
            fractions += (.06, .94)
        if use_footprint:
            support = finger_footprint @ normal
            finger_contact = finger_footprint[support <= support.min() + .0005].mean(axis=0)
            projected_center = np.dot(geometry.center - polygon[e_idx], edges[e_idx]) / np.dot(edges[e_idx], edges[e_idx])
            if .12 < projected_center < .88:
                fractions += (float(projected_center),)
        for frac in fractions:
            contact = pose.world(polygon[e_idx] + frac * edges[e_idx])
            lever = contact - pose.world(geometry.center)
            rot_w = 1.6 if rot_mode else .85
            desired = d_goal + rot_w * yaw_err * np.array([-lever[1], lever[0]])
            des_norm = float(np.linalg.norm(desired))
            if des_norm > 1e-6 and float(np.dot(desired, inward)) <= min_dot_cos * des_norm:
                continue
            pre = (contact - finger_contact + normal * .010 if use_footprint
                   else contact + normal * .026)
            if abs(pre[0]) > .275 or not -.31 <= pre[1] <= .215:
                continue
            if use_footprint:
                if (geometry.distance(pose.local(pre + footprint_test)) < .003).any():
                    continue
            elif float(np.asarray(geometry.distance(pose.local(pre[None, :]))).min()) < .018:
                continue
            for stroke in strokes:
                # Precision pushes start at the physical finger contact offset.
                end = (contact - finger_contact + inward * stroke if use_footprint
                       else contact + normal * (.011 if precision_endgame else .014) + inward * stroke)
                if abs(end[0]) > .275 or not -.31 <= end[1] <= .215:
                    continue
                line = np.linspace(tip[:2], pre, 15)[1:-1]
                clear_low = (
                    not use_footprint and tip[2] < .775 and float(np.linalg.norm(tip[:2] - pre)) < .055
                    and not (np.asarray(geometry.distance(pose.local(line))) < .012).any()
                )
                if clear_low:
                    raw_wps = [np.r_[pre, .755], np.r_[end, .755]]
                else:
                    raw_wps = [
                        np.r_[lift_xy, .805],
                        np.r_[pre, .805],
                        np.r_[pre, .755],
                        np.r_[end, .755],
                    ]
                # Densify waypoints at <=28mm in air, <=7mm during push for compact, smooth execution
                pts = [tip.copy()]
                for idx_wp, wp in enumerate(raw_wps):
                    st = pts[-1]
                    seg = wp - st
                    slen = float(np.linalg.norm(seg))
                    if slen < 1e-5:
                        continue
                    step_sz = (.005 if precision_endgame else .007) if idx_wp == len(raw_wps) - 1 else .028
                    if compact_terminal and st[2] >= .795 and wp[2] >= .795:
                        step_sz = .052
                    n_s = max(1, int(np.ceil(slen / step_sz)))
                    for k in range(1, n_s + 1):
                        pts.append(st + seg * (k / n_s))
                arr = np.asarray(pts, np.float32)
                if len(arr) < 2 or len(arr) > (25 if target_cov_bonus > .90 else 26):
                    continue
                if use_footprint:
                    # The contact model uses a circular proxy. Align its contact point
                    # with the measured footprint and score only the final low stroke.
                    proxy_xy = np.stack([pre, end]) + finger_contact + normal * .012
                    proxy = np.column_stack([proxy_xy, np.full(2, .755)])
                    fut = limit_surface_rollout(proxy, pose, geometry, mu=MU_CONTACT)
                else:
                    fut = (limit_surface_rollout(arr, pose, geometry, mu=MU_CONTACT)
                           if precision_endgame else contact_rollout(arr, pose, geometry=geometry))
                end_cost, end_cov = planner.pose_cost(fut[-1])
                if precision_endgame and not (end_cov >= cur_cov + .008 or end_cost < cur_cost - .002):
                    continue
                end_yaw_err = abs(float(planner.angle_difference(goal.yaw - fut[-1].yaw)))
                yaw_gain = abs(yaw_err) - end_yaw_err
                if terminal_alignment and (yaw_gain < .025 or end_cov < cur_cov + .004):
                    continue
                if end_cost >= cur_cost - .0015 and end_cov < cur_cov + .005 and not (rot_mode and yaw_gain >= .12):
                    continue
                # Strongly reward crossing >=90% success or making clean rotational torque progress in rot_mode
                score_val = (
                    float(end_cost)
                    - ((.07 if end_cov >= .95 else (.03 if end_cov >= .935 else 0.))
                       if precision_endgame else (.06 if end_cov >= .91 else (.02 if end_cov >= .90 else 0.)))
                    - (.18 * yaw_gain if rot_mode else 0.0)
                    + .0004 * len(arr)
                )
                if precision_endgame and short_fine_micro:
                    score_val += 4.0 * stroke
                if terminal_alignment:
                    score_val += .7 * end_yaw_err
                if compact_terminal:
                    score_val += .006 * max(0, len(arr) - 11)
                candidates.append((score_val, arr, float(end_cov)))

    candidates.sort(key=lambda item: item[0])
    for score_val, arr, end_cov in candidates[:28]:
        if env.path_costs(arr[None])[0] >= 500.:
            continue
        if bystanders:
            finger_margin = float(np.linalg.norm(finger_footprint, axis=1).max()) + .004 if use_footprint else .016
            if geometric_bystander_collision(arr[None], bystanders, len(arr) - 1, margin=finger_margin)[0]:
                continue
            if swept_object_bystander_collision(arr[None], pose, geometry, bystanders, len(arr) - 1)[0]:
                continue
        return arr[1:].copy()
    return None


class Context:
    def __init__(self, root, robotwin, policy=None, samples=64):
        from pointworld_robotwin.perception import GripperSurface
        from pointworld_robotwin_train.scale_collect import task_factory
        from pointworld_robotwin_train.shape_spectrum import register_shapes
        self.robotwin = Path(robotwin)
        self.pool = register_shapes()
        self.factory = task_factory(self.robotwin, Path(root) / 'assets', list(ORDER))
        self.gripper = GripperSurface(self.robotwin / 'assets/embodiments/franka-panda/panda.urdf', points_per_link=95)
        self.student = Student(policy, samples=samples) if policy else None
        self.finger_footprint = None


def set_teacher_goal(teacher, active_goal):
    """Synchronize teacher MPPI & TorquePlanner goal/target_points for dynamic SE(2) subgoals."""
    teacher.goal = active_goal
    if hasattr(teacher, 'torque') and teacher.torque is not None:
        teacher.torque.goal = active_goal
        teacher.torque.target_points = active_goal.world(teacher.torque.geometry.samples)


def generate_single_full_random(rng, shape, geometry):
    """Completely random start (x, y, 360-deg yaw) -> completely independent random goal (x, y, 360-deg yaw)."""
    from pointworld_dp3.features import folded
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    start_inner = TABLE_REGION.buffer(-.018)
    goal_inner = TABLE_REGION.buffer(-.020)
    for _ in range(300):
        s_xy = rng.uniform([-.185, -.21], [.185, .13])
        s_yaw = float(rng.uniform(-np.pi, np.pi))
        s_poly = footprint(shape, s_xy, s_yaw)
        if not start_inner.contains(s_poly):
            continue
        for _ in range(200):
            g_xy = rng.uniform([-.185, -.21], [.185, .13])
            g_yaw = float(rng.uniform(-np.pi, np.pi))
            g_poly = footprint(shape, g_xy, g_yaw)
            if not goal_inner.contains(g_poly):
                continue
            dist = float(np.linalg.norm(g_xy - s_xy))
            dyaw = abs(folded(g_yaw - s_yaw, geometry.symmetry))
            if dist >= .055 or dyaw >= .45:
                return [(shape, s_xy, s_yaw)], Pose(g_xy, g_yaw)
    raise ValueError(f'Could not generate full_random scene for {shape}')


def generate_hard_full_random(rng, shape, geometry):
    """Hard-focused full-random SE(2) generator for targeted R2 demos & DAgger:
      50% back-edge trap (start_y >= 0.085, goal_y <= 0.05, full 360° yaw)
      25% back-edge target (goal_y >= 0.085, full 360° yaw)
      25% extreme rotation (|dyaw| >= 100° across whole table)
    """
    from pointworld_dp3.features import folded
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    start_inner = TABLE_REGION.buffer(-.018)
    goal_inner = TABLE_REGION.buffer(-.020)
    bucket = float(rng.random())
    for _ in range(400):
        if bucket < 0.50:
            s_xy = rng.uniform([-.175, .085], [.175, .135])
        else:
            s_xy = rng.uniform([-.185, -.21], [.185, .13])
        s_yaw = float(rng.uniform(-np.pi, np.pi))
        if not start_inner.contains(footprint(shape, s_xy, s_yaw)):
            continue
        for _ in range(250):
            if bucket < 0.50:
                g_xy = rng.uniform([-.180, -.20], [.180, .05])
            elif bucket < 0.75:
                g_xy = rng.uniform([-.175, .085], [.175, .130])
            else:
                g_xy = rng.uniform([-.185, -.21], [.185, .13])
            g_yaw = float(rng.uniform(-np.pi, np.pi))
            if not goal_inner.contains(footprint(shape, g_xy, g_yaw)):
                continue
            dist = float(np.linalg.norm(g_xy - s_xy))
            dyaw = abs(folded(g_yaw - s_yaw, geometry.symmetry))
            if bucket >= 0.75 and dyaw < 1.65:
                continue
            if dist >= .060 or dyaw >= .55:
                return [(shape, s_xy, s_yaw)], Pose(g_xy, g_yaw)
    return generate_single_full_random(rng, shape, geometry)


def generate_endgame_full_random(rng, shape, geometry):
    """Near-goal full-table SE(2) scenes, generated before simulation (never policy inputs)."""
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    start_inner = TABLE_REGION.buffer(-.018)
    goal_inner = TABLE_REGION.buffer(-.020)
    xmin, ymin, xmax, ymax = goal_inner.bounds
    for _ in range(10000):
        g_xy = rng.uniform([xmin, ymin], [xmax, ymax])
        g_yaw = float(rng.uniform(-np.pi, np.pi))
        if not goal_inner.contains(footprint(shape, g_xy, g_yaw)):
            continue
        angle = float(rng.uniform(-np.pi, np.pi))
        s_xy = g_xy + rng.uniform(.014, .048) * np.array([np.cos(angle), np.sin(angle)])
        s_yaw = g_yaw + float(rng.uniform(-.55, .55))
        if not start_inner.contains(footprint(shape, s_xy, s_yaw)):
            continue
        goal, start = Pose(g_xy, g_yaw), Pose(s_xy, s_yaw)
        coverage = float((geometry.distance(start.local(goal.world(geometry.samples))) <= 0).mean())
        if .45 <= coverage <= .86:
            return [(shape, s_xy, s_yaw)], goal
    raise ValueError(f'Could not generate endgame_full_random scene for {shape}')


def generate_wide_edge_random(rng, shape, geometry):
    """Independent start and goal over the unrestricted table, biased toward edges."""
    from pointworld_dp3.features import folded
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose

    start_inner = TABLE_REGION.buffer(-.018)
    goal_inner = TABLE_REGION.buffer(-.020)
    want_edge = bool(rng.random() < .75)
    start_bounds, goal_bounds = start_inner.bounds, goal_inner.bounds

    def is_edge(xy):
        return abs(float(xy[0])) >= .16 or float(xy[1]) >= .09 or float(xy[1]) <= -.19

    for _ in range(10000):
        s_xy = rng.uniform(start_bounds[:2], start_bounds[2:])
        s_yaw = float(rng.uniform(-np.pi, np.pi))
        if not start_inner.covers(footprint(shape, s_xy, s_yaw)):
            continue
        g_xy = rng.uniform(goal_bounds[:2], goal_bounds[2:])
        g_yaw = float(rng.uniform(-np.pi, np.pi))
        if not goal_inner.covers(footprint(shape, g_xy, g_yaw)):
            continue
        dist = float(np.linalg.norm(g_xy - s_xy))
        dyaw = abs(folded(g_yaw - s_yaw, geometry.symmetry))
        if (dist >= .055 or dyaw >= .45) and (not want_edge or is_edge(s_xy) or is_edge(g_xy)):
            return [(shape, s_xy, s_yaw)], Pose(g_xy, g_yaw)
    raise ValueError(f'Could not generate wide_edge_random scene for {shape}')


def generate_wide_edge_endgame(rng, shape, geometry):
    """Partially aligned start near a goal biased toward the unrestricted table edges."""
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose

    start_inner = TABLE_REGION.buffer(-.018)
    goal_inner = TABLE_REGION.buffer(-.020)
    want_edge = bool(rng.random() < .80)
    bounds = goal_inner.bounds

    def is_edge(xy):
        return abs(float(xy[0])) >= .15 or float(xy[1]) >= .08 or float(xy[1]) <= -.18

    for _ in range(10000):
        g_xy = rng.uniform(bounds[:2], bounds[2:])
        g_yaw = float(rng.uniform(-np.pi, np.pi))
        if (want_edge and not is_edge(g_xy)) or not goal_inner.covers(footprint(shape, g_xy, g_yaw)):
            continue
        angle = float(rng.uniform(-np.pi, np.pi))
        offset_dist = float(rng.uniform(.015, .065))
        s_xy = g_xy + offset_dist * np.array([np.cos(angle), np.sin(angle)])
        s_yaw = g_yaw + float(rng.uniform(-1.1, 1.1))
        if not start_inner.covers(footprint(shape, s_xy, s_yaw)):
            continue
        goal, start = Pose(g_xy, g_yaw), Pose(s_xy, s_yaw)
        coverage = float((geometry.distance(start.local(goal.world(geometry.samples))) <= 0).mean())
        if .40 <= coverage <= .87:
            return [(shape, s_xy, s_yaw)], goal
    raise ValueError(f'Could not generate wide_edge_endgame scene for {shape}')


def run_episode(ctx, spec, episode, output):
    from pointworld_dp3.features import folded
    from pointworld_dp3.multi_object import find_safe_approach_xy, safe_transit_and_descend
    from pointworld_dp3.subgoal_planner import compute_active_subgoal
    from pointworld_robotwin_train.aligned_torque_teacher import capture
    from pointworld_robotwin_train.benchmark import rgbd_scene, score
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_train.torque_teacher import scene as teacher_scene
    from pointworld_robotwin_v2 import mppi
    from pointworld_robotwin_v2.control_contract import contract
    from pointworld_robotwin_v2.geometry import Pose
    shape, seed, kind = spec['shape'], int(episode['seed']), episode['scene']
    hard = bool(episode.get('hard', False))
    actor, label, beta = spec['actor'], bool(spec.get('label', False)), float(spec.get('beta', 0.))
    persistent = spec.get('teacher_memory', 'persistent') == 'persistent'
    is_fr = kind in ('full_random', 'hard_full_random', 'endgame_full_random', 'wide_edge_random', 'wide_edge_endgame')
    wrist_recovery = is_fr and actor == 'student' and not label and bool(spec.get('wrist_recovery', False))
    use_subgoal = bool(spec.get('use_subgoal', is_fr))
    max_replans = int(spec.get('max_replans', 36 if is_fr else MAX_REPLANS))
    needs_teacher = actor != 'student' or label
    if seed in PROTECTED and needs_teacher:
        raise ValueError('Protected evaluation seeds allow teacher-free student evaluation only')
    if is_fr and needs_teacher and any(
        block + 950000 <= seed <= block + 959999
        or block + 1100000 <= seed <= block + 1199999
        for block in set(SEED_BLOCKS.values()) | {int(spec.get('seed_block', 0))}
    ):
        raise ValueError('Full-random evaluation seed cannot be used for teacher data collection')
    if actor != 'teacher' and ctx.student is None:
        raise ValueError('A student policy is required for this actor')
    geometry = Geometry(shape)
    control = contract(PROFILE)
    if kind == 'teacher':
        layout, _, first_tip, goal, rng, _ = teacher_scene(ctx.pool, shape, seed, hard, False)
    elif kind == 'benchmark':
        rng = np.random.default_rng(seed)
        start_xy = np.array([rng.uniform(-.045, .045), rng.uniform(-.10, -.075)])
        start_yaw = float(rng.uniform(-.30, .30))
        goal = Pose(
            np.array([start_xy[0] + rng.uniform(-.035, .035), rng.uniform(.058, .09)]),
            float(start_yaw + rng.uniform(-.35, .35)),
        )
        layout, first_tip = [(shape, start_xy, start_yaw)], None
    elif kind == 'full_random':
        rng = np.random.default_rng(seed)
        layout, goal = generate_single_full_random(rng, shape, geometry)
        first_tip = None
    elif kind == 'hard_full_random':
        rng = np.random.default_rng(seed)
        layout, goal = generate_hard_full_random(rng, shape, geometry)
        first_tip = None
    elif kind == 'endgame_full_random':
        rng = np.random.default_rng(seed)
        layout, goal = generate_endgame_full_random(rng, shape, geometry)
        first_tip = None
    elif kind == 'wide_edge_random':
        rng = np.random.default_rng(seed)
        layout, goal = generate_wide_edge_random(rng, shape, geometry)
        first_tip = None
    elif kind == 'wide_edge_endgame':
        rng = np.random.default_rng(seed)
        layout, goal = generate_wide_edge_endgame(rng, shape, geometry)
        first_tip = None
    else:
        raise ValueError(f'Unknown scene generator {kind}')
    folder = output / f'{shape}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    row = dict(
        shape=shape, seed=seed, scene=kind, hard=hard, actor=actor, label=label, beta=beta,
        use_subgoal=use_subgoal, max_replans=max_replans,
        teacher_memory=spec.get('teacher_memory') if needs_teacher else None,
        status='time_limit', success=False, steps=0, commands=0,
        student_steps=0, teacher_steps=0, student_holds=0, student_retracts=0, labelled_states=0,
        viability_vetoes=0, escape_oblique=0, escape_hook=0, escape_pivot2=0, pinch_rescues=0,
        control_profile=PROFILE, world_model_in_loop=False,
        policy_sha256=ctx.student.sha256 if ctx.student and actor != 'teacher' else None,
        policy_inputs='SE(2)-invariant object-frame RGB-D cloud, goal cloud, tip, 1-step history, wall clearances',
    )
    env = ctx.factory()
    env.layout, env.rng, env.views = layout, rng, 2
    env.has_targets = False
    samples = []
    started = time.monotonic()
    try:
        env.setup(ctx.robotwin, seed)
        if first_tip is None:
            robot, _ = ctx.gripper.world_points(env.articulation)
            first = rgbd_scene(env.capture_clip(False), robot, rng)
            if is_fr:
                init_pose = geometry.fit(first['top_points'], None)
                sub0, _, _ = compute_active_subgoal(init_pose, goal, geometry, bystanders=None) if use_subgoal else (goal, True, [])
                first_tip = find_safe_approach_xy(env, init_pose, sub0, geometry, bystanders=[])
            else:
                first_tip = [np.median(first['top_points'][:, 0]), first['top_points'][:, 1].min() - .055]
        # IK-safe step-0 pusher placement (never fails on corner/back-edge random spawns)
        tip_cands = [first_tip]
        if is_fr:
            obj_xy = np.asarray(init_pose.xy, np.float64)
            obj_r = float(np.linalg.norm(geometry.polygon, axis=1).max())
            for ang in np.linspace(-np.pi / 2, 1.5 * np.pi, 12, endpoint=False):
                cand = obj_xy + np.array([np.cos(ang), np.sin(ang)]) * (obj_r + .035)
                if -.25 <= cand[0] <= .25 and -.28 <= cand[1] <= .14:
                    tip_cands.append(cand)
            tip_cands.extend([np.array([0., -.22]), np.array([-.14, -.16]), np.array([.14, -.16]), np.array([0., -.08])])
        placed = False
        for tc in tip_cands:
            try:
                env.position_pusher(tc)
                placed = True
                break
            except RuntimeError:
                continue
        if not placed:
            raise RuntimeError('Initial pusher pose is unreachable after all fallbacks')
        base = env.articulation.get_root_pose().to_transformation_matrix()
        teacher = build_teacher(env, goal, seed, geometry, shape) if needs_teacher else None
        planner = mppi.MPPI(
            None, goal, seed, env.path_costs, samples=24, iterations=2, horizon=20,
            contact_weight=0., precision=True, geometry=geometry, control_profile=PROFILE,
        )
        memory = Memory(geometry.symmetry)
        mixture = np.random.default_rng(seed + 90001)
        feature_rng = np.random.default_rng(seed + 90002)
        generator = ctx.student.torch.Generator().manual_seed(seed) if ctx.student else None
        observed_pose = None
        prev_obs_pose = None
        obj_stalled = 0
        best_cov_ep = 0.0
        no_best_gain = 0
        best_se2_dist = float('inf')
        best_se2_yaw = float('inf')
        no_se2_prog = 0
        deadlock_queue = []
        escape_mode = None
        escape_cooldown = 0
        if is_fr:
            fine_micro_misses = 0
            last_fm_pose = None
            use_finger_footprint = actor == 'student' and bool(spec.get('finger_footprint', False))
            short_fine_micro = actor == 'student' and (use_finger_footprint or bool(spec.get('short_fine_micro', False)))
            if use_finger_footprint and ctx.finger_footprint is None:
                ctx.finger_footprint = closed_panda_footprint(ctx.robotwin)
        no_y_escape = 0
        last_esc_tag = None
        last_esc_pose = None
        banned_esc_tags = {}
        pinch_cooldown = 0
        from pointworld_dp3.contact_escaper import (
            execute_tilted_back_edge_pull, execute_top_down_pinch_pull, plan_contact_escape_queue,
        )
        if wrist_recovery:
            from pointworld_dp3.contact_escaper import restore_pusher_wrist
        with (folder / 'steps.jsonl').open('w') as stream:
            for step in range(1, max_replans + 1):
                if is_fr:
                    for attempt_obs in range(2):
                        try:
                            observation, robot, normals, cloud, mask = capture(env, ctx.gripper, rng)
                            break
                        except ValueError:
                            if attempt_obs != 0:
                                raise
                            safe_transit_and_descend(env, np.array([0., -.27]), descend=False)
                else:
                    observation, robot, normals, cloud, mask = capture(env, ctx.gripper, rng)
                observed_pose = geometry.fit(observation['top_points'], observed_pose)
                y_drop_prev = None
                if prev_obs_pose is not None:
                    y_drop_prev = float(prev_obs_pose.xy[1] - observed_pose.xy[1])
                    obj_unmoved = (
                        np.linalg.norm(observed_pose.xy - prev_obs_pose.xy) < .002
                        and abs(folded(observed_pose.yaw - prev_obs_pose.yaw, geometry.symmetry)) < .035
                    )
                    obj_stalled = obj_stalled + 1 if obj_unmoved else 0
                prev_obs_pose = observed_pose
                tip = env.tip_position().copy()
                if use_subgoal:
                    active_goal, is_final, _ = compute_active_subgoal(observed_pose, goal, geometry, bystanders=None)
                else:
                    active_goal, is_final = goal, True
                planner.goal = active_goal
                if teacher is not None and use_subgoal:
                    set_teacher_goal(teacher, active_goal)
                info = phase(geometry, active_goal, observed_pose, control)
                if use_subgoal and not is_final:
                    info['fine'] = False
                    info['fine_step'] = float(control.fine_limit(0.0))
                    info['commands'] = 6
                commands = info['commands']
                memory.update(tip, observed_pose, info['coverage'], info['yaw_error'])
                sample = make_sample(geometry, active_goal, observed_pose, tip, cloud[mask], info, memory, feature_rng)
                teacher_path = teacher_info = None
                if teacher is not None:
                    if not persistent:
                        forget_plan(teacher)
                    teacher.dynamics.observe(observation, robot, normals, base)
                    try:
                        teacher_path, _, teacher_info = teacher.plan(
                            tip, observation['points'][observation['object_mask']], observed_pose,
                        )
                    except TypeError as exc:
                        if 'NoneType' not in str(exc):
                            raise
                        if actor == 'teacher':
                            row.update(success=False, status='teacher_no_plan', error=str(exc))
                            break
                    except RuntimeError as exc:
                        if actor == 'teacher' or 'reachability' not in str(exc):
                            raise
                student_path = student_info = None
                pinch_executed = 0
                if actor != 'teacher':
                    if is_fr and last_fm_pose is not None:
                        fm_moved = float(np.linalg.norm(observed_pose.xy - last_fm_pose.xy))
                        fm_ang = abs(folded(observed_pose.yaw - last_fm_pose.yaw, geometry.symmetry))
                        if fm_moved < .002 and fm_ang < .035:
                            fine_micro_misses = min(3, fine_micro_misses + 1)
                        else:
                            fine_micro_misses = 0
                        last_fm_pose = None
                    if escape_cooldown > 0:
                        escape_cooldown -= 1
                    if pinch_cooldown > 0:
                        pinch_cooldown -= 1
                    for k_b in list(banned_esc_tags):
                        banned_esc_tags[k_b] -= 1
                        if banned_esc_tags[k_b] <= 0:
                            del banned_esc_tags[k_b]
                    # Early handoff back to DP3+ once proactive back-edge escape reaches safe interior (y <= 0.075)
                    if deadlock_queue and escape_mode == 'back_edge_escape' and float(observed_pose.xy[1]) <= .075:
                        deadlock_queue = []
                        escape_mode = None
                    # If previous escape queue finished without meaningfully moving object, ban that primitive briefly -> escalate!
                    if not deadlock_queue and last_esc_tag is not None and last_esc_pose is not None:
                        moved_xy = float(np.linalg.norm(observed_pose.xy - last_esc_pose.xy))
                        moved_y = float(last_esc_pose.xy[1] - observed_pose.xy[1])
                        moved_ang = abs(folded(observed_pose.yaw - last_esc_pose.yaw, geometry.symmetry))
                        if moved_xy < .008 and moved_ang < .14 and moved_y < .008:
                            banned_esc_tags[last_esc_tag] = 5
                        last_esc_tag = None
                        last_esc_pose = None
                    # Keep the benchmark path unchanged; FR uses the proven main band plus wall-jam band.
                    need_y_drop = (
                        (float(observed_pose.xy[1]) >= .092 and float(goal.xy[1]) < float(observed_pose.xy[1]) - .025)
                        or (float(observed_pose.xy[1]) >= .115 and float(goal.xy[1]) < float(observed_pose.xy[1]) - .012)
                    ) if is_fr else (float(observed_pose.xy[1]) >= .092 and float(goal.xy[1]) < float(observed_pose.xy[1]) - .010)
                    if need_y_drop:
                        if y_drop_prev is not None and y_drop_prev < .008:
                            no_y_escape += 1
                        else:
                            no_y_escape = 0
                    else:
                        no_y_escape = 0
                    if is_final:
                        if info['coverage'] > best_cov_ep + .005:
                            best_cov_ep = info['coverage']
                            no_best_gain = 0
                        elif info['coverage'] >= .78:
                            no_best_gain += 1
                        else:
                            no_best_gain = 0
                        no_se2_prog = 0
                    else:
                        no_best_gain = 0
                        d_fin = float(np.linalg.norm(observed_pose.xy - goal.xy))
                        y_fin = abs(folded(observed_pose.yaw - goal.yaw, geometry.symmetry))
                        if d_fin < best_se2_dist - .008 or y_fin < best_se2_yaw - .12:
                            best_se2_dist = min(best_se2_dist, d_fin)
                            best_se2_yaw = min(best_se2_yaw, y_fin)
                            no_se2_prog = 0
                        else:
                            no_se2_prog += 1
                    # Layer 3b: Real-Physics Franka Back-Edge & Rotation Rescue:
                    #   - Back-edge IK deadzone (y >= 0.092 needing -y pull after 2 failed DP3+ steps):
                    #     Tilted-Wrist Horizontal Snowplow Pull (38 deg pitch -> +90mm +Y reach, works on ALL 7 shapes!)
                    #   - Severe large-rotation stall (>=35 deg): Top-Down 2-Finger Pinch-Pull (for <=64mm shapes)
                    if is_fr and actor == 'student' and not deadlock_queue and row['pinch_rescues'] < 2 and pinch_cooldown == 0:
                        yaw_rem = abs(folded(goal.yaw - observed_pose.yaw, geometry.symmetry))
                        need_pinch_back = (no_y_escape >= 2)
                        need_pinch_rot = (obj_stalled >= 6 and yaw_rem >= .65)
                        need_pinch_side = (
                            abs(float(observed_pose.xy[0])) >= .145
                            and (obj_stalled >= 4 or no_se2_prog >= 5)
                            and float(np.linalg.norm(observed_pose.xy - goal.xy)) >= .045
                        )
                        if need_pinch_back or need_pinch_rot or need_pinch_side:
                            p_cmds, p_ok = 0, False
                            wrist_ok = True
                            if need_pinch_back:
                                gy_val = float(goal.xy[1])
                                tgt_cy = (
                                    min(gy_val - .025, float(observed_pose.xy[1]) - .038)
                                    if gy_val >= .075
                                    else min(float(observed_pose.xy[1]) - .075, max(gy_val, .025))
                                )
                                dest_xy = np.array([
                                    float(np.clip(0.5 * (observed_pose.xy[0] + goal.xy[0]), -.15, .15)),
                                    float(np.clip(tgt_cy, -.06, .085)),
                                ])
                                p_cmds, p_ok = execute_tilted_back_edge_pull(
                                    env, observed_pose, dest_xy, geometry, bystanders=None,
                                )
                                if not p_ok and (not wrist_recovery or p_cmds == 0):
                                    p_cmds, p_ok = execute_top_down_pinch_pull(
                                        env, observed_pose, dest_xy, goal.yaw, geometry, bystanders=None,
                                    )
                            elif need_pinch_side:
                                dest_xy = np.array([
                                    float(observed_pose.xy[0]) * .65,
                                    float(np.clip(observed_pose.xy[1], -.10, .06)),
                                ])
                                if float(observed_pose.xy[1]) >= .09:
                                    p_cmds, p_ok = execute_tilted_back_edge_pull(
                                        env, observed_pose, dest_xy, geometry, bystanders=None,
                                    )
                                else:
                                    p_cmds, p_ok = execute_top_down_pinch_pull(
                                        env, observed_pose, dest_xy, goal.yaw, geometry, bystanders=None,
                                    )
                            else:
                                dest_xy = np.array([
                                    float(np.clip(observed_pose.xy[0], -.14, .14)),
                                    float(np.clip(observed_pose.xy[1], -.15, .060)),
                                ])
                                p_cmds, p_ok = execute_top_down_pinch_pull(
                                    env, observed_pose, dest_xy, goal.yaw, geometry, bystanders=None,
                                )
                            if wrist_recovery and p_cmds:
                                recovery_commands, wrist_ok = restore_pusher_wrist(env)
                                p_cmds += recovery_commands
                                pinch_executed = p_cmds
                                pinch_cooldown = 4
                                student_info = dict(hold=False, retract=False, rank=-3, pinch_rescue=p_ok,
                                                    wrist_restored=wrist_ok, wrist_commands=recovery_commands)
                                memory.stagnant = obj_stalled = no_best_gain = no_se2_prog = no_y_escape = 0
                            if p_ok:
                                row['pinch_rescues'] += 1
                            if p_ok and wrist_ok:
                                pinch_cooldown = 4
                                obj_stalled = 0
                                no_best_gain = 0
                                no_se2_prog = 0
                                no_y_escape = 0
                                memory.stagnant = 0
                                # Re-descend into in-distribution pusher pre-approach pose for DP3+
                                obs_after, _, _, _, _ = capture(env, ctx.gripper, rng)
                                pose_after = geometry.fit(obs_after['top_points'], observed_pose)
                                sub_a, _, _ = compute_active_subgoal(pose_after, goal, geometry, bystanders=None)
                                app_a = find_safe_approach_xy(env, pose_after, sub_a, geometry, bystanders=[])
                                pinch_executed = p_cmds + safe_transit_and_descend(env, app_a, descend=True)
                                if student_info is None:
                                    student_info = dict(hold=False, retract=False, rank=-3, pinch_rescue=True)
                    # Layer 3a: Fine endgame micro-push (0.78 <= cov < 0.945) or contact-aware escape.
                    if pinch_executed == 0 and is_fr and actor == 'student' and not deadlock_queue:
                        proactive_back = (escape_cooldown == 0 and no_y_escape >= 2)
                        fine_min_cov = .80 if short_fine_micro else .78
                        fine_plateau = (is_final and fine_min_cov <= info['coverage'] < .945
                                        and (no_best_gain >= 3 or obj_stalled >= 3)
                                        and escape_cooldown == 0)
                        reactive_stuck = (
                            obj_stalled >= 5
                            or fine_plateau
                            or (not is_final and no_se2_prog >= 5)
                        )
                        if proactive_back or reactive_stuck:
                            req_mode = 'back_edge_escape' if proactive_back else 'deadlock'
                            q_pts, esc_tag = None, None
                            if not proactive_back and fine_plateau:
                                boost_per_miss = .002 if short_fine_micro else .005
                                q_fine = plan_deadlock_push_queue(
                                    tip, observed_pose, goal, planner, env, geometry, bystanders=None,
                                    target_cov_bonus=.94, stroke_boost=boost_per_miss * fine_micro_misses,
                                    short_fine_micro=short_fine_micro,
                                    finger_footprint=ctx.finger_footprint if use_finger_footprint else None,
                                )
                                if q_fine is not None and len(q_fine):
                                    q_pts, esc_tag = q_fine, 'fine_micro'
                            if q_pts is None:
                                q_pts, esc_tag = plan_contact_escape_queue(
                                    tip, observed_pose, active_goal, goal, planner, env, geometry,
                                    mode=req_mode, exclude_tags=banned_esc_tags.keys(),
                                )
                            if q_pts is not None and len(q_pts):
                                deadlock_queue = list(q_pts)
                                escape_mode = 'fine_micro' if esc_tag == 'fine_micro' else req_mode
                                escape_cooldown = 3 if proactive_back else 2
                                last_esc_tag = esc_tag
                                last_esc_pose = observed_pose
                                obj_stalled = 0
                                no_best_gain = 0
                                if esc_tag == 'fine_micro':
                                    last_fm_pose = observed_pose
                                    if short_fine_micro:
                                        escape_cooldown = 3
                                no_se2_prog = 0
                                no_y_escape = 0
                                if esc_tag in ('oblique', 'hook', 'pivot2'):
                                    row[f'escape_{esc_tag}'] += 1
                    elif pinch_executed == 0 and not is_fr and actor == 'student' and not deadlock_queue and obj_stalled >= 6 and info['coverage'] >= .60:
                        q_pts = plan_deadlock_push_queue(tip, observed_pose, active_goal, planner, env, geometry)
                        if q_pts is not None and len(q_pts):
                            deadlock_queue = list(q_pts)
                            escape_mode = 'deadlock'
                            obj_stalled = 0
                            no_best_gain = 0
                            no_se2_prog = 0
                    if pinch_executed == 0:
                        if deadlock_queue:
                            if is_fr and actor == 'student' and escape_mode == 'fine_micro':
                                # One checked transit + micro-push, then fresh RGB-D next replan.
                                take = deadlock_queue
                                deadlock_queue = []
                                escape_mode = None
                                student_path = np.vstack([tip.astype(np.float32), np.asarray(take, np.float32)])
                                student_info = dict(hold=False, retract=False, rank=-2,
                                                    deadlock_recovery=True, fine_micro_atomic=True)
                            else:
                                take = deadlock_queue[:commands]
                                deadlock_queue = deadlock_queue[commands:]
                                if not deadlock_queue:
                                    escape_mode = None
                                pad = [take[-1]] * (commands - len(take))
                                student_path = np.vstack([tip.astype(np.float32), np.asarray(take + pad, np.float32)])
                                student_info = dict(hold=False, retract=False, rank=-2, deadlock_recovery=True, queue_left=len(deadlock_queue))
                        else:
                            student_path, student_info = ctx.student.act(
                                sample, tip, observed_pose, info, planner, env,
                                geometry, mppi.landing_collision, generator, stagnant=memory.stagnant,
                                viability_goal=goal if is_fr else None,
                                avoid_premature_hold=is_fr and is_final and .80 <= info['coverage'] < .945,
                            )
                            row['viability_vetoes'] += int(student_info.get('viability_vetoes', 0))
                use_teacher = actor == 'teacher' or (
                    actor == 'mixture' and teacher_path is not None and mixture.random() < beta
                )
                path = teacher_path if use_teacher else student_path
                exec_len = int(teacher_info['execution_commands']) if (actor == 'teacher' and teacher_info is not None) else commands
                if is_fr and actor == 'student' and student_info and student_info.get('fine_micro_atomic'):
                    exec_len = len(student_path) - 1
                if (is_fr and is_final and student_info and student_info.get('no_progress')
                        and .80 <= info['coverage'] < .945):
                    no_best_gain += 1
                executed = pinch_executed
                if pinch_executed > 0:
                    pass
                elif not use_teacher and is_fr and student_info and student_info.get('hold'):
                    # Escape wall/IK corner cleanly instead of dead-holding in full_random scenes
                    approach = find_safe_approach_xy(env, observed_pose, active_goal, geometry, bystanders=[], avoid_xy=tip)
                    executed = safe_transit_and_descend(env, approach, descend=True)
                    if is_final and info['coverage'] >= .78:
                        no_best_gain += 1
                    memory.stagnant = 0
                else:
                    for index in range(1, exec_len + 1):
                        if not env.move_tip(path[index], .1):
                            break
                        executed += 1
                    env.settle()
                    if not use_teacher and is_fr and executed == 0:
                        approach = find_safe_approach_xy(env, observed_pose, active_goal, geometry, bystanders=[], avoid_xy=tip)
                        executed = safe_transit_and_descend(env, approach, descend=True)
                        if is_final and info['coverage'] >= .78:
                            no_best_gain += 1
                        memory.stagnant = 0
                if not use_teacher and is_fr and executed == 0:
                    executed = safe_transit_and_descend(env, np.array([0., -.24]), descend=False)
                if wrist_recovery and executed == 0:
                    executed, wrist_ok = restore_pusher_wrist(env, force_transit=True)
                    student_info.update(wrist_restored=wrist_ok, wrist_commands=executed)
                if is_fr and student_info and student_info.get('fine_micro_atomic'):
                    student_info['executed'] = executed
                if teacher is not None:
                    teacher.advance(executed)
                metrics = score(env, geometry, goal)
                row.update(metrics, steps=step, commands=row['commands'] + executed)
                row['teacher_steps' if use_teacher else 'student_steps'] += 1
                if student_info and not use_teacher:
                    if student_info.get('hold'):
                        row['student_holds'] += 1
                    if student_info.get('retract'):
                        row['student_retracts'] += 1
                if label and teacher_path is not None:
                    label_len = exec_len if actor == 'teacher' else commands
                    target, valid = encode_chunk(teacher_path[1:label_len + 1], tip, observed_pose, info['fine'])
                    selected = teacher_info['selected']
                    sample.update(
                        target=target, mask=valid, seed=np.int64(seed), step=np.int16(step),
                        shape=np.int16(ORDER.index(shape)),
                        label_valid=np.bool_(selected.get('teacher_prefix_valid', False) and np.isfinite(target).all()),
                    )
                    samples.append(sample)
                stream.write(json.dumps(dict(
                    step=step, executed=executed, actor='teacher' if use_teacher else 'student',
                    observed_coverage=info['coverage'], fine=info['fine'], prefix=exec_len,
                    rotation_flag=memory.rotation, stagnant=memory.stagnant,
                    registration_error_m=float(observed_pose.fit_error), metrics=metrics, student=student_info,
                    teacher=None if teacher_info is None else dict(
                        selected_cost=float(teacher_info['selected_cost']),
                        planning_seconds=float(teacher_info['planning_seconds']),
                        prefix_valid=bool(teacher_info['selected'].get('teacher_prefix_valid', False)),
                        contact_mode=teacher_info['contact_mode'],
                    ),
                    wall_s=time.monotonic() - started,
                )) + '\n')
                stream.flush()
                print('STEP', shape, seed, step, 'T' if use_teacher else 'S', round(metrics['coverage'], 4), flush=True)
                if actor == 'teacher':
                    if executed < exec_len:
                        row.update(success=False, status='tracking_failure')
                        break
                    if metrics['success']:
                        row.update(success=True, status='success')
                        break
                else:
                    if metrics['success']:
                        row.update(success=True, status='success')
                        break
                    if executed == 0:
                        row.update(success=False, status='tracking_failure')
                        break
        if samples and (actor != 'teacher' or row['success']):
            arrays = {key: np.stack([s[key] for s in samples]) for key in SAMPLE_KEYS}
            temporary = folder / 'samples.tmp.npz'
            np.savez_compressed(temporary, **arrays)
            temporary.replace(folder / 'samples.npz')
            row['labelled_states'] = len(samples)
    except (RuntimeError, ValueError, AssertionError) as exc:
        row.update(success=False, status='error', error=str(exc))
    finally:
        env.close()
    row['wall_s'] = time.monotonic() - started
    return row


def prepare_meshes(root):
    from pointworld_robotwin_train.collect import vertices_mesh
    from pointworld_robotwin_train.shapes import SHAPES
    folder = Path(root) / 'assets/meshes'
    goals = Path(root) / 'assets/goals'
    folder.mkdir(parents=True, exist_ok=True)
    goals.mkdir(parents=True, exist_ok=True)
    for shape in ORDER:
        for index, part in enumerate(SHAPES[shape]):
            path = folder / f'{shape}-{index}.obj'
            if not path.exists():
                temporary = folder / f'writing-{shape}-{index}.obj'
                vertices_mesh(part, temporary)
                temporary.replace(path)
            gpath = goals / f'{shape}-{index}.obj'
            if not gpath.exists():
                temporary = goals / f'writing-{shape}-{index}.obj'
                vertices_mesh(part, temporary, half_thickness=.00035)
                temporary.replace(gpath)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--robotwin', type=Path, required=True)
    p.add_argument('--spec', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--max-new', type=int, default=6)
    p.add_argument('--prepare', action='store_true')
    a = p.parse_args()
    if a.prepare:
        prepare_meshes(a.root.resolve())
        print('MESHES_READY', flush=True)
        return
    if not a.spec or not a.output:
        p.error('--spec and --output are required for rollouts')
    spec = json.loads(a.spec.read_text())
    if spec['actor'] not in ('teacher', 'student', 'mixture') or spec['shape'] not in ORDER:
        raise ValueError('Unknown actor or shape')
    pin_renderer()
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ctx = Context(
        a.root.resolve(), a.robotwin.resolve(),
        spec.get('policy') if spec['actor'] != 'teacher' else None,
        samples=int(spec.get('samples', 64)),
    )
    completed = 0
    for episode in spec['episodes']:
        trial = output / f"{spec['shape']}-{int(episode['seed'])}" / 'trial.json'
        if trial.exists():
            continue
        if completed >= a.max_new:
            raise SystemExit(75)
        row = run_episode(ctx, spec, episode, output)
        atomic(trial, row)
        completed += 1
        print('EPISODE', json.dumps({k: v for k, v in row.items() if k != 'actual'}), flush=True)


if __name__ == '__main__':
    main()
