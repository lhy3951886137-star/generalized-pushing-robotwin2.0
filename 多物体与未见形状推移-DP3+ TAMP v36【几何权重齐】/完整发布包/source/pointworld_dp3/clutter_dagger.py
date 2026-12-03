"""Cluttered & arbitrary-table-pose DAgger collector for fine-tuning G-merged-r2.

Spawns scenes matching the multi-object distribution (1 active shape + 1-2 bystander shapes at
arbitrary table positions & 360-deg push directions). Runs G-merged-r1 + ClutterTeacher mixture
(beta=0.35), where ClutterTeacher penalizes any bystander motion >3mm and invalidates labels
with bystander drift >8mm! Produces clean, SE(2)-invariant local-relative training states in the
exact same SAMPLE_KEYS format so G-merged-r2 warm-starts seamlessly from G-merged-r1.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from pointworld_dp3.common import MAX_REPLANS, ORDER, PROFILE, PROTECTED, TRAIN_SHAPES, atomic
from pointworld_dp3.features import Memory, encode_chunk, make_sample, phase
from pointworld_dp3.multi_object import find_safe_approach_xy, generate_multi_object_layout
from pointworld_dp3.rollout import SAMPLE_KEYS, Student, forget_plan, pin_renderer
from pointworld_dp3.safety_shield import geometric_bystander_collision


def build_clutter_teacher(env, goal, seed, geometry, shape):
    """AlignedTeacher extended with bystander drift tracking & penalty in PhysicsOracle."""
    from pointworld_robotwin_train.aligned_torque_teacher import AlignedTeacher
    from pointworld_robotwin_train.counterfactual import Snapshot
    from pointworld_robotwin_train.oracle import PhysicsOracle
    from pointworld_robotwin_train.torque_teacher import TorquePlanner
    from pointworld_robotwin_v2.mppi import MPPI

    class ClutterPhysicsOracle(PhysicsOracle):
        def __init__(self):
            super().__init__(exact_pose_scores=True)
            self.oracle_bystander_drift = None

        def predict(self, paths, current):
            env_ = self.env
            snapshot = Snapshot(env_)
            initial_all = env_.poses()
            initial = initial_all[0]
            bys_init = initial_all[1:, :3, 3].copy()
            local = (self.points - initial[:3, 3]) @ initial[:3, :3]
            result = np.empty((*paths.shape[:2], len(local), 3), dtype=np.float32)
            poses = np.empty((*paths.shape[:2], 3), dtype=np.float64)
            heights = np.empty(paths.shape[:2], dtype=float)
            tracking = np.ones(paths.shape[:2], dtype=bool)
            drifts = np.zeros(paths.shape[:2], dtype=float)
            errors, steps = len(env_.tracking_errors), len(env_.servo_steps)
            failures, frames = env_.ik_failures, env_.physics_frames
            try:
                for candidate, (path, trajectory) in enumerate(zip(paths, result)):
                    snapshot.restore()
                    trajectory[0] = self.points
                    poses[candidate, 0] = [initial[0, 3], initial[1, 3], np.arctan2(initial[1, 0], initial[0, 0])]
                    heights[candidate, 0] = initial[2, 3]
                    self.calls += 1
                    peak_drift = 0.
                    for index, waypoint in enumerate(path[1:], 1):
                        tracked = env_.move_tip(waypoint, .1)
                        if index in self.settle_after:
                            env_.settle()
                        all_p = env_.poses()
                        pose = all_p[0]
                        if len(bys_init):
                            peak_drift = max(peak_drift, float(np.linalg.norm(all_p[1:, :3, 3] - bys_init, axis=1).max()))
                        poses[candidate, index] = [pose[0, 3], pose[1, 3], np.arctan2(pose[1, 0], pose[0, 0])]
                        heights[candidate, index] = pose[2, 3]
                        tracking[candidate, index] = tracked
                        drifts[candidate, index] = peak_drift
                        trajectory[index] = local @ pose[:3, :3].T + pose[:3, 3]
                        if not tracked:
                            heights[candidate, index + 1:] = heights[candidate, index]
                            tracking[candidate, index:] = False
                            drifts[candidate, index + 1:] = peak_drift
                            self.truncated += 1
                            trajectory[index + 1:] = trajectory[index]
                            poses[candidate, index + 1:] = poses[candidate, index]
                            break
            finally:
                snapshot.restore()
                del env_.tracking_errors[errors:]
                del env_.servo_steps[steps:]
                env_.ik_failures, env_.physics_frames = failures, frames
                self.restore_error = max(self.restore_error, snapshot.error)
            self.oracle_pose_rollouts = poses
            self.oracle_height_rollouts = heights
            self.oracle_tracking_rollouts = tracking
            self.oracle_bystander_drift = drifts
            return result

    class ClutterTeacher(AlignedTeacher):
        def __init__(self):
            model = ClutterPhysicsOracle()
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

        def costs(self, predicted, paths, controls, observed, pose, reachability, pose_rollouts=None):
            values, records = super().costs(predicted, paths, controls, observed, pose, reachability, pose_rollouts=pose_rollouts)
            ids = np.flatnonzero(np.asarray(reachability) < 500.)
            drifts = self.dynamics.oracle_bystander_drift
            prefix = self.execution_commands
            for local_i, index in enumerate(ids):
                d = float(drifts[local_i, prefix])
                records[index]['bystander_drift_m'] = d
                if d > .003:
                    values[index] += 35. * (d - .003)
                if d > .008:
                    values[index] += 3.0
                    records[index]['teacher_prefix_valid'] = False
            return values, records

    return ClutterTeacher()


def run_clutter_episode(factory, robotwin, gripper, student, shape, seed, beta, output):
    from pointworld_robotwin_train.benchmark import rgbd_scene, score
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2 import mppi
    from pointworld_robotwin_v2.control_contract import contract
    if seed in PROTECTED:
        raise ValueError('Protected seed cannot be used for cluttered DAgger')
    rng = np.random.default_rng(seed)
    n_objects = 2 if (seed % 2 == 0) else 3
    other_pool = [s for s in TRAIN_SHAPES if s != shape]
    chosen_others = list(rng.choice(other_pool, size=n_objects - 1, replace=False))
    # Force active object (index 0) to be `shape` by sampling layout and rotating `shape` to index 0
    layout, targets, fallback_tip = generate_multi_object_layout(rng, [shape] + chosen_others, n_objects)
    # Reorder so `shape` is at index 0
    s_idx = next(i for i, item in enumerate(layout) if item[0] == shape)
    if s_idx != 0:
        layout[0], layout[s_idx] = layout[s_idx], layout[0]
        targets[0], targets[s_idx] = targets[s_idx], targets[0]
    goal = targets[0][1]
    geometry = Geometry(shape)
    control = contract(PROFILE)
    folder = output / f'{shape}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)

    row = dict(
        shape=shape, seed=int(seed), n_objects=n_objects, actor='clutter_mixture', beta=float(beta),
        status='time_limit', success=False, steps=0, commands=0, labelled_states=0,
        max_bystander_drift_mm=0.,
    )
    env = factory()
    env.layout, env.rng, env.views = layout, rng, 2
    env.has_targets = False
    samples = []
    started = time.monotonic()
    try:
        env.setup(robotwin, seed)
        actor_ids = [actor.per_scene_id for actor in env.actors]
        robot0, _ = gripper.world_points(env.articulation)
        sc0 = rgbd_scene(env.capture_clip(True), robot0, rng, actor_ids=actor_ids)
        pose0 = geometry.fit(sc0['top_points'], None)
        first_tip = find_safe_approach_xy(env, pose0, goal, geometry, sc0['bystanders'])
        for cand_tip in (first_tip, fallback_tip, np.array([float(np.clip(pose0.xy[0], -.20, .20)), max(-.27, float(pose0.xy[1]) - .07)]), np.array([0., -.24])):
            try:
                env.position_pusher(cand_tip)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError('Initial pusher pose is unreachable')

        base = env.articulation.get_root_pose().to_transformation_matrix()
        teacher = build_clutter_teacher(env, goal, seed, geometry, shape)
        planner = mppi.MPPI(
            None, goal, seed, env.path_costs, samples=24, iterations=2, horizon=20,
            contact_weight=0., precision=True, geometry=geometry, control_profile=PROFILE,
        )
        memory = Memory(geometry.symmetry)
        mixture = np.random.default_rng(seed + 90001)
        feature_rng = np.random.default_rng(seed + 90002)
        generator = student.torch.Generator().manual_seed(seed)
        observed_pose = None
        init_bys = env.poses()[1:, :3, 3].copy()

        for step in range(1, MAX_REPLANS + 1):
            robot, normals = gripper.world_points(env.articulation)
            sc = rgbd_scene(env.capture_clip(True), robot, rng, actor_ids=actor_ids)
            try:
                observed_pose = geometry.fit(sc['top_points'], observed_pose)
            except ValueError:
                row['status'] = 'observation_lost'
                break
            tip = env.tip_position().copy()
            info = phase(geometry, goal, observed_pose, control)
            commands = info['commands']
            memory.update(tip, observed_pose, info['coverage'], info['yaw_error'])
            active_pts = sc['points'][sc['object_mask']]
            sample = make_sample(geometry, goal, observed_pose, tip, active_pts, info, memory, feature_rng)

            forget_plan(teacher)
            teacher.dynamics.observe(sc, robot, normals, base)
            teacher_path = teacher_info = None
            try:
                teacher_path, _, teacher_info = teacher.plan(tip, active_pts, observed_pose)
            except RuntimeError as exc:
                if 'reachability' not in str(exc):
                    raise

            # Student proposes 32 chunks filtered by geometric bystander collision
            paths, order = student.propose(sample, tip, observed_pose, info, planner, generator)
            land_bad = mppi.landing_collision(paths, observed_pose, geometry.distance)
            geo_bad = geometric_bystander_collision(paths, sc['bystanders'], commands)
            student_path = None
            for index in order:
                if land_bad[index] or geo_bad[index]:
                    continue
                if env.path_costs(paths[index:index + 1, :commands + 1])[0] < 500.:
                    student_path = paths[index]
                    break
            if student_path is None:
                student_path = np.broadcast_to(tip.astype(np.float32), paths.shape[1:]).copy()

            use_teacher = teacher_path is not None and (mixture.random() < beta)
            path = teacher_path if use_teacher else student_path
            executed = 0
            for index in range(1, commands + 1):
                if not env.move_tip(path[index], .1):
                    break
                executed += 1
            env.settle()
            metrics = score(env, geometry, goal)
            if len(init_bys):
                drift_mm = float(np.linalg.norm(env.poses()[1:, :3, 3] - init_bys, axis=1).max() * 1000)
                row['max_bystander_drift_mm'] = max(row['max_bystander_drift_mm'], drift_mm)
            row.update(metrics, steps=step, commands=row['commands'] + executed)

            if teacher_path is not None:
                target, valid = encode_chunk(teacher_path[1:commands + 1], tip, observed_pose, info['fine'])
                selected = teacher_info['selected']
                ok_label = bool(selected.get('teacher_prefix_valid', False) and np.isfinite(target).all())
                sample.update(
                    target=target, mask=valid, seed=np.int64(seed), step=np.int16(step),
                    shape=np.int16(ORDER.index(shape)), label_valid=np.bool_(ok_label),
                )
                samples.append(sample)
            print('CLUTTER_STEP', shape, seed, step, 'T' if use_teacher else 'S', round(metrics['coverage'], 3), flush=True)
            if metrics['success']:
                row.update(success=True, status='success')
                break
            if executed == 0:
                row.update(success=False, status='tracking_failure')
                break
        if samples:
            arrays = {key: np.stack([s[key] for s in samples]) for key in SAMPLE_KEYS}
            tmp = folder / 'samples.tmp.npz'
            np.savez_compressed(tmp, **arrays)
            tmp.replace(folder / 'samples.npz')
            row['labelled_states'] = len(samples)
    except (RuntimeError, ValueError, AssertionError) as exc:
        row.update(success=False, status='error', error=str(exc))
    finally:
        env.close()
    row['wall_s'] = time.monotonic() - started
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--robotwin', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--shape', choices=TRAIN_SHAPES, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--beta', type=float, default=.35)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-new', type=int, default=6)
    a = p.parse_args()
    pin_renderer()
    from pointworld_robotwin.perception import GripperSurface
    from pointworld_robotwin_train.scale_collect import task_factory
    from pointworld_robotwin_train.shape_spectrum import register_shapes
    register_shapes()
    factory = task_factory(a.robotwin.resolve(), a.root.resolve() / 'assets', list(ORDER))
    gripper = GripperSurface(a.robotwin.resolve() / 'assets/embodiments/franka-panda/panda.urdf', points_per_link=95)
    student = Student(a.policy, samples=32)
    a.output.mkdir(parents=True, exist_ok=True)
    completed = 0
    for seed in a.seeds:
        trial = a.output / f'{a.shape}-{seed}' / 'trial.json'
        if trial.exists():
            continue
        if completed >= a.max_new:
            raise SystemExit(75)
        row = run_clutter_episode(factory, a.robotwin.resolve(), gripper, student, a.shape, seed, a.beta, a.output)
        atomic(trial, row)
        completed += 1
        print('CLUTTER_EPISODE', json.dumps({k: v for k, v in row.items() if k != 'actual'}), flush=True)


if __name__ == '__main__':
    main()
