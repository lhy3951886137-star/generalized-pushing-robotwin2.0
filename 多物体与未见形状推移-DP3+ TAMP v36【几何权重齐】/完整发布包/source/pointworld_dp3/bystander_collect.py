"""Clean RGB-D, 40-state multi-object teacher demonstrations (Phase 3b)."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, ORDER, PROFILE, PROTECTED, TRAIN_SHAPES, atomic
from pointworld_dp3.features import HORIZON, Memory, encode_chunk, make_sample, phase
from pointworld_dp3.rollout import (
    SAMPLE_KEYS, build_teacher, closed_panda_footprint, forget_plan, pin_renderer, set_teacher_goal,
)
from pointworld_dp3.safety_shield import geometric_bystander_collision, swept_object_bystander_collision
from pointworld_dp3.subgoal_planner import compute_active_subgoal


def validate_episode(shape, episode):
    seed, count = episode['seed'], episode['n_objects']
    if (shape not in TRAIN_SHAPES or type(seed) is not int or not 89400000 <= seed <= 89799999
            or seed in PROTECTED or seed in CODEX_DEV16 or count not in (2, 3)
            or episode.get('mode') not in ('regular', 'near_edge', 'tight_bystander')):
        raise ValueError('Invalid Phase 3b shape, seed, object count, or layout mode')


def generate_bystander_layout(rng, shape, n_objects, mode='regular'):
    """Independent 360-degree poses, with a close start/corridor/goal bystander."""
    from shapely.geometry import LineString
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose

    chosen = [shape, *map(str, rng.choice(TRAIN_SHAPES, n_objects - 1))]
    for _ in range(600):
        layout, targets, starts, goals = [], [], [], []
        for index, sh in enumerate(chosen):
            for _ in range(200):
                xy = rng.uniform([-.23, -.28], [.23, .20])
                yaw = float(rng.uniform(-np.pi, np.pi))
                poly = footprint(sh, xy, yaw)
                margin = TABLE_REGION.buffer(-.018)
                if not margin.contains(poly) or any(poly.distance(p) < .022 for p in starts):
                    continue
                if index == 0 and mode == 'near_edge' and TABLE_REGION.boundary.distance(poly) > .055:
                    continue
                layout.append((sh, xy, yaw))
                starts.append(poly)
                break
            else:
                break
        if len(layout) != n_objects:
            continue
        for index, (sh, xy, _) in enumerate(layout):
            for _ in range(250):
                gxy = rng.uniform([-.23, -.28], [.23, .20])
                gyaw = float(rng.uniform(-np.pi, np.pi))
                poly = footprint(sh, gxy, gyaw)
                if not .055 < np.linalg.norm(gxy - xy) < .30:
                    continue
                if (not TABLE_REGION.buffer(-.020).contains(poly)
                        or any(poly.distance(p) < .022 for p in goals)
                        or any(poly.distance(p) < .020 for j, p in enumerate(starts) if j != index)):
                    continue
                targets.append((sh, Pose(gxy, gyaw)))
                goals.append(poly)
                break
            else:
                break
        if len(targets) != n_objects:
            continue
        corridor = LineString([layout[0][1], targets[0][1].xy])
        if not any(min(p.distance(starts[0]), p.distance(goals[0]), p.distance(corridor)) < (.085 if mode == 'tight_bystander' else .15)
                   for p in starts[1:]):
            continue
        from shapely.geometry import Point
        from pointworld_dp3.multi_object import initial_tip_for_layout
        first_tip = initial_tip_for_layout(starts)
        if all(Point(*first_tip).distance(p) > .030 for p in starts):
            return layout, targets, first_tip
    raise ValueError('Could not sample a valid crowded training layout')


def bystander_drift_mm(before, after, geometries):
    """Maximum boundary-point displacement, including yaw (teacher telemetry only)."""
    drift = 0.
    for j in range(1, len(geometries)):
        polygon = geometries[j].polygon
        a = polygon @ before[j][:2, :2].T + before[j][:2, 3]
        b = polygon @ after[j][:2, :2].T + after[j][:2, 3]
        drift = max(drift, float(np.linalg.norm(a - b, axis=1).max()) * 1000,
                    float(np.linalg.norm(after[j][:3, 3] - before[j][:3, 3])) * 1000)
    return drift


def safe_prefix(path, pose, geometry, bystanders, commands, env):
    paths = np.asarray(path, dtype=np.float64)[None]
    if paths.shape[1] < commands + 1 or not np.isfinite(paths).all():
        return False
    return bool(not geometric_bystander_collision(paths, bystanders, commands)[0]
                and not swept_object_bystander_collision(paths, pose, geometry, bystanders, commands)[0]
                and env.path_costs(paths[:, :commands + 1])[0] < 500.)


def run_episode(factory, robotwin, gripper, shape, episode, output, fingers):
    from pointworld_robotwin_train.benchmark import rgbd_scene
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.control_contract import contract
    from pointworld_dp3.contact_escaper import plan_clearance_escape
    from pointworld_dp3.multi_object import object_coverage

    validate_episode(shape, episode)
    seed, count = episode['seed'], episode['n_objects']
    folder = output / f'{shape}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    row = dict(shape=shape, **episode, actor='teacher', state_dim=40, max_replans=38,
               status='time_limit', success=False, steps=0, commands=0, labelled_states=0,
               max_bystander_drift_mm=0., minor_bumps=0)
    rng, feature_rng = np.random.default_rng(seed), np.random.default_rng(seed + 91001)
    env, samples, steps = factory(), [], []
    started = time.monotonic()
    try:
        layout, targets, first_tip = generate_bystander_layout(rng, shape, count, episode['mode'])
        geometries = [Geometry(sh) for sh, _, _ in layout]
        geometry, goal = geometries[0], targets[0][1]
        env.layout, env.rng, env.views = layout, rng, 2
        env.has_targets, env.target_layout = True, targets
        env.setup(robotwin, seed)
        initial = env.poses().copy()
        env.position_pusher(first_tip)
        # Include placement disturbance in episode acceptance, never in student inputs.
        placement_drift = bystander_drift_mm(initial, env.poses(), geometries)
        row['max_bystander_drift_mm'] = placement_drift
        row['minor_bumps'] = int(placement_drift > 6.)
        if placement_drift > 12.:
            row['status'] = 'bystander_disturbance'
            return row
        actor_ids = [a.per_scene_id for a in env.actors]
        base = env.articulation.get_root_pose().to_transformation_matrix()
        control, memory = contract(PROFILE), Memory(geometry.symmetry)
        teacher, previous_goal, observed = None, None, None
        for step in range(1, 39):
            robot, normals = gripper.world_points(env.articulation)
            sc = rgbd_scene(env.capture_clip(True), robot, rng, actor_ids=actor_ids)
            observed = geometry.fit(sc['top_points'], observed)
            subgoal, final_leg, _ = compute_active_subgoal(observed, goal, geometry, bystanders=sc['bystanders'])
            if teacher is None:
                teacher = build_teacher(env, subgoal, seed, geometry, shape)
            else:
                changed = (np.linalg.norm(subgoal.xy - previous_goal.xy) > .005
                           or abs(subgoal.yaw - previous_goal.yaw) > .05)
                set_teacher_goal(teacher, subgoal)
                if changed:
                    forget_plan(teacher)
            previous_goal = subgoal
            tip = env.tip_position().copy()
            info = phase(geometry, subgoal, observed, control)
            if not final_leg:
                info.update(fine=False, fine_step=float(control.fine_limit(0.0)), commands=6)
            teacher.dynamics.observe(sc, robot, normals, base)
            path, _, plan_info = teacher.plan(tip, sc['points'][sc['object_mask']], observed)
            commands = min(HORIZON, int(plan_info['execution_commands']))
            teacher_valid = bool(plan_info['selected'].get('teacher_prefix_valid', False))
            bad_plan = commands < 1 or not teacher_valid or not safe_prefix(
                path, observed, geometry, sc['bystanders'], commands, env,
            )
            if bad_plan:
                queue, _ = plan_clearance_escape(tip, observed, subgoal, teacher, env, geometry,
                                                 sc['bystanders'], fingers)
                if queue is None or len(queue) == 0:
                    row['status'] = 'no_safe_plan'
                    break
                commands = min(HORIZON, len(queue))
                path = np.vstack([tip, queue[:commands]])
                bad_plan = not safe_prefix(path, observed, geometry, sc['bystanders'], commands, env)
                if bad_plan:
                    row['status'] = 'no_safe_plan'
                    break
                forget_plan(teacher)
            info['commands'] = commands
            memory.update(tip, observed, info['coverage'], info['yaw_error'])
            sample = make_sample(geometry, subgoal, observed, tip, sc['points'][sc['object_mask']],
                                 info, memory, feature_rng, bystanders=sc['bystanders'],
                                 include_bystander_sectors=True)
            before = env.poses().copy()
            executed, step_drift = 0, 0.
            for target in path[1:commands + 1]:
                ok = env.move_tip(target, .1)
                step_drift = max(step_drift, bystander_drift_mm(before, env.poses(), geometries))
                if not ok:
                    break
                executed += 1
            env.settle()
            teacher.advance(executed)
            after = env.poses().copy()
            step_drift = max(step_drift, bystander_drift_mm(before, after, geometries))
            row['max_bystander_drift_mm'] = max(row['max_bystander_drift_mm'], step_drift,
                                               bystander_drift_mm(initial, after, geometries))
            row['minor_bumps'] += int(step_drift > 6.)
            target, mask = encode_chunk(path[1:commands + 1], tip, observed, info['fine'])
            sample.update(target=target, mask=mask, seed=np.int64(seed), step=np.int16(step),
                          shape=np.int16(ORDER.index(shape)),
                          label_valid=np.bool_(executed == commands and step_drift <= 6. and not bad_plan))
            samples.append(sample)
            coverage, stable, _ = object_coverage(env, 0, geometry, goal)
            row.update(coverage=coverage, steps=step, commands=row['commands'] + executed)
            steps.append(dict(step=step, commands=commands, executed=executed, coverage=coverage,
                              bystander_drift_mm=step_drift, bad_plan=bool(bad_plan),
                              label_valid=bool(sample['label_valid'])))
            acceptable = row['max_bystander_drift_mm'] <= 12. and row['minor_bumps'] <= 1
            if not acceptable:
                row['status'] = 'bystander_disturbance'
                break
            if coverage >= .90 and stable:
                row.update(success=True, status='success')
                break
            if executed != commands:
                row['status'] = 'tracking_failure'
                break
    except (RuntimeError, ValueError, AssertionError) as exc:
        row.update(success=False, status='error', error=str(exc))
    finally:
        env.close()
        if samples:
            temporary = folder / 'samples.tmp.npz'
            np.savez_compressed(temporary, **{k: np.stack([s[k] for s in samples]) for k in SAMPLE_KEYS})
            temporary.replace(folder / 'samples.npz')
            row['labelled_states'] = sum(bool(s['label_valid']) for s in samples)
        row['wall_s'] = time.monotonic() - started
        atomic(folder / 'steps.json', steps)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'robotwin', 'spec', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--max-new', type=int, default=5)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    for episode in spec['episodes']:
        validate_episode(spec['shape'], episode)
    seeds = [e['seed'] for e in spec['episodes']]
    if len(seeds) != len(set(seeds)):
        raise ValueError('Duplicate episode seeds')
    sealed = json.loads((Path(__file__).resolve().parents[2] / 'reports' /
                         'unrestricted-two-object-seeds.json').read_text())
    if set(seeds) & (set(sealed['validation']) | set(sealed['development'])):
        raise ValueError('Collection overlaps sealed or development seeds')
    pin_renderer()
    from pointworld_robotwin.perception import GripperSurface
    from pointworld_robotwin_train.scale_collect import task_factory
    from pointworld_robotwin_train.shape_spectrum import register_shapes
    register_shapes()
    factory = task_factory(args.robotwin.resolve(), args.root.resolve() / 'assets', list(TRAIN_SHAPES))
    gripper = GripperSurface(args.robotwin.resolve() / 'assets/embodiments/franka-panda/panda.urdf', points_per_link=95)
    fingers = closed_panda_footprint(args.robotwin.resolve())
    completed = 0
    for episode in spec['episodes']:
        trial = args.output / f'{spec["shape"]}-{episode["seed"]}' / 'trial.json'
        if trial.exists():
            saved = json.loads(trial.read_text())
            if saved['shape'] != spec['shape'] or any(saved.get(k) != v for k, v in episode.items()):
                raise ValueError(f'Changed collection specification: {trial}')
            continue
        if completed >= args.max_new:
            raise SystemExit(75)
        row = run_episode(factory, args.robotwin.resolve(), gripper, spec['shape'], episode, args.output, fingers)
        atomic(trial, row)
        completed += 1
        print('BYSTANDER_EPISODE', json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
