"""Decision-state datasets: rebuild recorded T teacher episodes or merge rollout shards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from pointworld_dp3.common import ORDER, PROFILE, PROTECTED, atomic, file_sha256
from pointworld_dp3.features import Memory, folded, make_sample, phase

KEYS = (
    'cloud', 'goal', 'state', 'target', 'mask', 'fine', 'commands', 'coverage', 'stagnant',
    'tip', 'pose', 'goal_pose', 'seed', 'step', 'shape', 'source', 'held',
)


def held_out(seed):
    """Episode-level validation split for rollout data (recorded T keeps its audited split)."""
    return int(hashlib.sha256(f'dp3-dagger-v2:{int(seed)}'.encode()).hexdigest()[:8], 16) % 10 == 0


def recorded_episode(job):
    """Rebuild every decision state of one audited T teacher episode with exact cadence & 1-step history."""
    path, shape, held = job
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.control_contract import contract
    from pointworld_robotwin_v2.geometry import Pose, rigid_fit
    path = Path(path)
    geometry = Geometry(shape)
    control = contract(PROFILE)
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ('points', 'point_mask', 'tips', 'commands', 'prefix_end', 'goal_points', 'poses')}
        seed = int(z['seed'])
        if not bool(z['success']):
            raise ValueError(f'{path}: demonstrations must be successful episodes')
    if seed in PROTECTED:
        raise ValueError(f'{path}: protected evaluation seed')
    lines = path.with_name(f'{seed}-steps.jsonl').read_text().splitlines()
    logs = [json.loads(line) for line in lines if line.strip()]
    ends = np.flatnonzero(data['prefix_end']) + 1
    starts = np.r_[0, ends[:-1]]
    if len(logs) != len(ends):
        raise ValueError(f'{path}: {len(logs)} logged decisions for {len(ends)} executed prefixes')
    template = geometry.samples[np.linspace(0, len(geometry.samples) - 1, 256, dtype=int)]
    turn, shift, error = rigid_fit(template, data['goal_points'][:, :2])
    if error > 1e-5:
        raise ValueError(f'{path}: cannot reconstruct the recorded goal')
    goal = Pose(shift, float(np.arctan2(turn[1, 0], turn[0, 0])))
    memory = Memory(geometry.symmetry)
    rng = np.random.default_rng(seed)
    rows, audit = [], []
    for index, (start, end) in enumerate(zip(starts, ends)):
        plan = logs[index]['plan']
        observed = plan['observed_pose']
        pose = Pose(np.asarray(observed['xy'], float), float(observed['yaw']), float(observed.get('fit_error_m', 0.)))
        tip = data['tips'][start].astype(np.float64)
        # Compute student features strictly from student's own RGB-D registered pose (zero GT).
        # Allow 2e-3 coverage tolerance for 1-2 boundary sample flips from float32 goal_points reconstruction.
        info = phase(geometry, goal, pose, control)
        if (end - start != plan['execution_commands']
                or abs(info['coverage'] - plan['observed_coverage']) > 2e-3
                or np.linalg.norm(tip - np.asarray(plan['current_tip'])) > 1e-5):
            raise ValueError(f'{path} decision {index}: replayed cadence differs from recorded log')
        memory.update(tip, pose, info['coverage'], info['yaw_error'])
        row = make_sample(geometry, goal, pose, tip, data['points'][start][data['point_mask'][start]],
                          info, memory, rng, data['commands'][start:end])
        row.update(seed=np.int64(seed), step=np.int16(index + 1), shape=np.int16(ORDER.index(shape)),
                   source=np.int16(0), held=np.bool_(held))
        rows.append(row)
        actual = data['poses'][start, 0]
        audit.append([
            1000 * np.linalg.norm(actual[:2, 3] - pose.xy),
            np.degrees(abs(folded(np.arctan2(actual[1, 0], actual[0, 0]) - pose.yaw, geometry.symmetry))),
            float(memory.rotation == bool(plan['rotation_phase'])),
            float(info['commands'] == plan['execution_commands']),
        ])
    return {k: np.stack([r[k] for r in rows]) for k in KEYS}, np.asarray(audit)


def build_recorded(audit_path, output, shape, workers, remap=None):
    listing = json.loads(Path(audit_path).read_text())

    def local(path):
        return path.replace(remap[0], remap[1]) if remap else path

    jobs = [(local(p), shape, False) for p in listing['train']] + [(local(p), shape, True) for p in listing['validation']]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(recorded_episode, jobs, chunksize=8))
    arrays = {k: np.concatenate([r[0][k] for r in results]) for k in KEYS}
    audit = np.concatenate([r[1] for r in results])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    report = dict(
        schema='dp3_dagger_decisions_v2',
        shape=shape,
        episodes=len(jobs),
        held_out_episodes=len(listing['validation']),
        decisions=int(len(arrays['seed'])),
        fine_decisions=int(arrays['fine'].sum()),
        short_prefix_decisions=int((arrays['commands'] == 3).sum()),
        registration_error_mm=dict(mean=float(audit[:, 0].mean()), p95=float(np.percentile(audit[:, 0], 95)),
                                   max=float(audit[:, 0].max())),
        registration_error_deg=dict(mean=float(audit[:, 1].mean()), p95=float(np.percentile(audit[:, 1], 95)),
                                    max=float(audit[:, 1].max())),
        student_rotation_flag_matches_teacher=float(audit[:, 2].mean()),
        student_cadence_matches_teacher=float(audit[:, 3].mean()),
        cadence_replayed_exactly=True,
        source_manifest_sha256=listing.get('manifest_sha256'),
        policy_inputs='SE(2)-invariant object-frame cloud, goal cloud, tip, 1-step history, wall clearances; no GT pose',
        sha256=file_sha256(output),
    )
    atomic(output.with_suffix('.json'), report)
    return report


def merge_rollouts(folders, output, source, success_only=False):
    """Collect teacher-labelled decision states from committed rollout episodes."""
    parts, episodes, dropped = [], 0, 0
    episodes_seen = 0
    for folder in folders:
        for trial in sorted(Path(folder).glob('*/trial.json')):
            episodes_seen += 1
            row = json.loads(trial.read_text())
            if success_only and row.get('success') is not True:
                continue
            samples = trial.with_name('samples.npz')
            if row['status'] == 'error' or not samples.exists():
                continue
            if row['seed'] in PROTECTED:
                raise ValueError(f'{trial}: protected evaluation seed in training data')
            with np.load(samples, allow_pickle=False) as z:
                keep = z['label_valid'].astype(bool)
                dropped += int((~keep).sum())
                if not keep.any():
                    continue
                part = {k: z[k][keep] for k in KEYS if k not in ('source', 'held')}
            count = len(part['seed'])
            part['source'] = np.full(count, source, np.int16)
            part['held'] = np.full(count, held_out(row['seed']), bool)
            parts.append(part)
            episodes += 1
    if not parts:
        raise ValueError('No labelled decision states to merge')
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    shapes = {ORDER[i]: int((arrays['shape'] == i).sum()) for i in np.unique(arrays['shape'])}
    report = dict(
        schema='dp3_dagger_decisions_v2',
        source=source,
        episodes=episodes,
        decisions=int(len(arrays['seed'])),
        decisions_by_shape=shapes,
        fine_decisions=int(arrays['fine'].sum()),
        held_out_decisions=int(arrays['held'].sum()),
        dropped_invalid_teacher_prefixes=dropped,
        sha256=file_sha256(output),
    )
    if success_only:
        report.update(success_only=True, episodes_seen=episodes_seen,
                      kept_successful_episodes=episodes)
    atomic(output.with_suffix('.json'), report)
    return report


def load(paths, shapes=None, state_dim=None):
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            parts.append({k: z[k] for k in KEYS})
    if not parts:
        raise ValueError('No datasets supplied')
    width = max(p['state'].shape[1] for p in parts) if state_dim is None else int(state_dim)
    for part in parts:
        current = part['state'].shape[1]
        if current > width:
            raise ValueError(f'Dataset state width {current} exceeds requested state_dim={width}')
        if current < width:
            part['state'] = np.pad(part['state'].astype(np.float32), ((0, 0), (0, width - current)),
                                   constant_values=1.)
    data = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    if shapes is not None:
        keep = np.isin(data['shape'], [ORDER.index(s) for s in shapes])
        data = {k: v[keep] for k, v in data.items()}
    if not len(data['seed']) or not (~data['held']).any():
        raise ValueError('No training decision states for the requested shapes')
    return data


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('recorded')
    a.add_argument('--audit', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--shape', default='T')
    a.add_argument('--workers', type=int, default=8)
    a.add_argument('--remap', nargs=2)
    b = sub.add_parser('merge')
    b.add_argument('--folders', type=Path, nargs='+', required=True)
    b.add_argument('--output', type=Path, required=True)
    b.add_argument('--source', type=int, required=True)
    b.add_argument('--success-only', action='store_true')
    args = p.parse_args()
    if args.command == 'recorded':
        report = build_recorded(args.audit, args.output, args.shape, args.workers, args.remap)
    else:
        report = merge_rollouts(args.folders, args.output, args.source, success_only=args.success_only)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
