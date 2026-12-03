"""Phase A: control ablation, successful teacher expansion, clean R2, single/dev16 eval.

Run on the configured Linux GPU host with --root; Queue honors host.json GPU limits.
No two-object collection or evaluation is scheduled here.
"""
import argparse
import json
from pathlib import Path
import time

from pointworld_dp3.common import ORDER, PROTECTED, SEED_BLOCKS, TRAIN_SHAPES, atomic


def collection_plan(block):
    """Exact, disjoint Phase A training allocations; validate before writing any jobs."""
    plans = []
    seen = set()
    blocks = set(SEED_BLOCKS.values()) | {block}
    for scene, offset, count, replans in (
        ('full_random', 1200000, 48, 36),
        ('endgame_full_random', 1300000, 32, 24),
    ):
        for shape in TRAIN_SHAPES:
            seeds = [block + offset + ORDER.index(shape) * 10000 + k for k in range(count)]
            for seed in seeds:
                if seed in seen or seed in PROTECTED or any(
                    b + 950000 <= seed <= b + 959999
                    or b + 1100000 <= seed <= b + 1199999 for b in blocks
                ):
                    raise ValueError(f'Unsafe or duplicated Phase A training seed: {seed}')
                seen.add(seed)
            plans.append(dict(scene=scene, shape=shape, seeds=seeds, max_replans=replans))
    return plans


def check_existing_training(root, plans):
    """Refuse reuse of a seed from earlier teacher/DAgger rollouts; allow our own resume."""
    seeds = {seed for p in plans for seed in p['seeds']}
    own = root / 'rollouts' / 'phaseA-r2'
    for path in (root / 'rollouts').rglob('trial.json'):
        if path.is_relative_to(own):
            continue
        row = json.loads(path.read_text())
        if int(row['seed']) in seeds and (row.get('actor') != 'student' or row.get('label')):
            raise ValueError(f'Phase A seed already used for training: {path}')
    # Also check archived data whose rollout folders may have been removed.
    import numpy as np
    for path in (root / 'data').glob('*.npz'):
        if path.name == 'fullrand-clean-r2-successonly.npz':
            continue
        with np.load(path, allow_pickle=False) as data:
            if 'seed' in data and np.isin(data['seed'], list(seeds)).any():
                raise ValueError(f'Phase A seed already present in training data: {path}')


def run_pipeline(q):
    from pointworld_dp3.final_fullrand_pipeline import (
        base_clean_datasets, eval_single_fullrand, eval_standard_dev16,
    )
    from pointworld_dp3.train_clean_and_eval_v5 import v5_diagnostics

    root = q.root
    plans = collection_plan(int(q.config['seed_block']))
    report_path = root / 'reports' / 'phaseA-single-90plus.json'
    rep = json.loads(report_path.read_text()) if report_path.exists() else {}

    def progress(phase, **values):
        rep.update(values, phase=phase, updated_unix=time.time())
        atomic(report_path, rep)

    checkpoint = lambda name: str(root / 'policies' / name / 'best.pt')
    old_clean = checkpoint('G-fullrand-clean')
    e6_ctrl = ','.join([old_clean, old_clean] + [checkpoint(n) for n in (
        'G-merged-r1', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1',
    )])
    progress('stage1_control_eval', seed_audit=dict(
        full_random=336, endgame_full_random=224, unique_training_seeds=560,
        disjoint_from_protected_and_evaluation=True,
        allocations=plans,
    ))
    ctrl = eval_single_fullrand(q, 'E6-clean-v7-ctrl', e6_ctrl, use_subgoal=True, samples=84)
    progress('stage2_collection', single_E6_clean_v7_ctrl=ctrl,
             control_diagnostics=v5_diagnostics(root / 'rollouts' / 'eval-fullrand' / 'E6-clean-v7-ctrl'))

    check_existing_training(root, plans)
    folders, jobs = [], []
    for plan in plans:
        group = q.rollouts(
            f"phaseA-r2/{plan['scene']}", plan['shape'],
            [dict(seed=seed, scene=plan['scene'], hard=False) for seed in plan['seeds']],
            shard=4, actor='teacher', label=True, beta=0.0, use_subgoal=True,
            teacher_memory='persistent', max_replans=plan['max_replans'], seed_block=q.config['seed_block'],
        )
        folders.extend(group.folders)
        jobs.extend(group.jobs)
    q.require(jobs, 'phaseA_collect_560')
    merged = root / 'data' / 'fullrand-clean-r2-successonly.npz'

    def merged_successfully():
        if not merged.exists() or not merged.with_suffix('.json').exists():
            return False
        meta = json.loads(merged.with_suffix('.json').read_text())
        return (meta.get('success_only') is True and meta.get('episodes_seen') == 560
                and meta.get('kept_successful_episodes') == meta.get('episodes'))

    q.require([dict(
        label='merge/fullrand-clean-r2-successonly', kind='cpu', exclusive=False,
        done=merged_successfully,
        command=[*q.base(), 'pointworld_dp3.dataset', 'merge', '--success-only',
                 '--folders', *map(str, folders), '--output', str(merged), '--source', '2'],
    )], 'phaseA_merge_successonly')
    if not merged_successfully():
        raise ValueError('Phase A merge did not produce audited success-only metadata')
    progress('stage3_train', expansion=json.loads(merged.with_suffix('.json').read_text()))

    output = root / 'policies' / 'G-fullrand-clean-r2'

    def trained():
        return ((output / 'best.pt').exists() and (output / 'state').exists()
                and (output / 'state').read_text().strip() == 'complete')

    data = base_clean_datasets(root) + [root / 'data' / 'fullrand-clean-successonly.npz', merged]
    q.require([dict(
        label='train/G-fullrand-clean-r2', kind='gpu', exclusive=True, done=trained,
        command=[
            *q.base(), 'pointworld_dp3.train', '--output', str(output),
            '--data', *map(str, data), '--shapes', *TRAIN_SHAPES,
            '--init', old_clean, '--steps', '24000', '--lr', '1.2e-4',
            '--endgame-weight', '2.4', '--endpoint-weight', '0.35',
            '--width', '320', '--depth', '5', '--cloud-points', '128', '--tip-knn', '32',
            '--solver', 'heun', '--logit-normal', '--sym-aug', '--cloud-noise', '0.0015',
            '--weight-decay', '3e-4', '--device', 'cuda', '--threads', '4', '--seed', '9607',
        ],
    )], 'phaseA_train_clean_r2')
    progress('stage4_full_eval', r2_best=json.loads((output / 'best.json').read_text()))
    r2 = checkpoint('G-fullrand-clean-r2')
    e6_v7 = ','.join([r2, r2, old_clean] + [checkpoint(n) for n in (
        'G-merged-r1', 'G-v3-r0', 'G-v4-r1',
    )])
    single = eval_single_fullrand(q, 'E6-clean-v7', e6_v7, use_subgoal=True, samples=84)
    progress('stage4_dev16_eval', single_E6_clean_v7=single,
             single_v7_diagnostics=v5_diagnostics(root / 'rollouts' / 'eval-fullrand' / 'E6-clean-v7'))
    e5_std = ','.join(checkpoint(n) for n in (
        'G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1',
    ))
    dev16 = eval_standard_dev16(q, 'E5-deadlock-v7', e5_std, samples=80)
    successes, episodes = map(int, single['total'].split('/'))
    baseline = None
    baseline_source = None
    for version in ('v6', 'v5'):
        path = root / 'reports' / f'final-fullrand-{version}.json'
        if path.exists():
            baseline = json.loads(path.read_text()).get(f'standard_dev16_{version}')
            if baseline is not None:
                baseline_source = str(path)
                break
    no_regression = None
    if baseline is not None:
        no_regression = (
            dev16['total'].split('/')[1] == '112' and dev16['errors'] == 0
            and all(dev16['per_shape'].get(shape, 0) >= count
                    for shape, count in baseline['per_shape'].items())
        )
    progress('complete', standard_dev16_v7=dev16,
             single_target_met=episodes == 84 and successes >= 76 and single['errors'] == 0,
             single_target='>=76/84', dev16_baseline=baseline, dev16_baseline_source=baseline_source,
             dev16_zero_regression_met=no_regression)
    print('PHASE_A_COMPLETE', json.dumps(rep, indent=2), flush=True)


def main():
    # The existing Queue and simulator workers run on the Linux training host.
    import fcntl
    from pointworld_dp3.pipeline import Halt, Queue

    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    with (root / 'phaseA_90plus.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Phase A 90plus pipeline already running')
        q = Queue(root, config)
        try:
            run_pipeline(q)
        except BaseException as exc:
            q.stop_owned()
            report_path = root / 'reports' / 'phaseA-single-90plus.json'
            rep = json.loads(report_path.read_text()) if report_path.exists() else {}
            rep.update(phase='halted' if isinstance(exc, Halt) else 'error',
                       error=str(exc), error_type=type(exc).__name__, updated_unix=time.time())
            atomic(report_path, rep)
            if isinstance(exc, Halt):
                raise SystemExit(1)
            raise


if __name__ == '__main__':
    main()
