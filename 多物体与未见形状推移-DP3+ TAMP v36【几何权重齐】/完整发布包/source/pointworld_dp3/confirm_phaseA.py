"""Evaluate the winning Phase A policy on a separate, fixed seed set."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, ORDER, PROTECTED, TRAIN_SHAPES, atomic
from pointworld_dp3.final_fullrand_pipeline import sharded_single_jobs
from pointworld_dp3.pipeline import Queue, tally


def confirmation_seeds(root, output):
    by_shape = {shape: [86450000 + ORDER.index(shape) * 1000 + i for i in range(12)]
                for shape in TRAIN_SHAPES}
    seeds = {seed for group in by_shape.values() for seed in group}
    if len(seeds) != 84 or seeds.intersection(PROTECTED | set(CODEX_DEV16)):
        raise ValueError('Invalid independent Phase A seed set')
    for path in (root / 'data').glob('*.npz'):
        with np.load(path, allow_pickle=False) as data:
            if 'seed' in data and seeds.intersection(map(int, data['seed'].flat)):
                raise ValueError(f'Independent evaluation seed appears in training data: {path}')
    for path in (root / 'rollouts').rglob('trial.json'):
        if path.is_relative_to(output):
            continue
        seed = path.parent.name.rsplit('-', 1)[-1]
        if seed.isdecimal() and int(seed) in seeds:
            raise ValueError(f'Independent evaluation seed has already been used: {path}')
    return by_shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--version', choices=('v11', 'v12'), required=True)
    args = parser.parse_args()
    root, version = args.root.resolve(), args.version
    config = json.loads((root / 'host.json').read_text())
    config.update(workers_per_gpu=4, max_workers=32)
    source = str(Path(__file__).resolve().parents[1])
    config['pythonpath'] = [source, *(p for p in config['pythonpath'] if p != source)]
    lock_path = root / 'phaseA_v9.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_report = root / 'reports' / f'phaseA-{version}-90plus.json'
        primary = json.loads(source_report.read_text())
        if primary['phase'] != 'complete' or not (primary['single_target_met'] and primary['dev16_zero_regression_met']):
            raise SystemExit('The primary Phase A evaluation has not passed')
        winner = primary['best_single_ensemble']
        policy = primary['ensembles'][winner]
        q = Queue(root, config)
        tag = f'{winner}-independent'
        seeds = confirmation_seeds(root, root / 'rollouts' / 'eval-fullrand' / tag)
        options = {'finger_footprint': True} if version == 'v11' else {'wrist_recovery': True}
        by_shape, jobs = {}, []
        for shape, group in seeds.items():
            by_shape[shape], batch = sharded_single_jobs(
                q, 'eval-fullrand', tag, shape, group, actor='student', policy=policy,
                use_subgoal=True, samples=84, max_replans=36, shard=4, short_fine_micro=True,
                **options,
            )
            jobs.extend(batch)
        p = root / 'reports' / f'phaseA-{version}-independent.json'
        report = dict(phase='running', ensemble=winner, policy=policy, single_seeds=seeds,
                      primary_total=primary['best_single_total'], updated_unix=time.time())
        atomic(p, report)
        try:
            q.require(jobs, f'phaseA_{version}_independent')
            per_shape = {shape: tally(folders) for shape, folders in by_shape.items()}
            counts = tally([folder for folders in by_shape.values() for folder in folders])
            report.update(phase='complete', per_shape=per_shape, aggregate=counts,
                          total=f"{counts['successes']}/{counts['episodes']}",
                          independent_target_met=(counts['episodes'] == 84 and counts['successes'] >= 76
                                                  and counts['errors'] == 0),
                          updated_unix=time.time())
        except BaseException as exc:
            q.stop_owned()
            atomic(p, dict(report, phase='error', error=str(exc), updated_unix=time.time()))
            raise
        atomic(p, report)
        print('PHASE_A_INDEPENDENT_COMPLETE', report['total'], report['independent_target_met'], flush=True)


if __name__ == '__main__':
    main()
