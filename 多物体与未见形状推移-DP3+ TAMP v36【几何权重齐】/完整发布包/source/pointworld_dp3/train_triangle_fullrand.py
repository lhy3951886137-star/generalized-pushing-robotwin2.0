"""Collect clean triangle recoveries, fine-tune a specialist, and evaluate it in simulation."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, ORDER, PROTECTED, atomic
from pointworld_dp3.final_fullrand_pipeline import base_clean_datasets, sharded_single_jobs
from pointworld_dp3.pipeline import Queue, tally


RUN = 'triangle-fullrand-r3'
FIXED = tuple(range(85955000, 85955012))
INDEPENDENT = tuple(range(86455000, 86455012))
FRESH = tuple(range(86862000, 86862024))
COLLECTION = {
    'full_random': (range(86840000, 86840044), 36),
    'endgame_full_random': (range(86841000, 86841044), 24),
    'hard_full_random': (range(86842000, 86842032), 36),
}


def audit_seeds(root, merged):
    training = set().union(*(set(seeds) for seeds, _ in COLLECTION.values()))
    evaluations = set(FIXED) | set(INDEPENDENT) | set(FRESH)
    benchmarks = evaluations | PROTECTED | set(CODEX_DEV16)
    if len(training) != 120 or not training.isdisjoint(benchmarks):
        raise ValueError('Triangle training and evaluation seeds overlap')
    for path in (root / 'data').glob('*.npz'):
        if path == merged:
            continue
        with np.load(path, allow_pickle=False) as data:
            if 'seed' in data and (training | evaluations).intersection(map(int, data['seed'].flat)):
                raise ValueError(f'Reserved triangle seed is already present in {path}')
    for path in (root / 'rollouts').rglob('trial.json'):
        suffix = path.parent.name.rsplit('-', 1)[-1]
        if not suffix.isdecimal():
            continue
        seed = int(suffix)
        if seed in training and not path.is_relative_to(root / 'rollouts' / RUN):
            raise ValueError(f'Triangle training seed is already used: {path}')
        if seed in FRESH and not path.is_relative_to(root / 'rollouts' / RUN / 'fresh'):
            raise ValueError(f'Triangle confirmation seed is already used: {path}')
    return dict(training={scene: list(seeds) for scene, (seeds, _) in COLLECTION.items()},
                fixed=list(FIXED), independent=list(INDEPENDENT), fresh=list(FRESH))


def summarize(folders, seeds):
    metrics = tally(folders)
    trials = [json.loads(path.read_text()) for folder in folders
              for path in sorted(folder.glob('*/trial.json'))]
    if (len(trials) != len(seeds) or {t['seed'] for t in trials} != set(seeds)
            or any(t['shape'] != 'triangle' or t['actor'] != 'student' or t['teacher_steps'] for t in trials)):
        raise ValueError('Incomplete or mismatched triangle evaluation')
    return dict(metrics, trials=trials)


def evaluate(q, suites, policies, phase):
    jobs, folders = [], {}
    for suite, seeds in suites.items():
        folders[suite] = {}
        for label, policy in policies.items():
            fs, tasks = sharded_single_jobs(
                q, f'{RUN}/{suite}', label, 'triangle', seeds, actor='student', policy=policy,
                use_subgoal=True, max_replans=36, samples=84, shard=3,
                short_fine_micro=True, finger_footprint=True,
            )
            folders[suite][label] = fs
            jobs.extend(tasks)
    q.require(jobs, phase)
    return {suite: {label: summarize(fs, suites[suite]) for label, fs in by_label.items()}
            for suite, by_label in folders.items()}


def run(q, report, path):
    root = q.root

    def save(phase, **fields):
        report.update(fields, phase=phase, updated_unix=time.time())
        atomic(path, report)

    merged = root / 'data' / f'{RUN}-successful.npz'
    seed_audit = audit_seeds(root, merged)
    fixed_report = json.loads((root / 'reports/phaseA-v11-90plus.json').read_text())
    independent_report = json.loads((root / 'reports/phaseA-v11-independent.json').read_text())
    winner = fixed_report['best_single_ensemble']
    baseline = fixed_report['ensembles'][winner].split(',')
    if len(baseline) != 6 or independent_report['ensemble'] != winner:
        raise ValueError('Expected the validated Phase A v11 six-model ensemble')
    warm_start = Path(baseline[0])
    replay = base_clean_datasets(root) + [
        root / 'data/fullrand-clean-successonly.npz', root / 'data/fullrand-clean-r2-successonly.npz',
    ]
    for file in [*map(Path, baseline), *replay]:
        if not file.is_file():
            raise FileNotFoundError(file)
    save('collecting', seed_audit=seed_audit, baseline_ensemble=winner, warm_start=str(warm_start),
         specialist_scope='triangle full_random only')

    folders, jobs = [], []
    for scene, (seeds, replans) in COLLECTION.items():
        group = q.rollouts(
            f'{RUN}/{scene}', 'triangle', [dict(seed=s, scene=scene, hard=False) for s in seeds],
            shard=4, actor='teacher', label=True, beta=0.0, use_subgoal=True, max_replans=replans,
            teacher_memory='persistent', seed_block=q.config['seed_block'],
        )
        folders.extend(group.folders)
        jobs.extend(group.jobs)
    q.require(jobs, 'triangle_collect_120')

    meta_path = merged.with_suffix('.json')

    def merged_ok():
        if not merged.exists() or not meta_path.exists():
            return False
        meta = json.loads(meta_path.read_text())
        return (meta.get('success_only') is True and meta.get('episodes_seen') == 120
                and meta.get('kept_successful_episodes') == meta.get('episodes'))

    q.require([dict(label=f'merge/{RUN}', kind='cpu', exclusive=False, done=merged_ok,
                    command=[*q.base(), 'pointworld_dp3.dataset', 'merge', '--success-only', '--folders',
                             *map(str, folders), '--output', str(merged), '--source', '2'])], 'triangle_merge')
    with np.load(merged, allow_pickle=False) as data:
        if (not set(map(int, data['seed'].flat)).issubset(set().union(*(set(x[0]) for x in COLLECTION.values())))
                or not np.all(data['shape'] == ORDER.index('triangle'))):
            raise ValueError('Triangle specialist data failed its seed and shape audit')
    output = root / 'policies' / 'G-triangle-fullrand-r3'

    def trained():
        return ((output / 'state').exists() and (output / 'state').read_text().strip() == 'complete'
                and (output / 'best.pt').exists())

    save('training', expansion=json.loads(meta_path.read_text()), checkpoint=str(output / 'best.pt'), train_steps=12000)
    q.require([dict(
        label='train/G-triangle-fullrand-r3', kind='gpu', exclusive=True, done=trained,
        command=[*q.base(), 'pointworld_dp3.train', '--output', str(output), '--data', *map(str, [*replay, merged]),
                 '--shapes', 'triangle', '--init', str(warm_start), '--steps', '12000', '--lr', '7e-5',
                 '--endgame-weight', '1.65', '--endpoint-weight', '0.35', '--width', '320', '--depth', '5',
                 '--cloud-points', '128', '--tip-knn', '32', '--solver', 'heun', '--logit-normal', '--sym-aug',
                 '--cloud-noise', '0.0015', '--weight-decay', '3e-4', '--device', 'cuda', '--threads', '4', '--seed', '16305'],
    )], 'triangle_train_r3')
    specialist = str(output / 'best.pt')
    recipes = {
        'specialist-one': ','.join([specialist, *baseline[1:]]),
        'specialist-two': ','.join([specialist, *baseline[1:4], specialist, baseline[5]]),
    }
    save('benchmarking', training_best=json.loads((output / 'best.json').read_text()), specialist_ensembles=recipes)
    benchmarks = evaluate(q, {'fixed': FIXED, 'independent': INDEPENDENT}, recipes, 'triangle_benchmark_48')
    reference = {'fixed': fixed_report['single_results'][winner]['per_shape']['triangle'],
                 'independent': independent_report['per_shape']['triangle']}

    def score(label):
        gains = [benchmarks[suite][label]['successes'] - before['successes'] for suite, before in reference.items()]
        errors = sum(results[label]['errors'] for results in benchmarks.values())
        return -errors, min(gains), sum(gains)

    selected = max(recipes, key=score)
    save('confirming', benchmarks=benchmarks, baseline_triangle=reference, selected_ensemble=selected)
    fresh = evaluate(q, {'fresh': FRESH}, {'baseline': ','.join(baseline), selected: recipes[selected]},
                     'triangle_fresh_48')['fresh']
    gain = fresh[selected]['successes'] - fresh['baseline']['successes']
    accepted = score(selected)[0] == 0 and score(selected)[1] >= 0 and score(selected)[2] > 0 and gain > 0 and fresh[selected]['errors'] == 0
    save('complete', fresh=fresh, accepted=accepted,
         deployment=dict(triangle_policy=recipes[selected], other_shapes_policy=','.join(baseline),
                         recommended=accepted, controller='v11'))
    print('TRIANGLE_TRAINING_COMPLETE', selected, 'accepted', accepted,
          'known', score(selected), 'fresh', fresh['baseline']['successes'], fresh[selected]['successes'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    source = str(Path(__file__).resolve().parents[1])
    config.update(workers_per_gpu=4, max_workers=32,
                  pythonpath=[source, *(p for p in config['pythonpath'] if p != source)])
    with (root / 'phaseA_v9.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(root, config)
        path = root / 'reports' / f'{RUN}.json'
        report = {}
        try:
            run(q, report, path)
        except BaseException as exc:
            q.stop_owned()
            atomic(path, dict(report, phase='error', error=str(exc), updated_unix=time.time()))
            raise


if __name__ == '__main__':
    main()
