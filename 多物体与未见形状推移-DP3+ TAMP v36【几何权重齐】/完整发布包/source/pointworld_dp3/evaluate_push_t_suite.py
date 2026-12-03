"""Evaluate the release candidate on paired, reproducible Push-T simulation cases."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, HELD_OUT, ORDER, TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.final_fullrand_pipeline import sharded_single_jobs
from pointworld_dp3.pipeline import Queue


STANDARD = ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')
GENERAL = ('G-fullrand-clean-r2', 'G-fullrand-clean', 'G-merged-r1',
           'G-v3-r0', 'G-v4-r0', 'G-v4-r1')
TRIANGLE = ('G-triangle-fullrand-r3', *GENERAL[1:4], 'G-triangle-fullrand-r3', GENERAL[-1])
RECOVERY = ('--phase-a-transfer', '--stall-recovery', '--blocker-recovery',
            '--finish-recovery', '--terminal-alignment', '--compact-terminal')
MULTI_GATES = {('normal', 2): .80, ('random', 2): .90,
               ('normal', 3): .65, ('random', 3): .65}


def make_plan(block):
    plan = {}
    for index, shape in enumerate(ORDER):
        normal = list(CODEX_DEV16) if shape == 'T' else [
            seed_for(block, 'dev', shape, k) for k in range(16)
        ]
        random = list(range(88100000 + index * 1000, 88100024 + index * 1000))
        for mode, seeds in (('normal', normal), ('random', random)):
            policy = STANDARD if mode == 'normal' else TRIANGLE if shape == 'triangle' else GENERAL
            plan[f'single-{mode}-{shape}'] = dict(
                kind='single', mode=mode, policy=policy, seeds=seeds, group='held-out' if shape in HELD_OUT else 'core',
                shape=shape, samples=80 if mode == 'normal' else 84,
            )

    for index, (mode, n_objects) in enumerate(MULTI_GATES):
        start = 88200000 + 1000 * index
        seeds = list(range(start, start + 24))
        stress = []
        for seed in range(start + 100, start + 300):
            chosen = np.random.default_rng(seed).choice(ORDER, size=n_objects, replace=False)
            if any(shape in HELD_OUT for shape in chosen):
                stress.append(seed)
            if len(stress) == 8:
                break
        if len(stress) != 8:
            raise RuntimeError('Insufficient held-out multi-object cases')
        for group, pool, cases in (('core', TRAIN_SHAPES, seeds), ('held-out', ORDER, stress)):
            for shield in (False, True):
                tag = f'multi-{mode}-n{n_objects}-{group}-{"4a" if shield else "geo"}'
                plan[tag] = dict(
                    kind='multi', mode=mode, policy=STANDARD if mode == 'normal' else GENERAL,
                    seeds=cases, group=group, shape_pool=pool, n_objects=n_objects, shield_4a=shield,
                    samples=80 if mode == 'normal' else 84,
                    recovery=mode == 'random' and n_objects == 2,
                )
    return plan


def policy_spec(root, members):
    return ','.join(str(root / 'policies' / member / 'best.pt') for member in members)


def verify_input(root, base, plan, config):
    members = sorted({member for case in plan.values() for member in case['policy']})
    weights = {member: Path(policy_spec(root, (member,))) for member in members}
    for name, field in (('base-4a', 'checkpoint_4a'), ('delta-4a', 'delta_4a')):
        weights[name] = Path(config[field])
    digests = {}
    for name, path in weights.items():
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        digests[name] = dict(sha256=digest.hexdigest(), bytes=path.stat().st_size)

    seeds = {seed for case in plan.values() for seed in case['seeds']}
    datasets = sorted((base / 'data').glob('*.npz'))
    audited = []
    for path in datasets:
        with np.load(path, allow_pickle=False) as data:
            if 'seed' not in data:
                continue
            overlap = seeds.intersection(map(int, data['seed'].flat))
            if overlap:
                raise ValueError(f'Test seeds found in {path.name}: {sorted(overlap)}')
            audited.append(path.name)
    if not audited:
        raise ValueError('No training dataset seed fields were audited')
    return digests, audited


def multi_jobs(q, tag, case, shard=4):
    folder = q.root / 'rollouts' / tag
    folder.mkdir(parents=True, exist_ok=True)
    count = str(case['n_objects'])
    options = []
    if case['mode'] == 'random':
        options.append('--full-random')
    if case['recovery']:
        options.extend(RECOVERY)
    if case['shield_4a']:
        options.extend(('--shield-4a', '--checkpoint-4a', q.config['checkpoint_4a'],
                        '--delta-4a', q.config['delta_4a']))

    jobs = []
    for start in range(0, len(case['seeds']), shard):
        seeds = case['seeds'][start:start + shard]
        trials = [folder / f'multi{count}-{seed}' / 'trial.json' for seed in seeds]
        jobs.append(dict(
            label=f'{tag}/{start // shard}', kind='gpu', exclusive=case['shield_4a'],
            done=lambda trials=trials: all(trial.is_file() for trial in trials),
            command=[*q.base(), 'pointworld_dp3.multi_object', '--root', str(q.root),
                     '--robotwin', q.config['robotwin'], '--output', str(folder),
                     '--policy', policy_spec(q.root, case['policy']), '--n-objects', count,
                     '--shapes', *case['shape_pool'], '--seeds', *map(str, seeds),
                     '--max-new', str(len(seeds)), '--samples', str(case['samples']), '--use-subgoal', *options],
        ))
    return [folder], jobs


def single_jobs(q, tag, case):
    shape, seeds = case['shape'], case['seeds']
    policy = policy_spec(q.root, case['policy'])
    if case['mode'] == 'random':
        return sharded_single_jobs(
            q, 'single-random', tag, shape, seeds, actor='student', policy=policy,
            samples=case['samples'], short_fine_micro=True, finger_footprint=True,
        )
    rows = [dict(seed=seed, scene='benchmark', hard=False) for seed in seeds]
    group = q.rollouts('single-normal', shape, rows, 4, actor='student', label=False,
                       beta=0.0, policy=policy, samples=case['samples'])
    return group.folders, group.jobs


def collect(folders, case):
    rows = [json.loads(path.read_text()) for folder in folders for path in folder.glob('*/trial.json')]
    if sorted(row['seed'] for row in rows) != sorted(case['seeds']):
        raise ValueError(f'Missing, duplicate, or unexpected trials in {folders}')
    single = case['kind'] == 'single'
    shape_counts = Counter()
    for row in rows:
        if single:
            expected_scene = 'benchmark' if case['mode'] == 'normal' else 'full_random'
            if (row['shape'], row['scene']) != (case['shape'], expected_scene):
                raise ValueError(f'Unexpected single trial identity: {row["seed"]}')
            shape_counts.update((row['shape'],))
            continue
        if (row['n_objects'] != case['n_objects'] or row['shield_4a'] != case['shield_4a']
                or row['full_random'] != (case['mode'] == 'random')):
            raise ValueError(f'Unexpected multi trial identity: {row["seed"]}')
        if case['group'] == 'held-out' and not set(row['shapes']).intersection(HELD_OUT):
            raise ValueError(f'Held-out object missing from trial: {row["seed"]}')
        shape_counts.update(row['shapes'])

    key = 'success' if single else 'all_success'
    successes = sum(bool(row[key]) for row in rows)
    statuses = Counter(row['status'] for row in rows)
    out = dict(episodes=len(rows), successes=successes, rate=successes / len(rows),
               statuses=statuses, errors=statuses['error'], shape_counts=shape_counts,
               failed_seeds=sorted(row['seed'] for row in rows if not row[key]),
               mean_replans=mean(row['steps' if single else 'total_replans'] for row in rows))
    if not single:
        out.update(objects_succeeded=sum(row['objects_succeeded'] for row in rows),
                   objects_total=len(rows) * case['n_objects'],
                   bystander_disturbances_over_10mm=sum(row['bystander_disturbances_over_10mm'] for row in rows),
                   shield_queries=sum(row['shield4a_queries'] for row in rows),
                   layouts={row['seed']: row['shapes'] for row in rows})
    return out


def release_gate(plan, results):
    checks = {}
    for mode in ('normal', 'random'):
        for group, minimum in (('core', .90), ('held-out', .70)):
            subset = [results[tag] for tag, case in plan.items() if case['kind'] == 'single'
                      and case['mode'] == mode and case['group'] == group]
            successes = sum(result['successes'] for result in subset)
            episodes = sum(result['episodes'] for result in subset)
            checks[f'single-{mode}-{group}'] = dict(rate=successes / episodes, minimum=minimum)
        for shape in ('triangle', 'pentagon'):
            tag = f'single-{mode}-{shape}'
            checks[tag] = dict(rate=results[tag]['rate'], minimum=.75)
    for tag, case in plan.items():
        if case['kind'] == 'multi' and case['group'] == 'core':
            checks[tag] = dict(rate=results[tag]['rate'], minimum=MULTI_GATES[case['mode'], case['n_objects']])
    for check in checks.values():
        check['passed'] = check['rate'] >= check['minimum']
    errors = sum(result['errors'] for result in results.values())
    return dict(passed=errors == 0 and all(check['passed'] for check in checks.values()),
                simulator_errors=errors, checks=checks)


def run(q, plan, report_path, report):
    results = report['results']
    for kind, mode in (('single', 'normal'), ('single', 'random'), ('multi', 'normal'), ('multi', 'random')):
        selected = {tag: case for tag, case in plan.items() if (case['kind'], case['mode']) == (kind, mode)}
        stage = f'{kind}-{mode}'
        folders, jobs = {}, []
        for tag, case in selected.items():
            build = single_jobs if kind == 'single' else multi_jobs
            folders[tag], group = build(q, tag, case)
            jobs.extend(group)
        q.require(jobs, stage)
        results.update({tag: collect(folders[tag], case) for tag, case in selected.items()})
        atomic(report_path, report)
        print(f'Completed {stage} ({sum(len(case["seeds"]) for case in selected.values())} trials)', flush=True)
    for tag, case in plan.items():
        if case['kind'] == 'multi' and case['shield_4a']:
            if results[tag]['layouts'] != results[tag.removesuffix('-4a') + '-geo']['layouts']:
                raise ValueError(f'Unmatched comparison: {tag}')
    report.update(phase='complete', completed_at=datetime.now(timezone.utc).isoformat(),
                  release_gate=release_gate(plan, results))
    atomic(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Existing host and training data')
    parser.add_argument('--output', type=Path, required=True, help='Isolated benchmark workspace')
    parser.add_argument('--not-before', type=datetime.fromisoformat)
    parser.add_argument('--preflight', action='store_true', help='Check files, weights, and seeds without simulation')
    args = parser.parse_args()
    if args.not_before is not None and args.not_before.utcoffset() is None:
        parser.error('--not-before needs an explicit UTC offset')
    if not args.preflight and args.not_before is not None and datetime.now(timezone.utc) < args.not_before:
        parser.error('The scheduled start time has not arrived')

    base, output = args.base.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((base / 'host.json').read_text())
    source = str(Path(__file__).resolve().parents[1])
    config.update(pythonpath=[source, *[p for p in config['pythonpath'] if p != source]],
                  workers_per_gpu=4, max_workers=32,
                  checkpoint_4a=str(Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'),
                  delta_4a=str(Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'))
    plan = make_plan(config['seed_block'])
    if args.preflight:
        weights, datasets = verify_input(output, base, plan, config)
        atomic(output / 'preflight.json', dict(plan=plan, weights=weights, audited_datasets=datasets))
        print(f'Preflight passed: {sum(len(case["seeds"]) for case in plan.values())} trials, '
              f'{len(weights)} checkpoint hashes, {len(datasets)} audited datasets', flush=True)
        return

    with (base / 'phaseA_v9.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight = json.loads((output / 'preflight.json').read_text())
        weights, datasets = verify_input(output, base, plan, config)
        if (weights != preflight['weights'] or datasets != preflight['audited_datasets']
                or json.loads(json.dumps(plan)) != preflight['plan']):
            raise ValueError('Preflight inputs changed before launch')
        path = output / 'reports' / 'push-t-suite.json'
        if path.exists() and json.loads(path.read_text())['phase'] == 'complete':
            print(f'Benchmark already complete: {path}', flush=True)
            return
        report = dict(phase='running', started_at=datetime.now(timezone.utc).isoformat(),
                      episodes_planned=sum(len(case['seeds']) for case in plan.values()), plan=plan,
                      weights=weights, audited_datasets=datasets, results={})
        atomic(path, report)
        q = Queue(output, config)
        try:
            run(q, plan, path, report)
        except BaseException as exc:
            q.stop_owned()
            atomic(path, dict(report, phase='error', error=str(exc)))
            raise


if __name__ == '__main__':
    main()
