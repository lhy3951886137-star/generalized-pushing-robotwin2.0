"""Evaluate the unified multi-object controller on Phase 1 development cohorts."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from pointworld_dp3.common import CODEX_DEV16, ORDER, PROTECTED, TRAIN_SHAPES, atomic
from pointworld_dp3.eval_unrestricted_two_object import COUNTS
from pointworld_dp3.evaluate_push_t_suite import (
    GENERAL, TRIANGLE, collect, make_plan, multi_jobs, policy_spec, verify_input,
)
from pointworld_dp3.pipeline import Queue


CONTROLLER = 'unified_v24'
UNRESTRICTED_DISTRIBUTION = 'unrestricted-table-v1'
# Fingerprint the sorted validation IDs so the manifest cannot relabel them as development.
SEALED_VALIDATION_SHA256 = '7a3e421657d6e1bed5f6bea41024be00bc9c3914bad9aa2b364f2ce9ec88aea3'


def development_seeds(drawn):
    if not isinstance(drawn, dict) or drawn.get('distribution') != UNRESTRICTED_DISTRIBUTION:
        raise ValueError('Expected an unrestricted-table-v1 seed manifest')
    for name, count in COUNTS.items():
        seeds = drawn.get(name)
        if (not isinstance(seeds, list) or len(seeds) != count
                or any(type(seed) is not int or not 100_000_000 <= seed < 2_000_000_000 for seed in seeds)
                or len(set(seeds)) != count):
            raise ValueError(f'Invalid {name} seed cohort')
    validation = drawn['validation']
    fingerprint = hashlib.sha256(json.dumps(sorted(validation), separators=(',', ':')).encode()).hexdigest()
    if fingerprint != SEALED_VALIDATION_SHA256:
        raise ValueError('Manifest does not identify the sealed validation cohort')
    if set(drawn['development']).intersection(validation):
        raise ValueError('Development seeds overlap the sealed validation cohort')
    return list(drawn['development'])


def make_phase1_plan(block, cohort='normal', drawn=None):
    suite = make_plan(block)
    if cohort == 'normal':
        plan = {tag: dict(case) for tag, case in suite.items() if tag.startswith('multi-normal-')}
        for n_objects, start in ((2, 88700000), (3, 88702000)):
            plan[f'multi-normal-n{n_objects}-indep-4a'] = dict(
                plan[f'multi-normal-n{n_objects}-core-4a'], seeds=list(range(start, start + 24)), group='independent'
            )
    elif cohort == 'random_probe':
        plan = {tag: dict(suite[tag]) for tag in (
            'multi-random-n3-core-geo', 'multi-random-n3-core-4a', 'multi-random-n2-core-4a',
        )}
    else:
        raise ValueError(f'Unknown Phase 1 cohort: {cohort}')

    fixed_seeds = {seed for case in plan.values() for seed in case['seeds']}
    # The unrestricted manifest generator draws from [100_000_000, 2_000_000_000).
    if any(seed >= 100_000_000 for seed in fixed_seeds):
        raise ValueError('Fixed Phase 1 cohorts overlap the unrestricted seed range')
    if cohort == 'random_probe':
        seeds = development_seeds(drawn)
        plan['unrestricted-dev-n2-4a'] = dict(
            kind='multi', mode='random', seeds=seeds, group='development', shape_pool=ORDER,
            n_objects=2, shield_4a=True, unrestricted_layout=True,
        )
    all_seeds = {seed for case in plan.values() for seed in case['seeds']}
    if all_seeds.intersection(PROTECTED | set(CODEX_DEV16)):
        raise ValueError('Phase 1 seeds overlap a protected cohort')
    for case in plan.values():
        case.update(policy=GENERAL, triangle_policy=TRIANGLE, samples=84,
                    recovery=False, controller=CONTROLLER)
    return plan


def evaluate(base, output, cohort, manifest=None):
    config = json.loads((base / 'host.json').read_text())
    source = str(Path(__file__).resolve().parents[1])
    config.update(pythonpath=[source, *(p for p in config['pythonpath'] if p != source)],
                  workers_per_gpu=4, max_workers=32)
    config.setdefault('checkpoint_4a', str(Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'))
    config.setdefault('delta_4a', str(Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'))
    manifest_bytes = manifest.read_bytes() if cohort == 'random_probe' and manifest is not None else None
    plan = make_phase1_plan(config['seed_block'], cohort, json.loads(manifest_bytes) if manifest_bytes else None)
    audit_plan = {tag: dict(case, policy=(*case['policy'], *case['triangle_policy'])) for tag, case in plan.items()}
    output.mkdir(parents=True, exist_ok=True)
    q = Queue(output, config)

    with (base / 'phaseA_v9.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, datasets = verify_input(output, base, audit_plan, config)
        folders, jobs = {}, []
        for tag, case in plan.items():
            folders[tag], group = multi_jobs(q, tag, case, shard=3)
            for job in group:
                job['command'].extend(('--controller-preset', case['controller'],
                                       '--triangle-policy', policy_spec(output, case['triangle_policy'])))
                if case.get('unrestricted_layout'):
                    job['command'].append('--unrestricted-layout')
            jobs.extend(group)
        try:
            q.require(jobs, f'multi-phase1-{cohort}')
        except BaseException:
            q.stop_owned()
            raise

        results, trials = {}, {}
        for tag, case in plan.items():
            results[tag] = collect(folders[tag], case)
            rows = [json.loads((folders[tag][0] / f'multi{case["n_objects"]}-{seed}' / 'trial.json').read_text())
                    for seed in case['seeds']]
            general = '+'.join(weights[name]['sha256'] for name in case['policy'])
            triangle = '+'.join(weights[name]['sha256'] for name in case['triangle_policy'])
            distribution = UNRESTRICTED_DISTRIBUTION if case.get('unrestricted_layout') else None
            if any((row['controller_version'], row['policy_sha256'], row.get('triangle_policy_sha256'),
                    row.get('layout_distribution')) != (case['controller'], general, triangle, distribution)
                   for row in rows):
                raise ValueError(f'Mismatched controller, checkpoint, or layout distribution in {tag}')
            trials[tag] = rows

        for tag in results:
            if tag.endswith('-4a'):
                geo = results.get(tag.removesuffix('-4a') + '-geo')
                if geo is not None and results[tag]['layouts'] != geo['layouts']:
                    raise ValueError(f'Unmatched comparison: {tag}')
        report = dict(phase='complete', cohort=cohort, plan=plan, results=results, trials=trials,
                      weights=weights, audited_datasets=datasets)
        if manifest_bytes is not None:
            report['seed_manifest_sha256'] = hashlib.sha256(manifest_bytes).hexdigest()
        atomic(output / 'reports' / f'multi-phase1-{cohort}.json', report)
        for tag, result in results.items():
            print(f'{tag} {result["successes"]}/{result["episodes"]} '
                  f'({result["rate"]:.1%}), errors={result["errors"]}, '
                  f'mean replans={result["mean_replans"]:.1f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort', choices=('normal', 'random_probe'), default='normal')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.cohort == 'random_probe' and args.manifest is None:
        parser.error('--cohort random_probe requires --manifest')
    evaluate(args.base.resolve(), args.output.resolve(), args.cohort, args.manifest)


if __name__ == '__main__':
    main()
