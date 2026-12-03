"""Paired evaluation on two independently sampled objects across the full valid table."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from secrets import SystemRandom

from pointworld_dp3.common import ORDER, atomic
from pointworld_dp3.evaluate_push_t_suite import GENERAL, collect, multi_jobs, verify_input
from pointworld_dp3.pipeline import Queue


COUNTS = {'development': 24, 'validation': 60}


def prepare_manifest(path):
    seeds = SystemRandom().sample(range(100_000_000, 2_000_000_000), sum(COUNTS.values()))
    manifest = dict(distribution='unrestricted-table-v1', drawn_at=datetime.now(timezone.utc).isoformat(),
                    development=seeds[:COUNTS['development']], validation=seeds[COUNTS['development']:])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(manifest, stream, indent=2)
    print('Seed manifest SHA256:', hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


def evaluation_plan(seeds, versions):
    return {f'v{version}-4a': dict(kind='multi', mode='random', policy=GENERAL, seeds=seeds,
                                  group='population', shape_pool=ORDER, n_objects=2, shield_4a=True,
                                  samples=84, recovery=True, controller=f'phaseB_v{version}')
            for version in versions}


def evaluate(base, output, manifest, cohort, versions):
    manifest_bytes = manifest.read_bytes()
    drawn = json.loads(manifest_bytes)
    if (drawn['distribution'] != 'unrestricted-table-v1'
            or any(len(drawn[name]) != count for name, count in COUNTS.items())
            or len(set(drawn['development'] + drawn['validation'])) != sum(COUNTS.values())):
        raise ValueError('Invalid random seed manifest')
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    plan = evaluation_plan(drawn[cohort], versions)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((base / 'host.json').read_text())
    source = str(Path(__file__).resolve().parents[1])
    config.update(pythonpath=[source, *(p for p in config['pythonpath'] if p != source)],
                  workers_per_gpu=4, max_workers=32,
                  checkpoint_4a=str(Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'),
                  delta_4a=str(Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'))
    q = Queue(output, config)
    report_path = output / 'reports' / 'unrestricted-two-object.json'

    with (base / 'phaseA_v9.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, datasets = verify_input(output, base, plan, config)
        folders, jobs = {}, []
        for tag, case in plan.items():
            folders[tag], group = multi_jobs(q, tag, case, shard=3)
            for job in group:
                job['command'].extend(('--unrestricted-layout', '--resilient-recovery',
                                       '--rear-goal-recovery', '--guarded-finish'))
                if case['controller'] in ('phaseB_v22', 'phaseB_v23'):
                    job['command'].append('--adaptive-layout')
                if case['controller'] == 'phaseB_v23':
                    job['command'].append('--rear-micro-pull')
            jobs.extend(group)
        try:
            q.require(jobs, f'unrestricted-{cohort}')
        except BaseException:
            q.stop_owned()
            raise

        results, trials = {}, {}
        for tag, case in plan.items():
            results[tag] = collect(folders[tag], case)
            rows = [json.loads((folders[tag][0] / f'multi2-{seed}' / 'trial.json').read_text())
                    for seed in case['seeds']]
            expected = '+'.join(weights[name]['sha256'] for name in case['policy'])
            if any((r['controller_version'], r['policy_sha256'], r['layout_distribution'])
                   != (case['controller'], expected, drawn['distribution']) for r in rows):
                raise ValueError(f'Mismatched controller, world distribution, or checkpoint in {tag}')
            trials[tag] = rows

        reference = trials[next(iter(trials))]
        for tag, rows in trials.items():
            if any((a['seed'], a['poses']) != (b['seed'], b['poses']) for a, b in zip(reference, rows)):
                raise ValueError(f'Mismatched initial or goal pose in {tag}')
        out = dict(phase='complete', cohort=cohort, distribution=drawn['distribution'],
                   seed_manifest_sha256=digest, plan=plan, results=results, trials=trials,
                   weights=weights, audited_datasets=datasets)
        atomic(report_path, out)
        print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--prepare-manifest', action='store_true')
    parser.add_argument('--base', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cohort', choices=COUNTS)
    parser.add_argument('--versions', type=int, nargs='+', choices=(20, 22, 23), default=(20, 23))
    args = parser.parse_args()
    if args.prepare_manifest:
        prepare_manifest(args.manifest)
        return
    if args.base is None or args.output is None or args.cohort is None:
        parser.error('An evaluation needs --base, --output and --cohort')
    if len(args.versions) != len(set(args.versions)):
        parser.error('Controller versions must be unique')
    evaluate(args.base.resolve(), args.output.resolve(), args.manifest.resolve(), args.cohort, args.versions)


if __name__ == '__main__':
    main()
