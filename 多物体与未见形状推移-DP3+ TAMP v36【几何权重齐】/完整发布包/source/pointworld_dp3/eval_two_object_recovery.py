"""Confirm two-object full-random recovery on failures, the old suite, or new scenes."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from pointworld_dp3.common import HELD_OUT, ORDER, atomic
from pointworld_dp3.evaluate_push_t_suite import collect, make_plan, multi_jobs, verify_input
from pointworld_dp3.pipeline import Queue


FOCUS = {'core': [88201007, 88201009, 88201012, 88201013], 'held-out': [88201106]}
GUARDED_FOCUS = {
    'core': [88201012, 88401001, 88401005, 88401007, 88401008, 88401022, 88401028, 88401035],
    'held-out': [88201106],
}
CONFIRMATION_FOCUS = {
    'core': [88201012, 88501000, 88501006, 88501022, 88501028, 88501029, 88501032, 88501038],
    'held-out': [88501102],
}


def make_two_object_plan(block, cohort, version):
    plan = {tag: case for tag, case in make_plan(block).items() if tag.startswith('multi-random-n2-')}
    independent_start = {20: 88501000, 21: 88601000}.get(version, 88401000)
    held_out = []
    if cohort == 'independent':
        for seed in range(independent_start + 100, independent_start + 300):
            chosen = np.random.default_rng(seed).choice(ORDER, size=2, replace=False)
            if set(chosen).intersection(HELD_OUT):
                held_out.append(seed)
            if len(held_out) == 12:
                break
        if len(held_out) != 12:
            raise ValueError('Insufficient independent held-out seeds')
    focus = {20: GUARDED_FOCUS, 21: CONFIRMATION_FOCUS}.get(version, FOCUS)
    for case in plan.values():
        case['controller'] = f'phaseB_v{version}'
        if cohort == 'focus':
            case['seeds'] = focus[case['group']]
        elif cohort == 'independent':
            case['seeds'] = list(range(independent_start, independent_start + 40)) if case['group'] == 'core' else held_out
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort', choices=('focus', 'previous', 'independent'), required=True)
    parser.add_argument('--version', type=int, choices=(17, 18, 19, 20, 21), default=19)
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = str(Path(__file__).resolve().parents[1])
    config = json.loads((base / 'host.json').read_text())
    config.update(pythonpath=[source, *(p for p in config['pythonpath'] if p != source)],
                  workers_per_gpu=4, max_workers=32,
                  checkpoint_4a=str(Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'),
                  delta_4a=str(Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'))
    plan = make_two_object_plan(config['seed_block'], args.cohort, args.version)
    q = Queue(output, config)
    report_path = output / 'reports' / 'two-object-recovery.json'
    with (base / 'phaseA_v9.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, datasets = verify_input(output, base, plan, config)
        folders, jobs = {}, []
        for tag, case in plan.items():
            folders[tag], group = multi_jobs(q, tag, case, shard=1 if args.cohort == 'focus' else 4)
            if args.version >= 18:
                for job in group:
                    job['command'].append('--resilient-recovery')
                    if args.version >= 19:
                        job['command'].append('--rear-goal-recovery')
                    if args.version >= 20:
                        job['command'].append('--guarded-finish')
                    if args.version >= 21:
                        job['command'].append('--confirm-finish')
            jobs.extend(group)
        try:
            q.require(jobs, f'two-object-{args.cohort}')
        except BaseException:
            q.stop_owned()
            raise

        results, trials = {}, {}
        for tag, case in plan.items():
            results[tag] = collect(folders[tag], case)
            rows = [json.loads((folders[tag][0] / f'multi2-{seed}' / 'trial.json').read_text())
                    for seed in case['seeds']]
            expected = '+'.join(weights[member]['sha256'] for member in case['policy'])
            if any((r['controller_version'], r['policy_sha256']) != (case['controller'], expected) for r in rows):
                raise ValueError(f'Unexpected controller or checkpoint in {tag}')
            trials[tag] = rows
        for tag in (tag for tag in plan if tag.endswith('-4a')):
            if results[tag]['layouts'] != results[tag.removesuffix('-4a') + '-geo']['layouts']:
                raise ValueError(f'Unmatched comparison: {tag}')
        out = dict(phase='complete', cohort=args.cohort, plan=plan, results=results, trials=trials,
                   weights=weights, audited_datasets=datasets)
        atomic(report_path, out)
        print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
