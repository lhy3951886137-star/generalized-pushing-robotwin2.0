"""Phase A v8: concurrent single-object FR ensembles, then unchanged dev16.

Run on the Linux 8x A800 host with --root pointing at its runtime directory.
Uses the existing Queue GPU admission, UUID locking, and host.json limits.
"""
import argparse
import json
from pathlib import Path
import time

from pointworld_dp3.common import ORDER, TRAIN_SHAPES, atomic


def run_evaluation(q, report):
    from pointworld_dp3.final_fullrand_pipeline import eval_standard_dev16, sharded_single_jobs
    from pointworld_dp3.pipeline import tally
    from pointworld_dp3.train_clean_and_eval_v5 import v5_diagnostics

    root = q.root
    report_path = root / 'reports' / 'phaseA-v8-90plus.json'

    def save(phase, **values):
        report.update(phase=phase, updated_unix=time.time(), **values)
        atomic(report_path, report)

    recipes = {
        'E6-balanced-v8': ('G-fullrand-clean-r2', 'G-fullrand-clean', 'G-merged-r1',
                           'G-v3-r0', 'G-v4-r0', 'G-v4-r1'),
        'E6-r2heavy-v8': ('G-fullrand-clean-r2', 'G-fullrand-clean-r2', 'G-fullrand-clean',
                          'G-merged-r1', 'G-v3-r0', 'G-v4-r1'),
    }
    standard_names = ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')
    checkpoint = lambda name: str(root / 'policies' / name / 'best.pt')
    for name in sorted(set(standard_names).union(*recipes.values())):
        if not Path(checkpoint(name)).is_file():
            raise FileNotFoundError(checkpoint(name))

    # Fixed benchmark seeds, independent of this host's training seed block.
    seeds = {shape: [85950000 + ORDER.index(shape) * 1000 + k for k in range(12)]
             for shape in TRAIN_SHAPES}
    specs = {tag: ','.join(map(checkpoint, names)) for tag, names in recipes.items()}
    save('eval_single_v8', ensembles=specs, single_seeds=seeds, single_samples=84,
         max_replans=36, standard_samples=80, single_target='>=76/84',
         scheduler=dict(gpus=q.config.get('gpus'),
                        workers_per_gpu=q.config.get('workers_per_gpu', 4),
                        max_workers=q.config.get('max_workers', 16)))

    folders = {tag: {} for tag in recipes}
    jobs_by_tag = {tag: [] for tag in recipes}
    for tag, policy in specs.items():
        for shape in TRAIN_SHAPES:
            fs, jobs = sharded_single_jobs(
                q, 'eval-fullrand', tag, shape, seeds[shape], actor='student',
                policy=policy, use_subgoal=True, max_replans=36, samples=84, shard=4,
            )
            folders[tag][shape] = fs
            jobs_by_tag[tag].extend(jobs)
    # Interleave both recipes into ONE queue; neither evaluation blocks the other.
    jobs = [job for pair in zip(*jobs_by_tag.values()) for job in pair]
    q.require(jobs, 'phaseA_v8_single_168')

    results, diagnostics = {}, {}
    for tag, by_shape in folders.items():
        per_shape = {shape: tally(fs) for shape, fs in by_shape.items()}
        aggregate = tally([folder for fs in by_shape.values() for folder in fs])
        trials = [json.loads(path.read_text()) for fs in by_shape.values()
                  for folder in fs for path in sorted(folder.glob('*/trial.json'))]
        results[tag] = dict(
            total=f"{aggregate['successes']}/{aggregate['episodes']}",
            rate=round(aggregate['successes'] / max(1, aggregate['episodes']), 4),
            errors=aggregate['errors'], aggregate=aggregate, per_shape=per_shape, trials=trials,
        )
        diagnostics[tag] = v5_diagnostics(root / 'rollouts' / 'eval-fullrand' / tag, is_multi=False)
    best_tag = max(results, key=lambda tag: (results[tag]['aggregate']['successes'], -results[tag]['errors']))
    best = results[best_tag]['aggregate']
    save('eval_dev16_v8', single_results=results, single_diagnostics=diagnostics,
         best_single_ensemble=best_tag, best_single_total=results[best_tag]['total'],
         single_target_met=best['episodes'] == 84 and best['successes'] >= 76 and best['errors'] == 0)
    print('PHASE_A_V8_SINGLE_DONE', json.dumps({tag: r['total'] for tag, r in results.items()}), flush=True)

    dev = eval_standard_dev16(q, 'E5-deadlock-v8', ','.join(map(checkpoint, standard_names)), samples=80)
    dev_folder = root / 'rollouts' / 'dev-ens' / 'E5-deadlock-v8'
    dev_trials = [json.loads(path.read_text()) for path in sorted(dev_folder.glob('*/*/*/trial.json'))]
    baseline, baseline_source = None, None
    for filename, key in (
        ('phaseA-single-90plus.json', 'standard_dev16_v7'),
        ('final-fullrand-v6.json', 'standard_dev16_v6'),
        ('final-fullrand-v5.json', 'standard_dev16_v5'),
    ):
        path = root / 'reports' / filename
        if path.exists():
            baseline = json.loads(path.read_text()).get(key)
            if baseline is not None:
                baseline_source = str(path)
                break
    no_regression = None
    if baseline is not None:
        no_regression = (dev['total'].split('/')[1] == '112' and dev['errors'] == 0
                         and all(dev['per_shape'].get(shape, 0) >= count
                                 for shape, count in baseline['per_shape'].items()))
    save('complete', standard_dev16_v8=dev, standard_dev16_trials=dev_trials,
         standard_dev16_diagnostics=v5_diagnostics(dev_folder, is_multi=False),
         dev16_baseline=baseline, dev16_baseline_source=baseline_source,
         dev16_zero_regression_met=no_regression)
    print('PHASE_A_V8_COMPLETE', json.dumps({
        'best_single_total': report['best_single_total'],
        'single_target_met': report['single_target_met'],
        'standard_dev16_v8': dev, 'dev16_zero_regression_met': no_regression,
    }), flush=True)


def main():
    # The queue and PhysX workers run on Linux; keep imports local for tooling.
    import fcntl
    from pointworld_dp3.pipeline import Halt, Queue

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    # Two workers per card spread 16 rollout workers across all eight A800s.
    # Honor an explicit GPU allowlist supplied by the host.
    config = dict(config, workers_per_gpu=2, max_workers=16)
    config.setdefault('gpus', list(range(8)))
    with (root / 'phaseA_v8.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Phase A v8 evaluation already running')
        q = Queue(root, config)
        report = dict(phase='starting', updated_unix=time.time())
        try:
            run_evaluation(q, report)
        except BaseException as exc:
            q.stop_owned()
            report.update(phase='halted' if isinstance(exc, Halt) else 'error',
                          error=str(exc), error_type=type(exc).__name__, updated_unix=time.time())
            atomic(root / 'reports' / 'phaseA-v8-90plus.json', report)
            if isinstance(exc, Halt):
                raise SystemExit(1)
            raise


if __name__ == '__main__':
    main()
