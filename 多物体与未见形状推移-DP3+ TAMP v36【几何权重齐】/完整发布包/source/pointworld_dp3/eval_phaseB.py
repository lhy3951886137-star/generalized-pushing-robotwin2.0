"""Run the paired two-object full-random evaluation after Phase A passes."""
import argparse
import fcntl
import json
from pathlib import Path
import time

from pointworld_dp3.common import atomic
from pointworld_dp3.final_fullrand_pipeline import sharded_multi_fullrand
from pointworld_dp3.pipeline import Queue
from pointworld_dp3.stage4_v6_eval import slice_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stall-recovery', action='store_true')
    parser.add_argument('--blocker-recovery', action='store_true')
    parser.add_argument('--finish-recovery', action='store_true')
    parser.add_argument('--terminal-alignment', action='store_true')
    parser.add_argument('--compact-terminal', action='store_true')
    parser.add_argument('--focus', action='store_true', help='Retest paired failures and three pentagon controls')
    args = parser.parse_args()
    if args.focus and not args.stall_recovery:
        parser.error('--focus requires --stall-recovery')
    if args.blocker_recovery and not args.stall_recovery:
        parser.error('--blocker-recovery requires --stall-recovery')
    if args.finish_recovery and not args.blocker_recovery:
        parser.error('--finish-recovery requires --blocker-recovery')
    if args.terminal_alignment and not args.finish_recovery:
        parser.error('--terminal-alignment requires --finish-recovery')
    if args.compact_terminal and not args.terminal_alignment:
        parser.error('--compact-terminal requires --terminal-alignment')
    root = args.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    config.update(workers_per_gpu=4, max_workers=32)
    source = str(Path(__file__).resolve().parents[1])
    config['pythonpath'] = [source, *(p for p in config['pythonpath'] if p != source)]
    with (root / 'phaseA_v9.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        primary = json.loads((root / 'reports/phaseA-v11-90plus.json').read_text())
        independent = json.loads((root / 'reports/phaseA-v11-independent.json').read_text())
        winner = primary['best_single_ensemble']
        if not (primary['phase'] == 'complete' and primary['single_target_met']
                and primary['dev16_zero_regression_met'] and independent['phase'] == 'complete'
                and independent['independent_target_met'] and independent['ensemble'] == winner):
            raise SystemExit('The v11 Phase A gate has not passed')
        policy = primary['ensembles'][winner]
        q = Queue(root, config)
        version = ('v17' if args.compact_terminal else 'v16' if args.terminal_alignment else 'v15' if args.finish_recovery else 'v14'
                   if args.blocker_recovery else 'v13' if args.stall_recovery else 'v11')
        seeds = [86122000 + i for i in (3, 4, 5, 6, 11, 18)] if args.focus else list(range(86122000, 86122020))
        baseline = json.loads((root / 'reports/phaseB-v11-two-object.json').read_text()) if args.stall_recovery else None
        folders, jobs = {}, []
        for shield in (False, True):
            tag = f'fullrand-n2-phaseB-{version}-{"shield4a" if shield else "geo"}'
            folders[tag], group = sharded_multi_fullrand(
                q, tag, policy, seeds, shield_4a=shield, use_subgoal=True,
                samples=84, shard=1 if args.focus else 4, phase_a_transfer=True, stall_recovery=args.stall_recovery,
                blocker_recovery=args.blocker_recovery,
                finish_recovery=args.finish_recovery,
                terminal_alignment=args.terminal_alignment,
                compact_terminal=args.compact_terminal,
            )
            jobs.extend(group)

        suffix = 'focus' if args.focus else 'two-object'
        path = root / f'reports/phaseB-{version}-{suffix}.json'
        report = dict(phase='running', seeds=seeds, ensemble=winner, policy=policy,
                      primary_total=primary['best_single_total'], independent_total=independent['total'],
                      target_successes=None if args.focus else 17, updated_unix=time.time())
        atomic(path, report)
        try:
            q.require(jobs, f'phaseB_{version}_paired_{2 * len(seeds)}')
            results = {tag: slice_stats(folder, 2, seeds) for tag, folder in folders.items()}
            trials = {tag: [json.loads((folder / f'multi2-{s}/trial.json').read_text()) for s in seeds]
                      for tag, folder in folders.items()}
            report.update(phase='complete', results=results, trials=trials, updated_unix=time.time(),
                          target_met=None if args.focus else
                          {tag: r['episodes'] == 20 and r['all_success'] >= 17 and r['errors'] == 0
                           for tag, r in results.items()})
            if baseline is not None:
                changes = {}
                for tag, rows in trials.items():
                    prior = {t['seed']: t for t in baseline['trials'][tag.replace(version, 'v11')]}
                    changes[tag] = dict(
                        recovered=[t['seed'] for t in rows if t['all_success'] and not prior[t['seed']]['all_success']],
                        regressed=[t['seed'] for t in rows if not t['all_success'] and prior[t['seed']]['all_success']],
                    )
                report['paired_changes'] = changes
        except BaseException as exc:
            q.stop_owned()
            atomic(path, dict(report, phase='error', error=str(exc), updated_unix=time.time()))
            raise
        atomic(path, report)
        print('PHASE_B_COMPLETE', json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
