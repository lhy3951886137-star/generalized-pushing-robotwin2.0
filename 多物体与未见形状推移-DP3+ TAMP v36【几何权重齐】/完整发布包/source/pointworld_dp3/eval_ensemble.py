"""Evaluate Pure-DP3+ Multi-Checkpoint Consensus Ensembles (E4-pure & E5-all) on GPU 7 only.

Zero heuristics, zero shape-ID branching, zero GT, zero 4A: simply pools 80 action-chunk samples
across independently trained DP3+ generalist checkpoints and selects the consensus mode via modal_order.
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import CODEX_DEV16, FORMAL20, HELD_OUT, TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.pipeline import Halt, Queue, tally


def eval_ensemble(q, tag, policy_spec_str, samples=80):
    root, block = q.root, q.config['seed_block']
    all_jobs = []

    def add_group(prefix, shape, seeds):
        rows = [dict(seed=sd, scene='benchmark', hard=False) for sd in seeds]
        folders = []
        for i in range(0, len(rows), 4):
            sub = rows[i:i + 4]
            folder = root / 'rollouts' / prefix / tag / shape / str(i // 4)
            folder.mkdir(parents=True, exist_ok=True)
            spec = folder / 'spec.json'
            atomic(spec, dict(
                shape=shape, actor='student', label=False, beta=0.0,
                policy=policy_spec_str, samples=samples, episodes=sub,
            ))
            folders.append(folder)
            all_jobs.append(dict(
                label=f'{prefix}/{tag}/{shape}/{i // 4}', kind='gpu', exclusive=False,
                done=lambda folder=folder, count=len(sub): len(list(folder.glob('*/trial.json'))) == count,
                command=[
                    *q.base(), 'pointworld_dp3.rollout',
                    '--root', str(root), '--robotwin', q.config['robotwin'],
                    '--spec', str(spec), '--output', str(folder), '--max-new', '4',
                ],
            ))
        return folders

    dev_folders = {
        s: add_group('dev-ens', s, list(CODEX_DEV16) if s == 'T' else [seed_for(block, 'dev', s, k) for k in range(16)])
        for s in TRAIN_SHAPES
    }
    formal_folders = add_group('formal-ens', 'T', list(FORMAL20))
    held_folders = {
        s: add_group('heldout-ens', s, [seed_for(block, 'dev', s, k) for k in range(12)])
        for s in HELD_OUT
    }
    q.require(all_jobs, f'ens_eval_{tag}')
    per_shape = {s: tally(fs) for s, fs in dev_folders.items()}
    total_ok = sum(v['successes'] for v in per_shape.values())
    total_ep = sum(v['episodes'] for v in per_shape.values())
    total_err = sum(v['errors'] for v in per_shape.values())
    return dict(
        policies=policy_spec_str.split(','),
        dev16_per_shape={s: v['successes'] for s, v in per_shape.items()},
        dev16_total=f'{total_ok}/{total_ep}',
        dev16_rate=round(total_ok / max(1, total_ep), 4),
        dev16_errors=total_err,
        formal20_T=tally(formal_folders),
        held_out_zero_shot={s: tally(fs) for s, fs in held_folders.items()},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'ensemble.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)

    def ckpt(name):
        return str(root / 'policies' / name / 'best.pt')

    e5 = ','.join(ckpt(n) for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1'))
    g1 = ckpt('G-merged-r1')
    out = dict(phase='running', target_dev16_rate=0.92, results={})
    try:
        for tag, spec_str in (('E5-deadlock', e5), ('G1-deadlock', g1)):
            res = eval_ensemble(q, tag, spec_str, samples=80)
            out['results'][tag] = res
            atomic(root / 'reports' / 'single-deadlock.json', out)
            print('DEADLOCK_EVAL', tag, json.dumps(res), flush=True)
        best_tag = max(out['results'], key=lambda k: (out['results'][k]['dev16_rate'], out['results'][k]['formal20_T']['successes']))
        best_res = out['results'][best_tag]
        out.update(
            phase='complete',
            best_ensemble=best_tag,
            best_dev16_total=best_res['dev16_total'],
            best_dev16_rate=best_res['dev16_rate'],
            passed_92pct_gate=bool(best_res['dev16_rate'] >= 0.92),
            updated_unix=time.time(),
        )
        atomic(root / 'reports' / 'single-deadlock.json', out)
        (root / 'state').write_text('single_deadlock_complete\n')
        print('DEADLOCK_COMPLETE', json.dumps(out, indent=2), flush=True)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'ensemble-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'ensemble-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
