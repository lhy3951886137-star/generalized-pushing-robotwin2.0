"""Phase 1 v4 Supervisor (`pw-endgame94`, strictly 1 GPU via host.json):
  1. Collect 420 dedicated last-1.5cm high-precision endgame teacher episodes (60/shape x 7 shapes,
     pushing from cov in [0.73, 0.915] to true_cov >= 0.945 -> 10x more last-1cm supervision!).
  2. Train `G-v4-r0` with proven anti-overfitting capacity (`width=320, depth=5` = 2.78M params,
     `cloud_points=192, tip_knn=40`, 2nd-order Heun ODE, exact symmetry aug, `weight_decay=3e-4`,
     `endgame_weight=2.0`, 40k steps) on ALL 19 original clean single-object datasets + `demos-endgame-94.npz`
     (strictly EXCLUDING `clutter-dagger-r1.npz` and noisy `dagger-G-v3-r1.npz`!).
  3. Evaluate `G-v4-r0` with 100% pure DP3+ (`samples=64`, zero heuristic override) on all 7 shapes
     `dev16`, `FORMAL20`, and 3 held-out unseen shapes zero-shot.
  4. If < 92.0% (< 103/112), automatically run 1 clean `benchmark`-only (`persistent` teacher)
     closed-loop DAgger polish round (`dagger-G-v4-r1`, 40 eps/shape on shapes < 15/16, beta=0.25)
     and warm-start fine-tune `G-v4-r1` (20k steps, lr=1.5e-4)!
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import (
    CODEX_DEV16, FORMAL20, HELD_OUT, TRAIN_SHAPES, atomic, seed_for,
)
from pointworld_dp3.pipeline import Halt, Queue, tally
from pointworld_dp3.stage_v3_single import eval_7_formal_zeroshot


def clean_v4_datasets(root, extra=()):
    """Original 19 clean single-object datasets + explicit v4 additions (excludes clutter & noisy hard-reset)."""
    skip_prefixes = ('clutter-', 'dagger-G-v3-')
    base = [
        p for p in sorted((root / 'data').glob('*.npz'))
        if not any(p.name.startswith(pref) for pref in skip_prefixes)
    ]
    for p in extra:
        if p.exists() and p not in base:
            base.append(p)
    return base


def train_v4_job(q, name, datasets, steps=40000, lr='3e-4', init_ckpt=None, seed=4041):
    folder = q.root / 'policies' / name
    cmd = [
        *q.base(), 'pointworld_dp3.train',
        '--output', str(folder),
        '--data', *map(str, datasets),
        '--shapes', *TRAIN_SHAPES,
        '--steps', str(steps),
        '--width', '320', '--depth', '5',
        '--cloud-points', '192', '--tip-knn', '40',
        '--solver', 'heun', '--sym-aug',
        '--endgame-weight', '2.0',
        '--weight-decay', '3e-4',
        '--cloud-noise', '0.0006',
        '--lr', str(lr), '--seed', str(seed),
        '--device', q.config['train_device'],
        '--threads', str(q.config.get('train_threads', 4)),
    ]
    if init_ckpt is not None:
        cmd.extend(['--init', str(init_ckpt)])
    return dict(
        label=f'train/{name}', kind='gpu', exclusive=True,
        done=lambda: (folder / 'state').exists() and (folder / 'state').read_text().strip() == 'complete',
        command=cmd,
    )


def run_v4(q):
    root, block = q.root, q.config['seed_block']
    summary = dict(phase='running', target_dev16_rate=0.92, target_dev16_count='103/112')

    # 1. Collect 420 pure last-1.5cm high-precision endgame teacher demos (60/shape x 7 shapes, target_cov=0.945)
    eg_jobs, eg_folders = [], []
    for s_idx, shape in enumerate(TRAIN_SHAPES):
        seeds = [block + 1600000 + s_idx * 1000 + k for k in range(60)]
        for i in range(0, len(seeds), 10):
            sub = seeds[i:i + 10]
            folder = root / 'rollouts' / 'demos-endgame-94' / shape / str(i // 10)
            folder.mkdir(parents=True, exist_ok=True)
            eg_folders.append(folder)
            eg_jobs.append(dict(
                label=f'endgame94/{shape}/{i // 10}', kind='gpu', exclusive=False,
                done=lambda folder=folder, count=len(sub): len(list(folder.glob('*/trial.json'))) == count,
                command=[
                    *q.base(), 'pointworld_dp3.endgame_collect',
                    '--root', str(root), '--robotwin', q.config['robotwin'],
                    '--shape', shape, '--seeds', *map(str, sub),
                    '--target-cov', '0.945', '--output', str(folder), '--max-new', '10',
                ],
            ))
    q.require(eg_jobs, 'v4_collect_demos_endgame94')
    q.require([q.merge_job('demos-endgame-94', eg_folders, 0)], 'v4_merge_demos_endgame94')
    eg_npz = root / 'data' / 'demos-endgame-94.npz'

    # 2. Train G-v4-r0 (2.78M anti-overfit DP3+ + Heun + sym_aug + 10x endgame supervision)
    v4_data = clean_v4_datasets(root, extra=[eg_npz])
    q.require([train_v4_job(q, 'G-v4-r0', v4_data, steps=40000, lr='3e-4', seed=4041)], 'v4_train_G_v4_r0')
    r0_eval = eval_7_formal_zeroshot(q, 'G-v4-r0', 'G-v4-r0')
    summary['G_v4_r0'] = r0_eval
    atomic(root / 'reports' / 'single-v4.json', summary)
    print('G_V4_R0_EVAL', json.dumps(r0_eval), flush=True)

    best_name, best_eval = 'G-v4-r0', r0_eval

    # 3. If < 92.0%, run 1 clean benchmark-only persistent-teacher DAgger polish round on shapes < 15/16!
    if best_eval['dev16_rate'] < 0.92:
        counts = {s: (40 if int(best_eval['dev16_per_shape'][s]) < 15 else 0) for s in TRAIN_SHAPES}
        p_jobs, p_folders = [], []
        pol_path = root / 'policies' / best_name / 'best.pt'
        for s_idx, (shape, count) in enumerate(counts.items()):
            if count <= 0:
                continue
            episodes = [dict(seed=block + 1700000 + s_idx * 1000 + k, scene='benchmark', hard=False) for k in range(count)]
            for i in range(0, len(episodes), 8):
                sub = episodes[i:i + 8]
                folder = root / 'rollouts' / 'dagger-G-v4-r1' / shape / str(i // 8)
                folder.mkdir(parents=True, exist_ok=True)
                spec = folder / 'spec.json'
                atomic(spec, dict(
                    shape=shape, actor='mixture', label=True, beta=0.25,
                    teacher_memory='persistent', policy=str(pol_path), episodes=sub,
                ))
                p_folders.append(folder)
                p_jobs.append(dict(
                    label=f'dagger-v4-r1/{shape}/{i // 8}', kind='gpu', exclusive=False,
                    done=lambda folder=folder, count=len(sub): len(list(folder.glob('*/trial.json'))) == count,
                    command=[
                        *q.base(), 'pointworld_dp3.rollout',
                        '--root', str(root), '--robotwin', q.config['robotwin'],
                        '--spec', str(spec), '--output', str(folder), '--max-new', '8',
                    ],
                ))
        if p_jobs:
            q.require(p_jobs, 'v4_collect_dagger_r1')
            q.require([q.merge_job('dagger-G-v4-r1', p_folders, 1)], 'v4_merge_dagger_r1')
            d1_npz = root / 'data' / 'dagger-G-v4-r1.npz'
            r1_data = clean_v4_datasets(root, extra=[eg_npz, d1_npz])
            q.require([train_v4_job(q, 'G-v4-r1', r1_data, steps=22000, lr='1.5e-4',
                                    init_ckpt=pol_path, seed=5041)], 'v4_train_G_v4_r1')
            r1_eval = eval_7_formal_zeroshot(q, 'G-v4-r1', 'G-v4-r1')
            summary['G_v4_r1'] = r1_eval
            summary['dagger_v4_r1_counts'] = counts
            if r1_eval['dev16_rate'] >= best_eval['dev16_rate']:
                best_name, best_eval = 'G-v4-r1', r1_eval

    summary.update(
        phase='complete',
        best_policy=best_name,
        best_dev16_total=best_eval['dev16_total'],
        best_dev16_rate=best_eval['dev16_rate'],
        passed_92pct_gate=bool(best_eval['dev16_rate'] >= 0.92),
        updated_unix=time.time(),
    )
    atomic(root / 'reports' / 'single-v4.json', summary)
    (root / 'state').write_text('single_v4_complete\n')
    print('SINGLE_V4_COMPLETE', json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'singlev4.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Phase 1 single-v4 already running')
    q = Queue(root, config)
    try:
        run_v4(q)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'singlev4-error.json', dict(error=str(exc), unix=time.time()))
        (root / 'state').write_text('single_v4_halted\n')
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'singlev4-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        (root / 'state').write_text('single_v4_error\n')
        raise


if __name__ == '__main__':
    main()
