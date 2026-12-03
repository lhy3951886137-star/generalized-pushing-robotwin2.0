"""Phase 1 Supervisor (`pw-single-v3`): Drive 7-Shape Single-Object Average to >= 92% (>= 103/112).

Pipeline steps:
  1. Baseline ablation: Evaluate existing `G-merged-r1` WITH zero-GT fine-phase `contact_rollout`
     verification across all 7 shapes `dev16` (112 eps) + `FORMAL20` (20 eps) + 3 unseen shapes (36 eps).
  2. Train upgraded DP3+ v3 (`G-v3-r0`: width=384, depth=6, cloud_points=192, tip_knn=40,
     2nd-order Heun/RK2 ODE solver, logit-normal timesteps, cumulative-trajectory endpoint loss,
     exact symmetry-group augmentation, 2.0x endgame weight, 45k steps) on ALL clean single-object
     datasets (strictly excluding `clutter-dagger-r1.npz`!).
  3. Evaluate `G-v3-r0` on 7-shape `dev16`, `FORMAL20`, and 3 held-out unseen shapes zero-shot.
  4. Run unified 7-shape closed-loop DAgger (`dagger-G-v3-r1`, weighted toward weaker shapes +
     mixing 50% benchmark & 50% hard arbitrary-pose scenes, beta=0.25, disjoint seed block 86400000+)
     -> train `G-v3-r1` -> full evaluation!
  5. If best < 103/112 (92.0%), automatically run a focused polish DAgger round
     (`dagger-G-v3-r2`, 48 eps/shape on every shape < 15/16, beta=0.15) -> train `G-v3-r2`!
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


def clean_single_object_datasets(root):
    """All clean single-object datasets (demos + DAgger); strictly excludes clutter-dagger."""
    return sorted(
        p for p in (root / 'data').glob('*.npz')
        if not p.name.startswith('clutter-')
    )


def eval_7_formal_zeroshot(q, tag, policy_name):
    """Evaluate `policy_name` on all 7 shapes dev16, T FORMAL20, and 3 unseen held-out shapes."""
    block = q.config['seed_block']
    dev_groups, all_jobs = {}, []
    for s in TRAIN_SHAPES:
        seeds = list(CODEX_DEV16) if s == 'T' else [seed_for(block, 'dev', s, k) for k in range(16)]
        rows = [dict(seed=sd, scene='benchmark', hard=False) for sd in seeds]
        g = q.student(f'dev-v3/{tag}', s, rows, policy_name, 4)
        dev_groups[s] = g
        all_jobs.extend(g.jobs)
    formal_g = q.student(
        f'formal-v3/{tag}', 'T',
        [dict(seed=sd, scene='benchmark', hard=False) for sd in FORMAL20],
        policy_name, 4,
    )
    all_jobs.extend(formal_g.jobs)
    held_groups = {}
    for s in HELD_OUT:
        rows = [dict(seed=seed_for(block, 'dev', s, k), scene='benchmark', hard=False) for k in range(12)]
        g = q.student(f'heldout-v3/{tag}', s, rows, policy_name, 4)
        held_groups[s] = g
        all_jobs.extend(g.jobs)
    q.require(all_jobs, f'singlev3_eval_{tag}')

    per_shape = {s: tally(g.folders) for s, g in dev_groups.items()}
    total_ok = sum(v['successes'] for v in per_shape.values())
    total_ep = sum(v['episodes'] for v in per_shape.values())
    total_err = sum(v['errors'] for v in per_shape.values())
    return dict(
        dev16_per_shape={s: v['successes'] for s, v in per_shape.items()},
        dev16_total=f'{total_ok}/{total_ep}',
        dev16_rate=round(total_ok / max(1, total_ep), 4),
        dev16_errors=total_err,
        formal20_T=tally(formal_g.folders),
        held_out_zero_shot={s: tally(g.folders) for s, g in held_groups.items()},
    )


def train_v3_job(q, name, datasets, steps=45000, seed=732):
    folder = q.root / 'policies' / name
    return dict(
        label=f'train/{name}', kind='gpu', exclusive=True,
        done=lambda: (folder / 'state').exists() and (folder / 'state').read_text().strip() == 'complete',
        command=[
            *q.base(), 'pointworld_dp3.train',
            '--output', str(folder),
            '--data', *map(str, datasets),
            '--shapes', *TRAIN_SHAPES,
            '--steps', str(steps),
            '--width', '384', '--depth', '6',
            '--cloud-points', '192', '--tip-knn', '40',
            '--solver', 'heun', '--logit-normal',
            '--endpoint-weight', '0.20',
            '--sym-aug', '--endgame-weight', '2.0',
            '--cloud-noise', '0.0008',
            '--lr', '3e-4', '--seed', str(seed),
            '--device', q.config['train_device'],
            '--threads', str(q.config.get('train_threads', 4)),
        ],
    )


def dagger_collect_and_merge(q, run_name, policy_name, counts_by_shape, beta, seed_offset, shard=8):
    """Collect mixed benchmark + hard-pose single-object DAgger across shapes and merge to .npz."""
    root, block = q.root, q.config['seed_block']
    policy_path = root / 'policies' / policy_name / 'best.pt'
    jobs, folders = [], []
    for s_idx, (shape, count) in enumerate(counts_by_shape.items()):
        if count <= 0:
            continue
        episodes = []
        for k in range(count):
            sd = block + seed_offset + s_idx * 1000 + k
            if k % 2 == 0:
                episodes.append(dict(seed=sd, scene='benchmark', hard=False))
            else:
                episodes.append(dict(seed=sd, scene='teacher', hard=True))
        for i in range(0, len(episodes), shard):
            sub = episodes[i:i + shard]
            folder = root / 'rollouts' / run_name / shape / str(i // shard)
            folder.mkdir(parents=True, exist_ok=True)
            spec = folder / 'spec.json'
            atomic(spec, dict(
                shape=shape, actor='mixture', label=True, beta=float(beta),
                teacher_memory='reset', policy=str(policy_path), episodes=sub,
            ))
            folders.append(folder)
            jobs.append(dict(
                label=f'{run_name}/{shape}/{i // shard}', kind='gpu', exclusive=False,
                done=lambda folder=folder, count=len(sub): len(list(folder.glob('*/trial.json'))) == count,
                command=[
                    *q.base(), 'pointworld_dp3.rollout',
                    '--root', str(root), '--robotwin', q.config['robotwin'],
                    '--spec', str(spec), '--output', str(folder), '--max-new', '6',
                ],
            ))
    q.require(jobs, f'singlev3_collect_{run_name}')
    q.require([q.merge_job(run_name, folders, 1)], f'singlev3_merge_{run_name}')
    return root / 'data' / f'{run_name}.npz'


def run_phase1(q):
    root = q.root
    summary = dict(phase='running', target_dev16_rate=0.92, target_dev16_count='103/112')

    # 1. Instant ablation: G-merged-r1 + zero-GT fine-phase contact_rollout verification
    g1_verified = eval_7_formal_zeroshot(q, 'G-merged-r1-verified', 'G-merged-r1')
    summary['G_merged_r1_with_contact_verify'] = g1_verified
    atomic(root / 'reports' / 'single-v3.json', summary)
    print('G1_VERIFIED_EVAL', json.dumps(g1_verified), flush=True)

    # 2. Train upgraded DP3+ v3 (`G-v3-r0`) on all clean single-object datasets
    base_data = clean_single_object_datasets(root)
    q.require([train_v3_job(q, 'G-v3-r0', base_data, steps=45000, seed=1031)], 'singlev3_train_G_v3_r0')
    r0_eval = eval_7_formal_zeroshot(q, 'G-v3-r0', 'G-v3-r0')
    summary['G_v3_r0'] = r0_eval
    atomic(root / 'reports' / 'single-v3.json', summary)
    print('G_V3_R0_EVAL', json.dumps(r0_eval), flush=True)

    # 3. Unified 7-shape closed-loop DAgger Round 1 (weighted toward weaker shapes)
    counts_r1 = {}
    for s in TRAIN_SHAPES:
        sc = int(r0_eval['dev16_per_shape'][s])
        counts_r1[s] = 64 if sc <= 13 else (48 if sc == 14 else (32 if sc == 15 else 24))
    dagger_r1_npz = dagger_collect_and_merge(
        q, 'dagger-G-v3-r1', 'G-v3-r0', counts_r1, beta=0.25, seed_offset=1400000, shard=8,
    )
    r1_data = clean_single_object_datasets(root)
    if dagger_r1_npz not in r1_data:
        r1_data.append(dagger_r1_npz)
    q.require([train_v3_job(q, 'G-v3-r1', r1_data, steps=50000, seed=2031)], 'singlev3_train_G_v3_r1')
    r1_eval = eval_7_formal_zeroshot(q, 'G-v3-r1', 'G-v3-r1')
    summary['G_v3_r1'] = r1_eval
    summary['dagger_r1_counts'] = counts_r1
    best_name, best_eval = 'G-v3-r1', r1_eval
    if r0_eval['dev16_rate'] > best_eval['dev16_rate']:
        best_name, best_eval = 'G-v3-r0', r0_eval
    atomic(root / 'reports' / 'single-v3.json', summary)

    # 4. If still < 92.0% (< 103/112), automatically run Round 2 focused polish on weak shapes!
    if best_eval['dev16_rate'] < 0.92:
        counts_r2 = {s: (48 if int(best_eval['dev16_per_shape'][s]) < 15 else 16) for s in TRAIN_SHAPES}
        dagger_r2_npz = dagger_collect_and_merge(
            q, 'dagger-G-v3-r2', best_name, counts_r2, beta=0.15, seed_offset=1500000, shard=8,
        )
        r2_data = clean_single_object_datasets(root)
        if dagger_r2_npz not in r2_data:
            r2_data.append(dagger_r2_npz)
        q.require([train_v3_job(q, 'G-v3-r2', r2_data, steps=55000, seed=3031)], 'singlev3_train_G_v3_r2')
        r2_eval = eval_7_formal_zeroshot(q, 'G-v3-r2', 'G-v3-r2')
        summary['G_v3_r2'] = r2_eval
        summary['dagger_r2_counts'] = counts_r2
        if r2_eval['dev16_rate'] >= best_eval['dev16_rate']:
            best_name, best_eval = 'G-v3-r2', r2_eval

    summary.update(
        phase='complete',
        best_policy=best_name,
        best_dev16_total=best_eval['dev16_total'],
        best_dev16_rate=best_eval['dev16_rate'],
        passed_92pct_gate=bool(best_eval['dev16_rate'] >= 0.92),
        updated_unix=time.time(),
    )
    atomic(root / 'reports' / 'single-v3.json', summary)
    (root / 'state').write_text('single_v3_complete\n')
    print('SINGLE_V3_COMPLETE', json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'singlev3.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Phase 1 single-v3 already running')
    q = Queue(root, config)
    try:
        run_phase1(q)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'singlev3-error.json', dict(error=str(exc), unix=time.time()))
        (root / 'state').write_text('single_v3_halted\n')
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'singlev3-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        (root / 'state').write_text('single_v3_error\n')
        raise


if __name__ == '__main__':
    main()
