"""Final Full-Random SE(2) Training & Two-Object Integration Pipeline (`pw-final-fullrand`).

Strict progression requested by user:
  Stage 1: Collect 7-shape Single-Object Full-Random SE(2) teacher demos (random start XY+360° yaw ->
           independent random goal XY+360° yaw across whole table) -> `data/demos-fullrand.npz` (source=2).
  Stage 2: Train `G-fullrand-r0` (warm-started from G-v4-r1, Heun, sym_aug, balanced 1/3 full-random cell mass).
  Stage 3: Closed-Loop Single-Object Full-Random DAgger Round 1 (112 eps, persistent teacher) ->
           `data/dagger-fullrand-r1.npz` (source=2) -> fine-tune `G-fullrand-r1`.
  Stage 4: Evaluate Single-Object Full-Random Benchmark (7 shapes x 12 = 84 completely random episodes):
           compare `E5-old-nosubgoal` vs `G-fullrand-r1` vs `E6-fullrand (E5 + G-fullrand-r1)`,
           plus verify standard `dev16` (112 eps) zero regression.
  Stage 5: Integrate into Two-Object Full-Random SE(2) Benchmark (20 scenes: BOTH objects start at
           completely random non-overlapping XY + 360° yaw and push to completely independent random
           non-overlapping matched target XY + 360° yaw):
           compare `fullrand-n2-nosubgoal-E5` vs `fullrand-n2-final-geo` vs `fullrand-n2-final-shield4a`.

Respects `host.json` strictly (1 GPU ONLY during daytime 07:00-23:00).
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import CODEX_DEV16, ORDER, TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.pipeline import Halt, Queue, tally, tally_multi
from pointworld_dp3.stage4_v6_eval import slice_stats


def base_clean_datasets(root):
    d = root / 'data'
    names = [
        'demos-T.npz', 'demos-L.npz', 'demos-cross.npz', 'demos-rectangle.npz',
        'demos-square.npz', 'demos-triangle.npz', 'demos-pentagon.npz', 'demos-endgame-94.npz',
        'dagger-T-r1.npz', 'dagger-L-r1.npz', 'dagger-L-r2.npz',
        'dagger-cross-r1.npz', 'dagger-cross-r2.npz',
        'dagger-rectangle-r1.npz', 'dagger-rectangle-r2.npz',
        'dagger-square-r1.npz', 'dagger-triangle-r1.npz', 'dagger-triangle-r2.npz',
        'dagger-pentagon-r1.npz', 'dagger-G-polish.npz', 'dagger-G-v4-r1.npz',
    ]
    return [d / n for n in names if (d / n).exists()]


def sharded_single_jobs(q, prefix, tag, shape, seeds, actor, policy=None, beta=0.0,
                        label=False, use_subgoal=True, max_replans=36, samples=80, shard=4,
                        *, short_fine_micro=False, finger_footprint=False, wrist_recovery=False):
    rows = [dict(seed=int(sd), scene='full_random', hard=False) for sd in seeds]
    folders, jobs = [], []
    for i in range(0, len(rows), shard):
        sub = rows[i:i + shard]
        folder = q.root / 'rollouts' / prefix / tag / shape / str(i // shard)
        folder.mkdir(parents=True, exist_ok=True)
        spec = folder / 'spec.json'
        payload = dict(
            shape=shape, actor=actor, label=label, beta=beta,
            use_subgoal=use_subgoal, max_replans=max_replans,
            teacher_memory='persistent', samples=samples, episodes=sub,
        )
        if policy is not None:
            payload['policy'] = policy
        if short_fine_micro:
            payload['short_fine_micro'] = True
        if finger_footprint:
            payload['finger_footprint'] = True
        if wrist_recovery:
            payload['wrist_recovery'] = True
        atomic(spec, payload)
        folders.append(folder)
        jobs.append(dict(
            label=f'{prefix}/{tag}/{shape}/{i // shard}',
            kind='gpu',
            exclusive=False,
            done=lambda folder=folder, count=len(sub): len(list(folder.glob('*/trial.json'))) == count,
            command=[
                *q.base(), 'pointworld_dp3.rollout',
                '--root', str(q.root), '--robotwin', q.config['robotwin'],
                '--spec', str(spec), '--output', str(folder), '--max-new', str(shard),
            ],
        ))
    return folders, jobs


def eval_single_fullrand(q, tag, policy_spec, use_subgoal=True, samples=80):
    block = q.config['seed_block']
    all_jobs, by_shape = [], {}
    for s in TRAIN_SHAPES:
        s_idx = ORDER.index(s)
        seeds = [block + 950000 + s_idx * 1000 + k for k in range(12)]
        fs, js = sharded_single_jobs(
            q, 'eval-fullrand', tag, s, seeds, actor='student', policy=policy_spec,
            use_subgoal=use_subgoal, max_replans=36, samples=samples, shard=4,
        )
        by_shape[s] = fs
        all_jobs.extend(js)
    q.require(all_jobs, f'eval_single_fullrand_{tag}')
    per_shape = {s: tally(fs) for s, fs in by_shape.items()}
    ok = sum(v['successes'] for v in per_shape.values())
    ep = sum(v['episodes'] for v in per_shape.values())
    err = sum(v['errors'] for v in per_shape.values())
    return dict(
        per_shape={s: f"{v['successes']}/{v['episodes']}" for s, v in per_shape.items()},
        total=f'{ok}/{ep}',
        rate=round(ok / max(1, ep), 4),
        errors=err,
    )


def eval_standard_dev16(q, tag, policy_spec, samples=80):
    root, block = q.root, q.config['seed_block']
    all_jobs, by_shape = [], {}
    for s in TRAIN_SHAPES:
        seeds = list(CODEX_DEV16) if s == 'T' else [seed_for(block, 'dev', s, k) for k in range(16)]
        rows = [dict(seed=sd, scene='benchmark', hard=False) for sd in seeds]
        fs = []
        for i in range(0, len(rows), 4):
            sub = rows[i:i + 4]
            folder = root / 'rollouts' / 'dev-ens' / tag / s / str(i // 4)
            folder.mkdir(parents=True, exist_ok=True)
            spec = folder / 'spec.json'
            atomic(spec, dict(shape=s, actor='student', label=False, beta=0.0,
                              policy=policy_spec, samples=samples, episodes=sub))
            fs.append(folder)
            all_jobs.append(dict(
                label=f'dev16/{tag}/{s}/{i // 4}', kind='gpu', exclusive=False,
                done=lambda folder=folder, count=len(sub): len(list(folder.glob('*/trial.json'))) == count,
                command=[
                    *q.base(), 'pointworld_dp3.rollout',
                    '--root', str(root), '--robotwin', q.config['robotwin'],
                    '--spec', str(spec), '--output', str(folder), '--max-new', '4',
                ],
            ))
        by_shape[s] = fs
    q.require(all_jobs, f'eval_dev16_{tag}')
    per_shape = {s: tally(fs) for s, fs in by_shape.items()}
    ok = sum(v['successes'] for v in per_shape.values())
    ep = sum(v['episodes'] for v in per_shape.values())
    err = sum(v['errors'] for v in per_shape.values())
    return dict(
        per_shape={s: v['successes'] for s, v in per_shape.items()},
        total=f'{ok}/{ep}',
        rate=round(ok / max(1, ep), 4),
        errors=err,
    )


def sharded_multi_fullrand(q, prefix, policy_spec, seeds, shield_4a=False, use_subgoal=True, samples=80, shard=4,
                          *, phase_a_transfer=False, stall_recovery=False, blocker_recovery=False,
                          finish_recovery=False, terminal_alignment=False, compact_terminal=False):
    folder = q.root / 'rollouts' / 'multi-fullrand' / prefix
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(seeds), shard):
        sub = seeds[i:i + shard]
        cmd = [
            *q.base(), 'pointworld_dp3.multi_object',
            '--root', str(q.root), '--robotwin', q.config['robotwin'],
            '--policy', policy_spec, '--output', str(folder),
            '--n-objects', '2', '--seeds', *map(str, sub), '--shapes', *TRAIN_SHAPES,
            '--samples', str(samples), '--max-new', str(shard), '--full-random',
        ]
        if shield_4a:
            cmd.append('--shield-4a')
        if use_subgoal:
            cmd.append('--use-subgoal')
        if phase_a_transfer:
            cmd.append('--phase-a-transfer')
        if stall_recovery:
            cmd.append('--stall-recovery')
        if blocker_recovery:
            cmd.append('--blocker-recovery')
        if finish_recovery:
            cmd.append('--finish-recovery')
        if terminal_alignment:
            cmd.append('--terminal-alignment')
        if compact_terminal:
            cmd.append('--compact-terminal')
        jobs.append(dict(
            label=f'mfr/{prefix}/{i // shard}',
            kind='gpu',
            exclusive=shield_4a,
            done=lambda folder=folder, sub=sub: all((folder / f'multi2-{s}' / 'trial.json').exists() for s in sub),
            command=cmd,
        ))
    return folder, jobs


def run_pipeline(q):
    root, block = q.root, q.config['seed_block']
    report_path = root / 'reports' / 'final-fullrand.json'
    report = dict(phase='stage1_demos', updated_unix=time.time())
    atomic(report_path, report)

    # ── Stage 1: Collect 7-shape Single-Object Full-Random SE(2) Teacher Demos (7 x 36 = 252 eps) ──
    demo_folders, demo_jobs = [], []
    for s in TRAIN_SHAPES:
        s_idx = ORDER.index(s)
        seeds = [block + 500000 + s_idx * 10000 + k for k in range(36)]
        fs, js = sharded_single_jobs(
            q, 'demos-fullrand', 'teacher', s, seeds, actor='teacher',
            label=True, use_subgoal=True, max_replans=36, shard=4,
        )
        demo_folders.extend(fs)
        demo_jobs.extend(js)
    q.require(demo_jobs, 'stage1_demos_fullrand_252')

    demo_npz = root / 'data' / 'demos-fullrand.npz'
    if not demo_npz.exists():
        q.require([dict(
            label='merge/demos-fullrand', kind='cpu', exclusive=False,
            done=lambda: demo_npz.exists(),
            command=[
                *q.base(), 'pointworld_dp3.dataset', 'merge',
                '--folders', *map(str, demo_folders), '--output', str(demo_npz), '--source', '2',
            ],
        )], 'merge_demos_fullrand')
    demo_meta = json.loads(demo_npz.with_suffix('.json').read_text())
    report.update(phase='stage2_train_r0', stage1_demos=demo_meta, updated_unix=time.time())
    atomic(report_path, report)
    print('STAGE1_DONE', json.dumps(demo_meta), flush=True)

    # ── Stage 2: Train G-fullrand-r0 (warm-started from G-v4-r1, balanced 1/3 full-random cell) ──
    r0_dir = root / 'policies' / 'G-fullrand-r0'
    r0_data = base_clean_datasets(root) + [demo_npz]
    if not (r0_dir / 'best.pt').exists() or (r0_dir / 'state').read_text().strip() != 'complete':
        q.require([dict(
            label='train/G-fullrand-r0', kind='gpu', exclusive=True,
            done=lambda: (r0_dir / 'best.pt').exists() and (r0_dir / 'state').exists() and (r0_dir / 'state').read_text().strip() == 'complete',
            command=[
                *q.base(), 'pointworld_dp3.train',
                '--output', str(r0_dir), '--data', *map(str, r0_data),
                '--shapes', *TRAIN_SHAPES,
                '--width', '320', '--depth', '5', '--cloud-points', '128', '--tip-knn', '32',
                '--solver', 'heun', '--logit-normal', '--endpoint-weight', '0.25',
                '--sym-aug', '--endgame-weight', '1.8', '--cloud-noise', '0.0015',
                '--weight-decay', '3e-4', '--lr', '1.8e-4', '--steps', '18000',
                '--init', str(root / 'policies' / 'G-v4-r1' / 'best.pt'),
                '--device', 'cuda', '--threads', '4', '--seed', '9101',
            ],
        )], 'train_G_fullrand_r0')
    report.update(phase='stage3_dagger_r1', r0_best=json.loads((r0_dir / 'best.json').read_text()), updated_unix=time.time())
    atomic(report_path, report)
    print('STAGE2_DONE', json.dumps(report['r0_best']), flush=True)

    # ── Stage 3: Closed-Loop Single-Object Full-Random DAgger Round 1 (7 x 16 = 112 eps) -> G-fullrand-r1 ──
    dag_folders, dag_jobs = [], []
    for s in TRAIN_SHAPES:
        s_idx = ORDER.index(s)
        seeds = [block + 600000 + s_idx * 10000 + k for k in range(16)]
        fs, js = sharded_single_jobs(
            q, 'dagger-fullrand-r1', 'mixture', s, seeds, actor='mixture',
            policy=str(r0_dir / 'best.pt'), beta=0.25, label=True,
            use_subgoal=True, max_replans=36, samples=64, shard=4,
        )
        dag_folders.extend(fs)
        dag_jobs.extend(js)
    q.require(dag_jobs, 'stage3_dagger_fullrand_112')

    dag_npz = root / 'data' / 'dagger-fullrand-r1.npz'
    if not dag_npz.exists():
        q.require([dict(
            label='merge/dagger-fullrand-r1', kind='cpu', exclusive=False,
            done=lambda: dag_npz.exists(),
            command=[
                *q.base(), 'pointworld_dp3.dataset', 'merge',
                '--folders', *map(str, dag_folders), '--output', str(dag_npz), '--source', '2',
            ],
        )], 'merge_dagger_fullrand_r1')
    dag_meta = json.loads(dag_npz.with_suffix('.json').read_text())

    r1_dir = root / 'policies' / 'G-fullrand-r1'
    r1_data = r0_data + [dag_npz]
    if not (r1_dir / 'best.pt').exists() or (r1_dir / 'state').read_text().strip() != 'complete':
        q.require([dict(
            label='train/G-fullrand-r1', kind='gpu', exclusive=True,
            done=lambda: (r1_dir / 'best.pt').exists() and (r1_dir / 'state').exists() and (r1_dir / 'state').read_text().strip() == 'complete',
            command=[
                *q.base(), 'pointworld_dp3.train',
                '--output', str(r1_dir), '--data', *map(str, r1_data),
                '--shapes', *TRAIN_SHAPES,
                '--width', '320', '--depth', '5', '--cloud-points', '128', '--tip-knn', '32',
                '--solver', 'heun', '--logit-normal', '--endpoint-weight', '0.25',
                '--sym-aug', '--endgame-weight', '1.8', '--cloud-noise', '0.0015',
                '--weight-decay', '3e-4', '--lr', '1.2e-4', '--steps', '14000',
                '--init', str(r0_dir / 'best.pt'),
                '--device', 'cuda', '--threads', '4', '--seed', '9102',
            ],
        )], 'train_G_fullrand_r1')
    report.update(
        phase='stage4_eval_single_fullrand',
        stage3_dagger=dag_meta,
        r1_best=json.loads((r1_dir / 'best.json').read_text()),
        updated_unix=time.time(),
    )
    atomic(report_path, report)
    print('STAGE3_DONE', json.dumps(report['r1_best']), flush=True)

    # ── Stage 4: Single-Object Full-Random Benchmark (84 eps) + Standard dev16 Check (112 eps) ──
    e5_spec = ','.join(
        str(root / 'policies' / n / 'best.pt')
        for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')
    )
    r1_spec = str(r1_dir / 'best.pt')
    # E6-fullrand weights G-fullrand-r1 cleanly alongside our 5 strong generalists (2x G-fullrand-r1 + 5 generalists)
    e6_spec = ','.join([r1_spec, r1_spec] + e5_spec.split(','))

    s4 = {}
    s4['E5_old_nosubgoal'] = eval_single_fullrand(q, 'E5-old-nosubgoal', e5_spec, use_subgoal=False, samples=80)
    s4['G_fullrand_r1'] = eval_single_fullrand(q, 'G-fullrand-r1', r1_spec, use_subgoal=True, samples=80)
    s4['E6_fullrand'] = eval_single_fullrand(q, 'E6-fullrand', e6_spec, use_subgoal=True, samples=84)
    s4['E6_standard_dev16'] = eval_standard_dev16(q, 'E6-fullrand', e6_spec, samples=84)
    report.update(phase='stage5_two_object_fullrand', stage4_single_fullrand=s4, updated_unix=time.time())
    atomic(report_path, report)
    print('STAGE4_DONE', json.dumps(s4, indent=2), flush=True)

    # Pick strongest single-object full-random policy for final Two-Object Full-Random integration
    best_pol_name = 'E6_fullrand' if s4['E6_fullrand']['rate'] >= s4['G_fullrand_r1']['rate'] else 'G_fullrand_r1'
    best_pol_spec = e6_spec if best_pol_name == 'E6_fullrand' else r1_spec
    best_samples = 84 if best_pol_name == 'E6_fullrand' else 80

    # ── Stage 5: Two-Object Full-Random SE(2) Integration (20 completely random 2-object scenes) ──
    m_seeds = [seed_for(block, 'multi_object', 'T', k, round_index=22) for k in range(20)]
    m_folders, m_jobs = {}, []
    for tag, pol, use_sg, s4a, smp in (
        ('fullrand-n2-nosubgoal-E5', e5_spec, False, False, 80),
        ('fullrand-n2-final-geo', best_pol_spec, True, False, best_samples),
        ('fullrand-n2-final-shield4a', best_pol_spec, True, True, best_samples),
    ):
        f, js = sharded_multi_fullrand(q, tag, pol, m_seeds, shield_4a=s4a, use_subgoal=use_sg, samples=smp, shard=4)
        m_folders[tag] = f
        m_jobs.extend(js)
    q.require(m_jobs, 'stage5_two_object_fullrand_60_scenes')
    m_summary = {tag: slice_stats(f, 2, m_seeds) for tag, f in m_folders.items()}
    m_tally = {tag: tally_multi(f) for tag, f in m_folders.items()}

    report.update(
        phase='complete',
        selected_final_policy=best_pol_name,
        stage5_two_object_fullrand=m_summary,
        stage5_two_object_tally=m_tally,
        updated_unix=time.time(),
    )
    atomic(report_path, report)
    (root / 'state').write_text('final_fullrand_complete\n')
    print('FINAL_FULLRAND_COMPLETE', json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'final_fullrand.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Final full-random pipeline already running')
    q = Queue(root, config)
    try:
        run_pipeline(q)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'final-fullrand-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'final-fullrand-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
