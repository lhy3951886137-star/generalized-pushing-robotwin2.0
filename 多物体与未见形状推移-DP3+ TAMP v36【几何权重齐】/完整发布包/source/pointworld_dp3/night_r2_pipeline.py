"""Step 2 Nighttime Multi-GPU Targeted R2 Upgrade (`pw-night-r2`):
  1. Collect 248 hard-focused teacher demos (`hard_full_random`: 50% back-edge traps, 25% back-edge targets,
     25% extreme 100°-180° rotations, extra allocation on triangle/pentagon/T/L) -> `data/demos-hard-r2.npz`.
  2. Collect 112 closed-loop hard DAgger eps using `G-fullrand-r1` (`beta=0.25`) -> `data/dagger-hard-r2.npz`.
  3. Train `G-fullrand-r2` (warm-started from `G-fullrand-r1`, 18k steps, Heun, sym_aug, balanced source=2).
  4. Evaluate `E7-fullrand-v4` (`2x G-fullrand-r2 + G-fullrand-r1 + E5` + refined 3-Layer Stack with
     no_y_escape>=2, non-trapped Viability Barrier, and unlocked 2-Step Pivot-then-Pull):
       - Single-Object Full-Random (84 eps, same seeds)
       - Two-Object Full-Random (20 geo + 20 shield4a, same seeds 86122000..19)
       - Standard dev16 zero-regression check (112 eps)
  Saves to `reports/final-fullrand-v4.json`.
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import ORDER, TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.eval_fullrand_v3 import escape_diagnostics
from pointworld_dp3.final_fullrand_pipeline import (
    base_clean_datasets, eval_single_fullrand, eval_standard_dev16, sharded_multi_fullrand,
)
from pointworld_dp3.pipeline import Halt, Queue, tally_multi
from pointworld_dp3.stage4_v6_eval import slice_stats


def sharded_hard_jobs(q, prefix, tag, shape, seeds, actor, policy=None, beta=0.0,
                      label=False, samples=64, shard=4):
    rows = [dict(seed=int(sd), scene='hard_full_random', hard=False) for sd in seeds]
    folders, jobs = [], []
    for i in range(0, len(rows), shard):
        sub = rows[i:i + shard]
        folder = q.root / 'rollouts' / prefix / tag / shape / str(i // shard)
        folder.mkdir(parents=True, exist_ok=True)
        spec = folder / 'spec.json'
        payload = dict(
            shape=shape, actor=actor, label=label, beta=beta,
            use_subgoal=True, max_replans=36, teacher_memory='persistent',
            samples=samples, episodes=sub,
        )
        if policy is not None:
            payload['policy'] = policy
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


def run_night_r2(q):
    root, block = q.root, q.config['seed_block']
    report_path = root / 'reports' / 'final-fullrand-v4.json'
    rep = dict(phase='r2_hard_demos', updated_unix=time.time())
    atomic(report_path, rep)

    # 1. Targeted Hard-Full-Random Teacher Demos (156 eps, heavily focused on triangle/pentagon/T/L back-edge & 180° rot)
    counts = dict(triangle=32, pentagon=32, T=24, L=24, cross=16, rectangle=16, square=12)
    demo_folders, demo_jobs = [], []
    for s in TRAIN_SHAPES:
        s_idx = ORDER.index(s)
        seeds = [block + 700000 + s_idx * 10000 + k for k in range(counts[s])]
        fs, js = sharded_hard_jobs(q, 'demos-hard-r2', 'teacher', s, seeds, actor='teacher', label=True, shard=4)
        demo_folders.extend(fs)
        demo_jobs.extend(js)
    q.require(demo_jobs, 'r2_hard_demos_156')

    hard_demo_npz = root / 'data' / 'demos-hard-r2.npz'
    if not hard_demo_npz.exists():
        q.require([dict(
            label='merge/demos-hard-r2', kind='cpu', exclusive=False,
            done=lambda: hard_demo_npz.exists(),
            command=[
                *q.base(), 'pointworld_dp3.dataset', 'merge',
                '--folders', *map(str, demo_folders), '--output', str(hard_demo_npz), '--source', '2',
            ],
        )], 'merge_demos_hard_r2')
    rep.update(phase='r2_hard_dagger', hard_demos=json.loads(hard_demo_npz.with_suffix('.json').read_text()), updated_unix=time.time())
    atomic(report_path, rep)

    # 2. Closed-Loop Hard DAgger (84 eps = 12/shape using G-fullrand-r1)
    r1_ckpt = str(root / 'policies' / 'G-fullrand-r1' / 'best.pt')
    dag_folders, dag_jobs = [], []
    for s in TRAIN_SHAPES:
        s_idx = ORDER.index(s)
        seeds = [block + 780000 + s_idx * 1000 + k for k in range(12)]
        fs, js = sharded_hard_jobs(
            q, 'dagger-hard-r2', 'mixture', s, seeds, actor='mixture',
            policy=r1_ckpt, beta=0.25, label=True, samples=64, shard=4,
        )
        dag_folders.extend(fs)
        dag_jobs.extend(js)
    q.require(dag_jobs, 'r2_hard_dagger_112')

    hard_dag_npz = root / 'data' / 'dagger-hard-r2.npz'
    if not hard_dag_npz.exists():
        q.require([dict(
            label='merge/dagger-hard-r2', kind='cpu', exclusive=False,
            done=lambda: hard_dag_npz.exists(),
            command=[
                *q.base(), 'pointworld_dp3.dataset', 'merge',
                '--folders', *map(str, dag_folders), '--output', str(hard_dag_npz), '--source', '2',
            ],
        )], 'merge_dagger_hard_r2')
    rep.update(phase='r2_train', hard_dagger=json.loads(hard_dag_npz.with_suffix('.json').read_text()), updated_unix=time.time())
    atomic(report_path, rep)

    # 3. Train G-fullrand-r2 (warm-start from G-fullrand-r1)
    r2_dir = root / 'policies' / 'G-fullrand-r2'
    r2_data = base_clean_datasets(root) + [
        root / 'data' / 'demos-fullrand.npz',
        root / 'data' / 'dagger-fullrand-r1.npz',
        hard_demo_npz,
        hard_dag_npz,
    ]
    if not (r2_dir / 'best.pt').exists() or not (r2_dir / 'state').exists() or (r2_dir / 'state').read_text().strip() != 'complete':
        q.require([dict(
            label='train/G-fullrand-r2', kind='gpu', exclusive=True,
            done=lambda: (r2_dir / 'best.pt').exists() and (r2_dir / 'state').exists() and (r2_dir / 'state').read_text().strip() == 'complete',
            command=[
                *q.base(), 'pointworld_dp3.train',
                '--output', str(r2_dir), '--data', *map(str, r2_data),
                '--shapes', *TRAIN_SHAPES,
                '--width', '320', '--depth', '5', '--cloud-points', '128', '--tip-knn', '32',
                '--solver', 'heun', '--logit-normal', '--endpoint-weight', '0.25',
                '--sym-aug', '--endgame-weight', '1.8', '--cloud-noise', '0.0015',
                '--weight-decay', '3e-4', '--lr', '1.5e-4', '--steps', '18000',
                '--init', r1_ckpt,
                '--device', 'cuda', '--threads', '4', '--seed', '9202',
            ],
        )], 'train_G_fullrand_r2')
    rep.update(phase='r2_eval_single', r2_best=json.loads((r2_dir / 'best.json').read_text()), updated_unix=time.time())
    atomic(report_path, rep)

    # 4. Evaluate E7-fullrand-v4 (2x G-fullrand-r2 + G-fullrand-r1 + E5) + refined 3-Layer Stack
    e5_list = [str(root / 'policies' / n / 'best.pt') for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')]
    r2_ckpt = str(r2_dir / 'best.pt')
    e7_spec = ','.join([r2_ckpt, r2_ckpt, r1_ckpt] + e5_list)

    s_v4 = eval_single_fullrand(q, 'E7-fullrand-v4', e7_spec, use_subgoal=True, samples=80)
    s_diag = escape_diagnostics(root / 'rollouts' / 'eval-fullrand' / 'E7-fullrand-v4', is_multi=False)
    rep.update(
        phase='r2_eval_multi',
        single_E7_fullrand_v4=s_v4,
        single_v4_diagnostics=s_diag,
        updated_unix=time.time(),
    )
    atomic(report_path, rep)
    print('V4_SINGLE_DONE', json.dumps(s_v4), json.dumps(s_diag), flush=True)

    m_seeds = [seed_for(block, 'multi_object', 'T', k, round_index=22) for k in range(20)]
    m_folders, m_jobs = {}, []
    for tag, s4a in (('fullrand-n2-v4-geo', False), ('fullrand-n2-v4-shield4a', True)):
        f, js = sharded_multi_fullrand(q, tag, e7_spec, m_seeds, shield_4a=s4a, use_subgoal=True, samples=80, shard=4)
        m_folders[tag] = f
        m_jobs.extend(js)
    q.require(m_jobs, 'r2_eval_multi_40_scenes')
    m_rich = {tag: slice_stats(f, 2, m_seeds) for tag, f in m_folders.items()}
    m_diag = {tag: escape_diagnostics(f, is_multi=True) for tag, f in m_folders.items()}

    dev_v4 = eval_standard_dev16(q, 'E5-deadlock-v3', ','.join(e5_list), samples=80)
    rep.update(
        phase='complete',
        two_object_v4=m_rich,
        two_object_v4_tally={tag: tally_multi(f) for tag, f in m_folders.items()},
        two_object_v4_diagnostics=m_diag,
        standard_dev16_check=dev_v4,
        updated_unix=time.time(),
    )
    atomic(report_path, rep)
    (root / 'state').write_text('night_r2_complete\n')
    print('NIGHT_R2_COMPLETE', json.dumps({k: v for k, v in rep.items() if k != 'r2_best'}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'night_r2.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)
    try:
        run_night_r2(q)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'night-r2-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'night-r2-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
