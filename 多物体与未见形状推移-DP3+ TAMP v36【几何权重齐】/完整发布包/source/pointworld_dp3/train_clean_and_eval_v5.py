"""Final Best-Architecture Clean Training & Evaluation (`pw-final-v5`):
  1. Train `G-fullrand-clean` on 100%-SUCCESS-ONLY full-random + hard-back-edge/180° data
     (`fullrand-clean-successonly.npz`: 5,855 pure states from 471 successful episodes, 0 failed DAgger noise!)
     combined with clean multi-shape demos + endgame-94 + clean DAgger.
  2. Assemble ultra-clean consensus ensemble `E6-clean = 2x G-fullrand-clean + G-merged-r1 + G-v3-r0 + G-v4-r0 + G-v4-r1`
     + 3-Layer Stack (DP3+ interior + Viability Barrier + Lateral Entry + Limit-Surface Escaper + Real-Physics Pinch-Pull).
  3. Evaluate:
       - Single-Object Full-Random (84 eps, exact same seeds 85950000+)
       - Two-Object Full-Random (20 geo + 20 shield4a, exact same seeds 86122000..19)
       - Standard dev16 zero-regression check (112 eps, E5-deadlock)
  Saves to `reports/final-fullrand-v5.json`.
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.final_fullrand_pipeline import (
    base_clean_datasets, eval_single_fullrand, eval_standard_dev16, sharded_multi_fullrand,
)
from pointworld_dp3.pipeline import Halt, Queue, tally_multi
from pointworld_dp3.stage4_v6_eval import slice_stats


def v5_diagnostics(folder, is_multi=False):
    glob_pat = '*/trial.json' if is_multi else '*/*/*/trial.json'
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob(glob_pat))]
    return dict(
        episodes=len(rows),
        viability_vetoes=sum(int(r.get('viability_vetoes', 0)) for r in rows),
        escape_oblique=sum(int(r.get('escape_oblique', 0)) for r in rows),
        escape_hook=sum(int(r.get('escape_hook', 0)) for r in rows),
        escape_pivot2=sum(int(r.get('escape_pivot2', 0)) for r in rows),
        pinch_rescues=sum(int(r.get('pinch_rescues', 0)) for r in rows),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'final_v5.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)
    report_path = root / 'reports' / 'final-fullrand-v5.json'
    rep = dict(phase='train_clean', updated_unix=time.time())
    atomic(report_path, rep)
    try:
        # 1. Train G-fullrand-clean on 100%-success-only fullrand-clean-successonly.npz + clean multi-shape data
        clean_dir = root / 'policies' / 'G-fullrand-clean'
        clean_data = base_clean_datasets(root) + [root / 'data' / 'fullrand-clean-successonly.npz']
        if not (clean_dir / 'best.pt').exists() or not (clean_dir / 'state').exists() or (clean_dir / 'state').read_text().strip() != 'complete':
            q.require([dict(
                label='train/G-fullrand-clean', kind='gpu', exclusive=True,
                done=lambda: (clean_dir / 'best.pt').exists() and (clean_dir / 'state').exists() and (clean_dir / 'state').read_text().strip() == 'complete',
                command=[
                    *q.base(), 'pointworld_dp3.train',
                    '--output', str(clean_dir), '--data', *map(str, clean_data),
                    '--shapes', *TRAIN_SHAPES,
                    '--width', '320', '--depth', '5', '--cloud-points', '128', '--tip-knn', '32',
                    '--solver', 'heun', '--logit-normal', '--endpoint-weight', '0.30',
                    '--sym-aug', '--endgame-weight', '1.8', '--cloud-noise', '0.0015',
                    '--weight-decay', '3e-4', '--lr', '1.6e-4', '--steps', '20000',
                    '--init', str(root / 'policies' / 'G-v4-r1' / 'best.pt'),
                    '--device', 'cuda', '--threads', '4', '--seed', '9505',
                ],
            )], 'train_G_fullrand_clean')
        rep.update(phase='eval_single_v5', clean_best=json.loads((clean_dir / 'best.json').read_text()), updated_unix=time.time())
        atomic(report_path, rep)
        print('TRAIN_CLEAN_DONE', rep['clean_best']['step'], rep['clean_best']['selection_mm'], flush=True)

        # 2. Clean consensus ensemble: 2x G-fullrand-clean + 4 cleanest generalists (exclude noisy r2!)
        clean_ckpt = str(clean_dir / 'best.pt')
        base4 = [str(root / 'policies' / n / 'best.pt') for n in ('G-merged-r1', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')]
        e6_clean = ','.join([clean_ckpt, clean_ckpt] + base4)
        e5_std = ','.join(str(root / 'policies' / n / 'best.pt') for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1'))

        # 3. Single-Object Full-Random (84 eps, exact same seeds 85950000+)
        s_v5 = eval_single_fullrand(q, 'E6-clean-v5', e6_clean, use_subgoal=True, samples=84)
        s_diag = v5_diagnostics(root / 'rollouts' / 'eval-fullrand' / 'E6-clean-v5', is_multi=False)
        rep.update(phase='eval_multi_v5', single_E6_clean_v5=s_v5, single_v5_diagnostics=s_diag, updated_unix=time.time())
        atomic(report_path, rep)
        print('V5_SINGLE_DONE', json.dumps(s_v5), json.dumps(s_diag), flush=True)

        # 4. Two-Object Full-Random (20 geo + 20 shield4a, exact same seeds 86122000..19)
        m_seeds = [seed_for(config['seed_block'], 'multi_object', 'T', k, round_index=22) for k in range(20)]
        m_folders, m_jobs = {}, []
        for tag, s4a in (('fullrand-n2-v5-geo', False), ('fullrand-n2-v5-shield4a', True)):
            f, js = sharded_multi_fullrand(q, tag, e6_clean, m_seeds, shield_4a=s4a, use_subgoal=True, samples=84, shard=4)
            m_folders[tag] = f
            m_jobs.extend(js)
        q.require(m_jobs, 'eval_multi_v5_40_scenes')
        m_rich = {tag: slice_stats(f, 2, m_seeds) for tag, f in m_folders.items()}
        m_diag = {tag: v5_diagnostics(f, is_multi=True) for tag, f in m_folders.items()}

        # 5. Standard dev16 zero-regression check (112 eps)
        dev_v5 = eval_standard_dev16(q, 'E5-deadlock-v5', e5_std, samples=80)
        rep.update(
            phase='complete',
            two_object_v5=m_rich,
            two_object_v5_tally={tag: tally_multi(f) for tag, f in m_folders.items()},
            two_object_v5_diagnostics=m_diag,
            standard_dev16_v5=dev_v5,
            updated_unix=time.time(),
        )
        atomic(report_path, rep)
        (root / 'state').write_text('final_v5_complete\n')
        print('FINAL_V5_COMPLETE', json.dumps({k: v for k, v in rep.items() if k != 'clean_best'}, indent=2), flush=True)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'final-v5-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'final-v5-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
