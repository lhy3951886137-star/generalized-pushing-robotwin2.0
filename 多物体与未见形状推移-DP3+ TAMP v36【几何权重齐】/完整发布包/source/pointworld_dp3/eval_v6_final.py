"""Final v6 Evaluation on 8x A800 (`pw-final-v6`):
  Uses the trained clean `G-fullrand-clean` (selection_mm = 14.51mm) in `E6-clean`
  + Full 3-Layer Stack:
    - Layer 1: DP3+ E6-clean interior closed-loop policy
    - Layer 2: Calibrated Viability Barrier (MU=0.18) + Lateral Entry + Full-SE(2) Subgoal
    - Layer 3a: Precision Fine-Endgame Micro-Push (`plan_deadlock_push_queue` at cov>=0.78)
                + Limit-Surface Contact Escaper (Oblique / Hook / Pivot2)
    - Layer 3b: Tilted-Wrist Horizontal Snowplow Back-Edge Pull (38 deg -> +90mm +Y reach, 7/7 shapes,
                triggers on >=10mm back-edge overshoot!) + Top-Down 2-Finger Pinch-Pull for rotation stalls
  Evaluates:
    1. Single-Object Full-Random (84 eps, seeds 85950000+)
    2. Two-Object Full-Random (20 geo + 20 shield4a, seeds 86122000..19)
    3. Standard dev16 zero-regression check (112 eps, E5-deadlock)
  Also preserves full 20/20 `fullrand-n2-v5-geo` stats for complete v1->v6 ablation table!
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import atomic, seed_for
from pointworld_dp3.final_fullrand_pipeline import (
    eval_single_fullrand, eval_standard_dev16, sharded_multi_fullrand,
)
from pointworld_dp3.pipeline import Halt, Queue, tally_multi
from pointworld_dp3.stage4_v6_eval import slice_stats
from pointworld_dp3.train_clean_and_eval_v5 import v5_diagnostics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'final_v6.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)
    report_path = root / 'reports' / 'final-fullrand-v6.json'

    clean_dir = root / 'policies' / 'G-fullrand-clean'
    clean_ckpt = str(clean_dir / 'best.pt')
    base4 = [str(root / 'policies' / n / 'best.pt') for n in ('G-merged-r1', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')]
    e6_clean = ','.join([clean_ckpt, clean_ckpt] + base4)
    e5_std = ','.join(str(root / 'policies' / n / 'best.pt') for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1'))

    m_seeds = [seed_for(config['seed_block'], 'multi_object', 'T', k, round_index=22) for k in range(20)]

    # Preserve completed 20/20 v5-geo stats if present
    v5_geo_dir = root / 'rollouts' / 'multi-fullrand' / 'fullrand-n2-v5-geo'
    v5_geo_stats = slice_stats(v5_geo_dir, 2, m_seeds) if len(list(v5_geo_dir.glob('*/trial.json'))) == 20 else None

    rep = dict(
        phase='eval_single_v6',
        clean_best=json.loads((clean_dir / 'best.json').read_text()),
        v5_geo_20=v5_geo_stats,
        updated_unix=time.time(),
    )
    atomic(report_path, rep)
    try:
        # 1. Single-Object Full-Random (84 eps, exact same seeds 85950000+)
        s_v6 = eval_single_fullrand(q, 'E6-clean-v6', e6_clean, use_subgoal=True, samples=84)
        s_diag = v5_diagnostics(root / 'rollouts' / 'eval-fullrand' / 'E6-clean-v6', is_multi=False)
        rep.update(phase='eval_multi_v6', single_E6_clean_v6=s_v6, single_v6_diagnostics=s_diag, updated_unix=time.time())
        atomic(report_path, rep)
        print('V6_SINGLE_DONE', json.dumps(s_v6), json.dumps(s_diag), flush=True)

        # 2. Two-Object Full-Random (20 geo + 20 shield4a, exact same seeds 86122000..19)
        m_folders, m_jobs = {}, []
        for tag, s4a in (('fullrand-n2-v6-geo', False), ('fullrand-n2-v6-shield4a', True)):
            f, js = sharded_multi_fullrand(q, tag, e6_clean, m_seeds, shield_4a=s4a, use_subgoal=True, samples=84, shard=4)
            m_folders[tag] = f
            m_jobs.extend(js)
        q.require(m_jobs, 'eval_multi_v6_40_scenes')
        m_rich = {tag: slice_stats(f, 2, m_seeds) for tag, f in m_folders.items()}
        m_diag = {tag: v5_diagnostics(f, is_multi=True) for tag, f in m_folders.items()}

        # 3. Standard dev16 zero-regression check (112 eps)
        dev_v6 = eval_standard_dev16(q, 'E5-deadlock-v6', e5_std, samples=80)
        rep.update(
            phase='complete',
            two_object_v6=m_rich,
            two_object_v6_tally={tag: tally_multi(f) for tag, f in m_folders.items()},
            two_object_v6_diagnostics=m_diag,
            standard_dev16_v6=dev_v6,
            updated_unix=time.time(),
        )
        atomic(report_path, rep)
        (root / 'state').write_text('final_v6_complete\n')
        print('FINAL_V6_COMPLETE', json.dumps({k: v for k, v in rep.items() if k != 'clean_best'}, indent=2), flush=True)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'final-v6-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'final-v6-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
