"""Step 1 Closed-Loop Evaluation of 3-Layer Full-Random Stack (`pw-fullrand-v3`):
  1. Single-Object Full-Random (84 eps, E6-fullrand-v3: DP3+ + Viability Barrier + Lateral Entry + Contact Escaper)
  2. Two-Object Full-Random (20 scenes geo + 20 scenes shield4a, same seeds 86122000..19)
  3. Standard dev16 zero-regression check (112 eps, E5-deadlock-v3)
Saves incremental & finalized results to `reports/final-fullrand-v3.json`.
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import atomic, seed_for
from pointworld_dp3.final_fullrand_pipeline import eval_single_fullrand, eval_standard_dev16, sharded_multi_fullrand
from pointworld_dp3.pipeline import Halt, Queue, tally_multi
from pointworld_dp3.stage4_v6_eval import slice_stats


def escape_diagnostics(folder, is_multi=False):
    glob_pat = '*/trial.json' if is_multi else '*/*/*/trial.json'
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob(glob_pat))]
    return dict(
        episodes=len(rows),
        viability_vetoes=sum(int(r.get('viability_vetoes', 0)) for r in rows),
        escape_oblique=sum(int(r.get('escape_oblique', 0)) for r in rows),
        escape_hook=sum(int(r.get('escape_hook', 0)) for r in rows),
        escape_pivot2=sum(int(r.get('escape_pivot2', 0)) for r in rows),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'fullrand_v3.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)

    e5_spec = ','.join(
        str(root / 'policies' / n / 'best.pt')
        for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')
    )
    r1_spec = str(root / 'policies' / 'G-fullrand-r1' / 'best.pt')
    e6_spec = ','.join([r1_spec, r1_spec] + e5_spec.split(','))
    block = config['seed_block']
    m_seeds = [seed_for(block, 'multi_object', 'T', k, round_index=22) for k in range(20)]

    out = dict(phase='running_single_fullrand_v3', updated_unix=time.time())
    report_path = root / 'reports' / 'final-fullrand-v3.json'
    atomic(report_path, out)
    try:
        # 1. Single-Object Full-Random (84 eps)
        s_v3 = eval_single_fullrand(q, 'E6-fullrand-v3', e6_spec, use_subgoal=True, samples=84)
        s_diag = escape_diagnostics(root / 'rollouts' / 'eval-fullrand' / 'E6-fullrand-v3', is_multi=False)
        out.update(
            phase='running_multi_fullrand_v3',
            single_E6_fullrand_v3=s_v3,
            single_v3_diagnostics=s_diag,
            updated_unix=time.time(),
        )
        atomic(report_path, out)
        print('V3_SINGLE_DONE', json.dumps(s_v3), json.dumps(s_diag), flush=True)

        # 2. Two-Object Full-Random (20 geo + 20 shield4a)
        m_folders, m_jobs = {}, []
        for tag, s4a in (('fullrand-n2-v3-geo', False), ('fullrand-n2-v3-shield4a', True)):
            f, js = sharded_multi_fullrand(q, tag, e6_spec, m_seeds, shield_4a=s4a, use_subgoal=True, samples=84, shard=4)
            m_folders[tag] = f
            m_jobs.extend(js)
        q.require(m_jobs, 'fullrand_v3_multi_40_scenes')
        m_rich = {tag: slice_stats(f, 2, m_seeds) for tag, f in m_folders.items()}
        m_diag = {tag: escape_diagnostics(f, is_multi=True) for tag, f in m_folders.items()}
        out.update(
            phase='running_dev16_regression',
            two_object_v3=m_rich,
            two_object_v3_tally={tag: tally_multi(f) for tag, f in m_folders.items()},
            two_object_v3_diagnostics=m_diag,
            updated_unix=time.time(),
        )
        atomic(report_path, out)
        print('V3_MULTI_DONE', json.dumps(m_rich, indent=2), flush=True)

        # 3. Standard dev16 zero-regression check (112 eps, E5-deadlock-v3)
        dev_v3 = eval_standard_dev16(q, 'E5-deadlock-v3', e5_spec, samples=80)
        out.update(
            phase='complete',
            standard_dev16_v3=dev_v3,
            passed_single_88pct=bool(s_v3['rate'] >= 0.88),
            passed_multi_70pct=bool(m_rich['fullrand-n2-v3-shield4a']['all_success_rate'] >= 0.70),
            updated_unix=time.time(),
        )
        atomic(report_path, out)
        print('V3_FULLRAND_COMPLETE', json.dumps(out, indent=2), flush=True)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'fullrand-v3-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'fullrand-v3-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
