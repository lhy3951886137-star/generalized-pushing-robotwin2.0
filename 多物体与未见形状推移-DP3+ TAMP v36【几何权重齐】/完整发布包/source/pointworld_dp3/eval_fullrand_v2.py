"""Fast v2 Full-Random Polish Eval (`pw-fullrand-v2`) with NAMO anti-pingpong & SE(2) rotation torque-lever rescue."""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import atomic, seed_for
from pointworld_dp3.final_fullrand_pipeline import eval_single_fullrand, sharded_multi_fullrand
from pointworld_dp3.pipeline import Halt, Queue, tally_multi
from pointworld_dp3.stage4_v6_eval import slice_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'fullrand_v2.lock').open('a')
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
    out = dict(phase='running_single', updated_unix=time.time())
    try:
        s_v2 = eval_single_fullrand(q, 'E6-fullrand-v2', e6_spec, use_subgoal=True, samples=84)
        out.update(phase='running_multi', single_E6_fullrand_v2=s_v2, updated_unix=time.time())
        atomic(root / 'reports' / 'final-fullrand-v2.json', out)
        print('V2_SINGLE_DONE', json.dumps(s_v2), flush=True)

        m_folders, m_jobs = {}, []
        for tag, s4a in (('fullrand-n2-v2-geo', False), ('fullrand-n2-v2-shield4a', True)):
            f, js = sharded_multi_fullrand(q, tag, e6_spec, m_seeds, shield_4a=s4a, use_subgoal=True, samples=84, shard=4)
            m_folders[tag] = f
            m_jobs.extend(js)
        q.require(m_jobs, 'fullrand_v2_multi_40_scenes')
        out.update(
            phase='complete',
            two_object_v2={tag: slice_stats(f, 2, m_seeds) for tag, f in m_folders.items()},
            two_object_v2_tally={tag: tally_multi(f) for tag, f in m_folders.items()},
            updated_unix=time.time(),
        )
        atomic(root / 'reports' / 'final-fullrand-v2.json', out)
        print('V2_FULLRAND_COMPLETE', json.dumps(out, indent=2), flush=True)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'fullrand-v2-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'fullrand-v2-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
