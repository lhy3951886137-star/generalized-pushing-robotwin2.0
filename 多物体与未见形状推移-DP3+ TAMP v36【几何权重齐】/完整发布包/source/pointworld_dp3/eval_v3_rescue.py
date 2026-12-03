"""Fast 1-GPU verification of obj_stalled + full-horizon RGB-D stall rescue across G-merged-r1, G-v3-r0, G-v3-r1."""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import atomic
from pointworld_dp3.pipeline import Halt, Queue
from pointworld_dp3.stage_v3_single import eval_7_formal_zeroshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'singlev3_rescue.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)
    out = dict(phase='running', target_dev16_rate=0.92, results={})
    try:
        for pol in ('G-merged-r1', 'G-v3-r0', 'G-v3-r1'):
            tag = f'{pol}-rescue'
            res = eval_7_formal_zeroshot(q, tag, pol)
            out['results'][pol] = res
            atomic(root / 'reports' / 'single-v3-rescue.json', out)
            print('RESCUE_EVAL', pol, json.dumps(res), flush=True)
        best_pol = max(out['results'], key=lambda k: (out['results'][k]['dev16_rate'], out['results'][k]['formal20_T']['successes']))
        best_res = out['results'][best_pol]
        out.update(
            phase='complete',
            best_policy=best_pol,
            best_dev16_total=best_res['dev16_total'],
            best_dev16_rate=best_res['dev16_rate'],
            passed_92pct_gate=bool(best_res['dev16_rate'] >= 0.92),
            updated_unix=time.time(),
        )
        atomic(root / 'reports' / 'single-v3-rescue.json', out)
        (root / 'state').write_text('single_v3_rescue_complete\n')
        print('SINGLE_V3_RESCUE_COMPLETE', json.dumps(out, indent=2), flush=True)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'singlev3-rescue-error.json', dict(error=str(exc), unix=time.time()))
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'singlev3-rescue-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        raise


if __name__ == '__main__':
    main()
