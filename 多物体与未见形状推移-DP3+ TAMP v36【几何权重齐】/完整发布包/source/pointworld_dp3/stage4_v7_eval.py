"""Phase 2 Multi-Object v7 Benchmark (`pw-stage4-v7`):
  Upgrades over v6 (which reached 15/20 = 75.0% n=2 and 10/20 = 50.0% n=3 with 0 errors):
    1. IK-Safe Escape Lift & Hub-Fallback Transit (`safe_transit_and_descend`) — eliminates
       permanent back-edge IK arm freezes (`exec=0` on 86103010 / 86103014).
    2. Full-Range Deadlock Recovery (`obj_stalled >= 5` at any coverage/subgoal + `no_best_gain >= 6`
       at cov >= 0.78) + wider coarse strokes (up to 48mm) & side-edge escape pushes.
    3. Broader Back-Edge IK Lead-Out (`y >= 0.095, dy < -0.015`).
    4. Unused-Pool Replan Sharing (+10 replans for last remaining unfinished object within the same episode cap).
  Evaluates BOTH standard 20 n=2 + 20 n=3 (geo & shield4a) AND cross-table 12 n=2 + 12 n=3 (subgoal+4A).
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.pipeline import Halt, Queue, tally_multi
from pointworld_dp3.stage4_v6_eval import slice_stats


def sharded_v7_jobs(q, prefix, policy_spec, n_objects, seeds, shield_4a=False,
                    use_subgoal=True, cross_table=False, samples=80, shard=4):
    folder = q.root / 'rollouts' / 'multi-object-v7' / prefix
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(seeds), shard):
        sub = seeds[i:i + shard]
        command = [
            *q.base(), 'pointworld_dp3.multi_object',
            '--root', str(q.root), '--robotwin', q.config['robotwin'],
            '--policy', policy_spec,
            '--output', str(folder), '--n-objects', str(n_objects),
            '--seeds', *map(str, sub), '--shapes', *TRAIN_SHAPES,
            '--samples', str(samples), '--max-new', str(shard),
        ]
        if shield_4a:
            command.append('--shield-4a')
        if use_subgoal:
            command.append('--use-subgoal')
        if cross_table:
            command.append('--cross-table')
        jobs.append(dict(
            label=f'multi7/{prefix}/{i // shard}',
            kind='gpu',
            exclusive=shield_4a,
            done=lambda folder=folder, sub=sub, n_objects=n_objects: all(
                (folder / f'multi{n_objects}-{s}' / 'trial.json').exists() for s in sub
            ),
            command=command,
        ))
    return folder, jobs


def run_v7(q, policy_spec, samples=80):
    root, block = q.root, q.config['seed_block']
    n2_std = [seed_for(block, 'multi_object', 'T', k, round_index=2) for k in range(20)]
    n3_std = [seed_for(block, 'multi_object', 'T', k, round_index=3) for k in range(20)]
    n2_xt = [seed_for(block, 'multi_object', 'T', k, round_index=12) for k in range(12)]
    n3_xt = [seed_for(block, 'multi_object', 'T', k, round_index=13) for k in range(12)]

    # Part 1: Standard 20 n=2 + 20 n=3 paired suite (geo & shield4a)
    std_folders, std_jobs = {}, []
    for n_obj, seeds in ((2, n2_std), (3, n3_std)):
        for s4a in (False, True):
            tag = f'v7-n{n_obj}-{"shield4a" if s4a else "geo"}'
            f, js = sharded_v7_jobs(
                q, tag, policy_spec, n_obj, seeds,
                shield_4a=s4a, use_subgoal=True, cross_table=False, samples=samples, shard=4,
            )
            std_folders[tag] = f
            std_jobs.extend(js)

    q.require(std_jobs, 'stage4v7_standard_80_scenes')
    std_summary = {tag: tally_multi(f) for tag, f in std_folders.items()}
    matched12 = {
        tag: slice_stats(f, 2 if '-n2-' in tag else 3, n2_std[:12] if '-n2-' in tag else n3_std[:12])
        for tag, f in std_folders.items()
    }
    std_rich = {
        tag: slice_stats(f, 2 if '-n2-' in tag else 3, n2_std if '-n2-' in tag else n3_std)
        for tag, f in std_folders.items()
    }
    partial = dict(
        phase='running_cross_table',
        policy_label='E5-deadlock',
        standard_20_scenes=std_summary,
        standard_20_rich=std_rich,
        matched_12_scenes=matched12,
        updated_unix=time.time(),
    )
    atomic(root / 'reports' / 'stage4-v7.json', partial)
    print('STAGE4_V7_STD_DONE', json.dumps(partial, indent=2), flush=True)

    # Part 2: Cross-Table (16-26cm) & Obstacle-Corridor v7 (subgoal+4A)
    xt_folders, xt_jobs = {}, []
    for n_obj, seeds in ((2, n2_xt), (3, n3_xt)):
        tag = f'xtable-n{n_obj}-v7-subgoal-4a'
        f, js = sharded_v7_jobs(
            q, tag, policy_spec, n_obj, seeds,
            shield_4a=True, use_subgoal=True, cross_table=True, samples=samples, shard=4,
        )
        xt_folders[tag] = f
        xt_jobs.extend(js)

    q.require(xt_jobs, 'stage4v7_crosstable_24_scenes')
    xt_rich = {
        tag: slice_stats(f, 2 if '-n2-' in tag else 3, n2_xt if '-n2-' in tag else n3_xt)
        for tag, f in xt_folders.items()
    }

    out = dict(
        phase='complete',
        policy_label='E5-deadlock',
        standard_20_scenes=std_summary,
        standard_20_rich=std_rich,
        matched_12_scenes=matched12,
        cross_table_12_scenes=xt_rich,
        updated_unix=time.time(),
    )
    atomic(root / 'reports' / 'stage4-v7.json', out)
    (root / 'state').write_text('stage4_v7_complete\n')
    print('STAGE4_V7_COMPLETE', json.dumps(out, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--samples', type=int, default=80)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    policy_spec = ','.join(
        str(root / 'policies' / n / 'best.pt')
        for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')
    )
    lock = (root / 'stage4v7.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Stage 4 v7 already running')
    q = Queue(root, config)
    try:
        run_v7(q, policy_spec, samples=a.samples)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'stage4v7-error.json', dict(error=str(exc), unix=time.time()))
        (root / 'state').write_text('stage4_v7_halted\n')
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'stage4v7-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        (root / 'state').write_text('stage4_v7_error\n')
        raise


if __name__ == '__main__':
    main()
