"""Phase 2 Multi-Object v6 Benchmark (`pw-stage4-v6`):
  1. Uses the >=92% Phase-1 champion policy (auto-selected from reports/single-deadlock.json or CLI `--policy`)
  2. Standard 20 n=2 + 20 n=3 paired suite (exact seeds 86102000..19, 86103000..19 -> apples-to-apples vs v2/v5):
       - v6-n2-geo       (SE(2) A* subgoal + Back-Edge IK escape + NAMO + deadlock recovery)
       - v6-n2-shield4a  (+ Table-excluded Active-Trajectory PointWorld 4A Safety Shield)
       - v6-n3-geo
       - v6-n3-shield4a
  3. Cross-Table Long-Distance (16-26cm) & Obstacle-Corridor Stress Ablation (12 n=2 + 12 n=3 scenes):
       - xtable-n2-nosubgoal  vs  xtable-n2-subgoal-4a
       - xtable-n3-nosubgoal  vs  xtable-n3-subgoal-4a
  Strictly respects `host.json` (1 GPU ONLY: GPU 7).
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.pipeline import Halt, Queue, tally_multi


def sharded_v6_jobs(q, prefix, policy_spec, n_objects, seeds, shield_4a=False,
                    use_subgoal=True, cross_table=False, samples=64, shard=4):
    folder = q.root / 'rollouts' / 'multi-object-v6' / prefix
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
            label=f'multi6/{prefix}/{i // shard}',
            kind='gpu',
            exclusive=shield_4a,
            done=lambda folder=folder, sub=sub, n_objects=n_objects: all(
                (folder / f'multi{n_objects}-{s}' / 'trial.json').exists() for s in sub
            ),
            command=command,
        ))
    return folder, jobs


def slice_stats(folder, n_obj, seeds):
    rows = [json.loads((folder / f'multi{n_obj}-{s}' / 'trial.json').read_text())
            for s in seeds if (folder / f'multi{n_obj}-{s}' / 'trial.json').exists()]
    if not rows:
        return {}
    return dict(
        episodes=len(rows),
        all_success=sum(bool(r['all_success']) for r in rows),
        all_success_rate=round(sum(bool(r['all_success']) for r in rows) / len(rows), 4),
        objects_succeeded=sum(int(r['objects_succeeded']) for r in rows),
        total_objects=sum(int(r['n_objects']) for r in rows),
        errors=sum(r['status'] == 'error' for r in rows),
        drift_over_10mm=sum(int(r.get('bystander_disturbances_over_10mm', 0)) for r in rows),
        subgoal_steps=sum(int(r.get('subgoal_steps', 0)) for r in rows),
        namo_parks=sum(int(r.get('namo_parks', 0)) for r in rows),
        micro_recoveries=sum(int(r.get('micro_recoveries', 0)) for r in rows),
        shield4a_queries=sum(int(r.get('shield4a_queries', 0)) for r in rows),
        shield4a_vetoes=sum(int(r.get('shield4a_vetoes', 0)) for r in rows),
    )


def run_v6(q, policy_spec, policy_label, samples=80):
    root, block = q.root, q.config['seed_block']
    n2_std = [seed_for(block, 'multi_object', 'T', k, round_index=2) for k in range(20)]
    n3_std = [seed_for(block, 'multi_object', 'T', k, round_index=3) for k in range(20)]
    n2_xt = [seed_for(block, 'multi_object', 'T', k, round_index=12) for k in range(12)]
    n3_xt = [seed_for(block, 'multi_object', 'T', k, round_index=13) for k in range(12)]

    # Part 1: Standard 20 n=2 + 20 n=3 paired suite (geo vs shield4a, both with v6 subgoal + deadlock recovery)
    std_folders, std_jobs = {}, []
    for n_obj, seeds in ((2, n2_std), (3, n3_std)):
        for s4a in (False, True):
            tag = f'v6-n{n_obj}-{"shield4a" if s4a else "geo"}'
            f, js = sharded_v6_jobs(
                q, tag, policy_spec, n_obj, seeds,
                shield_4a=s4a, use_subgoal=True, cross_table=False, samples=samples, shard=4,
            )
            std_folders[tag] = f
            std_jobs.extend(js)

    q.require(std_jobs, 'stage4v6_standard_80_scenes')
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
        policy_label=policy_label,
        policy_spec=policy_spec.split(','),
        standard_20_scenes=std_summary,
        standard_20_rich=std_rich,
        matched_12_scenes=matched12,
        updated_unix=time.time(),
    )
    atomic(root / 'reports' / 'stage4-v6.json', partial)
    print('STAGE4_V6_STD_DONE', json.dumps(partial, indent=2), flush=True)

    # Part 2: Cross-Table (16-26cm) & Obstacle-Corridor Stress Ablation (nosubgoal vs subgoal+4A)
    xt_folders, xt_jobs = {}, []
    for n_obj, seeds in ((2, n2_xt), (3, n3_xt)):
        for tag, use_sg, s4a in (
            (f'xtable-n{n_obj}-nosubgoal', False, False),
            (f'xtable-n{n_obj}-subgoal-4a', True, True),
        ):
            f, js = sharded_v6_jobs(
                q, tag, policy_spec, n_obj, seeds,
                shield_4a=s4a, use_subgoal=use_sg, cross_table=True, samples=samples, shard=4,
            )
            xt_folders[tag] = f
            xt_jobs.extend(js)

    q.require(xt_jobs, 'stage4v6_crosstable_48_scenes')
    xt_rich = {
        tag: slice_stats(f, 2 if '-n2-' in tag else 3, n2_xt if '-n2-' in tag else n3_xt)
        for tag, f in xt_folders.items()
    }

    out = dict(
        phase='complete',
        policy_label=policy_label,
        policy_spec=policy_spec.split(','),
        standard_20_scenes=std_summary,
        standard_20_rich=std_rich,
        matched_12_scenes=matched12,
        cross_table_12_scenes=xt_rich,
        updated_unix=time.time(),
    )
    atomic(root / 'reports' / 'stage4-v6.json', out)
    (root / 'state').write_text('stage4_v6_complete\n')
    print('STAGE4_V6_COMPLETE', json.dumps(out, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--policy', type=str, default='auto')
    p.add_argument('--policy-label', type=str, default='E5-deadlock')
    p.add_argument('--samples', type=int, default=80)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    if a.policy == 'auto':
        policy_spec = ','.join(
            str(root / 'policies' / n / 'best.pt')
            for n in ('G-merged-r1', 'G-merged-r2', 'G-v3-r0', 'G-v4-r0', 'G-v4-r1')
        )
    else:
        policy_spec = a.policy
    lock = (root / 'stage4v6.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Stage 4 v6 already running')
    q = Queue(root, config)
    try:
        run_v6(q, policy_spec, a.policy_label, samples=a.samples)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'stage4v6-error.json', dict(error=str(exc), unix=time.time()))
        (root / 'state').write_text('stage4_v6_halted\n')
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'stage4v6-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        (root / 'state').write_text('stage4_v6_error\n')
        raise


if __name__ == '__main__':
    main()
