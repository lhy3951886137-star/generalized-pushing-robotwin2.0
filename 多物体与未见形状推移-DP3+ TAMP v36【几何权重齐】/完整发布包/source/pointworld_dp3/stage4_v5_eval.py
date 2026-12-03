"""Clean v5 Paired Multi-Object Benchmark (`pw-stage4-v5`):
  - Table-excluded Active-Trajectory PointWorld 4A Safety Shield (`scene['bystanders']`, 0 table false vetoes)
  - Pure DP3+ Policy Authority (no open-loop `servo_paths` hijacking; micro-push only on true freeze `stagnant>=3`)
  - Step-0 camera-occlusion recovery guard (`0` RGB-D occlusion errors)
  - Full 2x2x2 paired matrix on exact 20 n2 + 20 n3 scenes (86102000..19, 86103000..19):
      {G-merged-r1, G-merged-r2} x {geo-only, shield4a-v5} x {2-object, 3-object} = 160 scenes!
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import TRAIN_SHAPES, atomic, seed_for
from pointworld_dp3.pipeline import Halt, Queue, tally_multi


def v5_sharded_jobs(q, prefix, policy_name, n_objects, seeds, shield_4a=False, shard=4):
    folder = q.root / 'rollouts' / 'multi-object-v5' / prefix
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(seeds), shard):
        sub = seeds[i:i + shard]
        command = [
            *q.base(), 'pointworld_dp3.multi_object',
            '--root', str(q.root), '--robotwin', q.config['robotwin'],
            '--policy', str(q.root / 'policies' / policy_name / 'best.pt'),
            '--output', str(folder), '--n-objects', str(n_objects),
            '--seeds', *map(str, sub), '--shapes', *TRAIN_SHAPES,
            '--samples', '48', '--max-new', '4',
        ]
        if shield_4a:
            command.append('--shield-4a')
        jobs.append(dict(
            label=f'multi5/{prefix}/{i // shard}',
            kind='gpu',
            exclusive=shield_4a,
            done=lambda folder=folder, sub=sub, n_objects=n_objects: all(
                (folder / f'multi{n_objects}-{s}' / 'trial.json').exists() for s in sub
            ),
            command=command,
        ))
    return folder, jobs


def run_v5(q):
    root, block = q.root, q.config['seed_block']
    n2_seeds = [seed_for(block, 'multi_object', 'T', k, round_index=2) for k in range(20)]
    n3_seeds = [seed_for(block, 'multi_object', 'T', k, round_index=3) for k in range(20)]

    folders, jobs = {}, []
    for pol_tag, pol_name in (('g1', 'G-merged-r1'), ('g2', 'G-merged-r2')):
        for n_obj, seeds in ((2, n2_seeds), (3, n3_seeds)):
            for s4a in (True, False):
                tag = f'{pol_tag}-n{n_obj}-{"shield4a-v5" if s4a else "geo-v5"}'
                f, js = v5_sharded_jobs(q, tag, pol_name, n_obj, seeds, shield_4a=s4a, shard=4)
                folders[tag] = f
                jobs.extend(js)

    q.run(jobs, 'stage4v5_paired_matrix_160_scenes')
    summary = {tag: tally_multi(f) for tag, f in folders.items()}
    # Also compute exact matched-12 slices (seeds 0..11) for apples-to-apples v2/v3 comparison
    matched12 = {}
    for tag, f in folders.items():
        n_obj = 2 if '-n2-' in tag else 3
        sub_seeds = n2_seeds[:12] if n_obj == 2 else n3_seeds[:12]
        rows = [json.loads((f / f'multi{n_obj}-{s}' / 'trial.json').read_text())
                for s in sub_seeds if (f / f'multi{n_obj}-{s}' / 'trial.json').exists()]
        matched12[tag] = dict(
            episodes=len(rows),
            all_success=sum(bool(r['all_success']) for r in rows),
            objects_succeeded=sum(int(r['objects_succeeded']) for r in rows),
            total_objects=sum(int(r['n_objects']) for r in rows),
            errors=sum(r['status'] == 'error' for r in rows),
            drift_over_10mm=sum(int(r.get('bystander_disturbances_over_10mm', 0)) for r in rows),
        )
    out = dict(
        phase='complete',
        full_20_scenes=summary,
        matched_12_scenes=matched12,
        note='v5 clean paired matrix: table-excluded Active-Trajectory 4A Shield + pure DP3+ authority + step-0 occlusion guard',
        updated_unix=time.time(),
    )
    atomic(root / 'reports' / 'stage4-v5.json', out)
    (root / 'state').write_text('stage4_v5_complete\n')
    print('STAGE4_V5_COMPLETE', json.dumps(out, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'stage4v5.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Stage 4 v5 already running')
    q = Queue(root, config)
    try:
        run_v5(q)
    except Halt as exc:
        q.stop_owned()
        atomic(root / 'stage4v5-error.json', dict(error=str(exc), unix=time.time()))
        (root / 'state').write_text('stage4_v5_halted\n')
        raise SystemExit(1)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'stage4v5-error.json', dict(type=type(exc).__name__, error=str(exc), unix=time.time()))
        (root / 'state').write_text('stage4_v5_error\n')
        raise


if __name__ == '__main__':
    main()
