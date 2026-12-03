"""Stage 4 Upgrade Supervisor (`pw-stage4-v3`):
  1. Immediately evaluate upgraded v3 multi-object controller + differential 4A shield on G-merged-r1
     (exact same 12 n2 & 12 n3 seeds as v2 for a clean apples-to-apples controller/shield ablation!).
  2. Collect 280 cluttered + arbitrary-table-pose DAgger episodes across all 7 shapes (40/shape,
     beta=0.35, ClutterTeacher with bystander-drift veto) using all idle GPUs in parallel!
  3. Warm-start fine-tune G-merged-r2 from G-merged-r1 (25,000 steps, lr=1.5e-4, mixing all original
     7-shape data + new cluttered DAgger data).
  4. Verify zero single-object regression on FORMAL20 + all 7 shapes dev16 + 3 held-out zero-shot shapes!
  5. Evaluate G-merged-r2 on full Stage 4 multi-object benchmark (n2 & n3, 12 matched + 8 fresh = 20
     scenes each!) comparing `geo-only` vs `shield4a-diff`, and write `reports/stage4-v3.json`!
"""
import argparse
import fcntl
import json
from pathlib import Path
import time
from pointworld_dp3.common import (
    CODEX_DEV16, FORMAL20, HELD_OUT, ORDER, TRAIN_SHAPES, atomic, seed_for,
)
from pointworld_dp3.pipeline import Halt, Queue, evaluate_many, report, tally, tally_multi


def clutter_jobs(q, policy_name, seeds_per_shape=40, shard=8):
    block = q.config['seed_block']
    jobs, folders = [], []
    policy_path = str(q.root / 'policies' / policy_name / 'best.pt')
    for s_idx, shape in enumerate(TRAIN_SHAPES):
        # Disjoint seed block 86200000+ for cluttered DAgger
        seeds = [block + 1200000 + s_idx * 1000 + k for k in range(seeds_per_shape)]
        for i in range(0, len(seeds), shard):
            sub = seeds[i:i + shard]
            folder = q.root / 'rollouts' / 'clutter-dagger-r1' / shape / str(i // shard)
            folder.mkdir(parents=True, exist_ok=True)
            folders.append(folder)
            jobs.append(dict(
                label=f'clutter/{shape}/{i // shard}',
                kind='gpu', exclusive=False,
                done=lambda folder=folder, count=len(sub): len(list(folder.glob('*/trial.json'))) == count,
                command=[
                    *q.base(), 'pointworld_dp3.clutter_dagger',
                    '--root', str(q.root), '--robotwin', q.config['robotwin'],
                    '--policy', policy_path, '--shape', shape,
                    '--seeds', *map(str, sub), '--beta', '0.35',
                    '--output', str(folder), '--max-new', '6',
                ],
            ))
    return jobs, folders


def multi_sharded_jobs(q, prefix, policy_name, n_objects, seeds, shield_4a=False, shard=4):
    """Run multi-object evaluation in parallel shards across idle GPUs!"""
    folder = q.root / 'rollouts' / 'multi-object-v3' / prefix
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
            label=f'multi3/{prefix}/{i // shard}',
            kind='gpu',
            exclusive=shield_4a,
            done=lambda folder=folder, sub=sub, n_objects=n_objects: all(
                (folder / f'multi{n_objects}-{s}' / 'trial.json').exists() for s in sub
            ),
            command=command,
        ))
    return folder, jobs


def run_stage4_upgrade(q):
    root, block = q.root, q.config['seed_block']
    # Same 12 matched seeds as v2 + 8 fresh seeds = 20 scenes per (n_objects)
    matched_n2 = [seed_for(block, 'multi_object', 'T', k, round_index=2) for k in range(12)]
    matched_n3 = [seed_for(block, 'multi_object', 'T', k, round_index=3) for k in range(12)]
    fresh_n2 = [seed_for(block, 'multi_object', 'T', k, round_index=2) for k in range(12, 20)]
    fresh_n3 = [seed_for(block, 'multi_object', 'T', k, round_index=3) for k in range(12, 20)]

    # 1. Matched v3 controller + differential 4A shield ablation on existing G-merged-r1
    #    (directly compares against v2's 4/12 n2-geo, 0/12 n2-4a, 0/12 n3-geo, 0/12 n3-4a!)
    ablation_folders, ablation_jobs = {}, []
    for n_obj, seeds in ((2, matched_n2), (3, matched_n3)):
        for s4a in (False, True):
            tag = f'g1-n{n_obj}-{"shield4a-diff" if s4a else "geo-only"}'
            f, js = multi_sharded_jobs(q, tag, 'G-merged-r1', n_obj, seeds, shield_4a=s4a, shard=4)
            ablation_folders[tag] = f
            ablation_jobs.extend(js)

    # 2. Collect 280 cluttered + arbitrary-table-pose DAgger episodes in parallel!
    c_jobs, c_folders = clutter_jobs(q, 'G-merged-r1', seeds_per_shape=40, shard=8)

    # Run controller ablation first (~10 min across 3 GPUs) so we see immediate v3 controller jump!
    q.require(ablation_jobs, 'stage4v3_ablation_G_merged_r1')
    ablation_summary = {tag: tally_multi(f) for tag, f in ablation_folders.items()}
    report(q, 'stage4-v3', dict(phase='ablation_r1_complete', g1_v3_ablation=ablation_summary))

    # Now collect 280 cluttered DAgger episodes across all 3 idle GPUs (~25 min)
    q.require(c_jobs, 'stage4v3_clutter_dagger_collect')
    q.require([q.merge_job('clutter-dagger-r1', c_folders, 4)], 'stage4v3_clutter_dagger_merge')

    # 3. Warm-start fine-tune G-merged-r2 from G-merged-r1 on ALL 7-shape data + cluttered DAgger
    base_data = sorted((root / 'data').glob('*.npz'))
    train_r2 = dict(
        label='train/G-merged-r2',
        kind='gpu', exclusive=True,
        done=lambda: (root / 'policies/G-merged-r2/state').exists()
        and (root / 'policies/G-merged-r2/state').read_text().strip() == 'complete',
        command=[
            *q.base(), 'pointworld_dp3.train',
            '--output', str(root / 'policies/G-merged-r2'),
            '--data', *map(str, base_data),
            '--init', str(root / 'policies/G-merged-r1/best.pt'),
            '--steps', '25000', '--lr', '1.5e-4',
            '--width', '320', '--depth', '5',
            '--device', q.config['train_device'],
            '--threads', str(q.config.get('train_threads', 4)),
        ],
    )
    q.require([train_r2], 'stage4v3_train_G_merged_r2')

    # 4. Single-object regression check for G-merged-r2 (all 7 shapes + FORMAL20 + 3 unseen zero-shot)
    ev_r2 = evaluate_many(q, [(s, 'G-merged-r2', s, False) for s in TRAIN_SHAPES], 'stage4v3_eval_G_merged_r2_single')
    formal_r2 = q.student('formal/G-merged-r2', 'T',
                          [dict(seed=s, scene='benchmark', hard=False) for s in FORMAL20], 'G-merged-r2', 4)
    zero_groups, zero_jobs = {}, []
    for s in HELD_OUT:
        rows = [dict(seed=seed_for(block, 'dev', s, k), scene='benchmark', hard=False) for k in range(12)]
        g = q.student(f'held-out/G-merged-r2', s, rows, 'G-merged-r2', 4)
        zero_groups[s] = g
        zero_jobs.extend(g.jobs)
    q.require(formal_r2.jobs + zero_jobs, 'stage4v3_eval_G_merged_r2_formal_and_zeroshot')
    single_summary = dict(
        per_shape={s: ev_r2[s]['benchmark']['successes'] for s in TRAIN_SHAPES},
        formal20_T=tally(formal_r2.folders),
        held_out_zero_shot={s: tally(g.folders) for s, g in zero_groups.items()},
    )
    report(q, 'stage4-v3', dict(
        phase='r2_single_eval_complete',
        g1_v3_ablation=ablation_summary,
        g2_single_object=single_summary,
    ))

    # 5. Final Multi-Object Sequential Pushing Benchmark on G-merged-r2 (20 n2 scenes + 20 n3 scenes!)
    final_folders, final_jobs = {}, []
    for n_obj, seeds in ((2, matched_n2 + fresh_n2), (3, matched_n3 + fresh_n3)):
        for s4a in (False, True):
            tag = f'g2-n{n_obj}-{"shield4a-diff" if s4a else "geo-only"}'
            f, js = multi_sharded_jobs(q, tag, 'G-merged-r2', n_obj, seeds, shield_4a=s4a, shard=4)
            final_folders[tag] = f
            final_jobs.extend(js)
    q.require(final_jobs, 'stage4v3_final_multi_object_G_merged_r2')
    final_summary = {tag: tally_multi(f) for tag, f in final_folders.items()}
    report(q, 'stage4-v3', dict(
        phase='complete',
        g1_v3_ablation=ablation_summary,
        g2_single_object=single_summary,
        g2_v3_multi_object=final_summary,
        note='Upgraded v3 multi-object controller (safe low descent + path-clearing scheduler + swept collision + micro-recovery + differential 4A shield) + cluttered DAgger G-merged-r2',
    ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'stage4v3.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)
    try:
        run_stage4_upgrade(q)
        q.state('stage4_v3_complete')
    except Halt as halt:
        q.stop_owned()
        q.state(str(halt))
        print('HALT', halt, flush=True)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'stage4v3-error.json', dict(type=type(exc).__name__, error=str(exc), time=time.time()))
        q.state('stage4_v3_error_inspect_logs')
        raise


if __name__ == '__main__':
    main()
