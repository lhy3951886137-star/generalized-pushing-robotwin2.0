"""Collect wide-edge teacher data, fine-tune two policies, and evaluate unified controllers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, ORDER, PROTECTED, TRAIN_SHAPES, atomic, file_sha256


RUN = 'wide-edge-r4'
CONTROLLER = 'unified_v26'
PHASE1_SEED_RANGE = range(88100000, 88900000)
COLLECTION = {
    'wide_edge_random': (89100000, 50, 40),
    'wide_edge_endgame': (89200000, 40, 24),
}
MODEL_A, MODEL_B = 'G-multi-edge-r4a', 'G-multi-edge-r4b'
MODELS = {
    MODEL_A: ('G-fullrand-clean-r2', '7e-5', '1.70', '1.45', '0.35', '17101'),
    MODEL_B: ('G-fullrand-clean', '8e-5', '1.80', '1.85', '0.40', '17102'),
}
EDGE_GENERAL = (MODEL_A, MODEL_B, 'G-fullrand-clean-r2', 'G-merged-r1', 'G-v4-r0', 'G-v4-r1')
EDGE_TRIANGLE = ('G-triangle-fullrand-r3', MODEL_A, 'G-merged-r1', 'G-v3-r0',
                 'G-triangle-fullrand-r3', 'G-v4-r1')
EVAL_COHORTS = {'eval_normal': 'normal', 'eval_random_dev': 'random_probe'}


def training_plan():
    return {
        scene: {
            shape: dict(seeds=list(range(start + ORDER.index(shape) * 1000,
                                         start + ORDER.index(shape) * 1000 + count)),
                        max_replans=replans)
            for shape in TRAIN_SHAPES
        }
        for scene, (start, count, replans) in COLLECTION.items()
    }


def audit_dataset_seeds(paths, reserved, replay=()):
    audited = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if 'seed' not in data:
                if path in replay:
                    raise ValueError(f'Missing seed field in replay dataset: {path}')
                continue
            seeds = set(map(int, data['seed'].flat))
            overlap = seeds & reserved
            if overlap:
                raise ValueError(f'Reserved seeds in {path}: {sorted(overlap)}')
            if path in replay and any(seed in PHASE1_SEED_RANGE for seed in seeds):
                raise ValueError(f'Phase 1 evaluation seeds in replay dataset: {path}')
            audited.append(str(path))
    return audited


def audit_training_seeds(plan, drawn=None):
    seed_shapes = {seed: ORDER.index(shape) for cases in plan.values() for shape, case in cases.items()
                   for seed in case['seeds']}
    reserved = PROTECTED | set(CODEX_DEV16)
    if drawn is not None:
        reserved |= set(drawn['development']) | set(drawn['validation'])
    requested = sum(len(case['seeds']) for cases in plan.values() for case in cases.values())
    if (requested != len(seed_shapes) or len(seed_shapes) != 630
            or any(set(cases) != set(TRAIN_SHAPES) for cases in plan.values())
            or seed_shapes.keys() & reserved or any(seed in PHASE1_SEED_RANGE for seed in seed_shapes)):
        raise ValueError('Phase 2 seed allocation failed its count, shape, or isolation audit')
    return seed_shapes, reserved


def resolve_policy_paths(base, output, specs):
    """Resolve checkpoint names in ensemble order, including repeated members."""
    return tuple((output if name in MODELS else base) / 'policies' / name / 'best.pt' for name in specs)


def prepare(q):
    job = q.prepare_job()
    if not job['done']():
        q.require([job], 'phase2_prepare_meshes')


def train_job(q, name, replay, warm_start, data_sha256):
    _, lr, endgame, edge, endpoint, seed = MODELS[name]
    folder = q.root / 'policies' / name
    expected = dict(steps=20000, shapes=list(TRAIN_SHAPES), learning_rate=float(lr), weight_decay=3e-4,
                    endgame_weight=float(endgame), edge_weight=float(edge), endpoint_weight=float(endpoint),
                    width=320, depth=5, cloud_points=128, tip_knn=32, solver='heun', logit_normal=True,
                    sym_aug=True, cloud_noise=.0015, seed=int(seed), initialized_from=file_sha256(warm_start))

    def trained():
        state = folder / 'state'
        if not (state.is_file() and state.read_text().strip() == 'complete'
                and (folder / 'best.pt').is_file() and (folder / 'best.json').is_file()):
            return False
        saved = json.loads((folder / 'recipe.json').read_text())
        if saved['data_sha256'] != data_sha256 or any(saved['recipe'].get(k) != v for k, v in expected.items()):
            raise ValueError(f'{folder}: completed training used different replay data or recipe')
        return True

    return dict(
        label=f'train/{name}', kind='gpu', exclusive=True, done=trained,
        command=[*q.base(), 'pointworld_dp3.train', '--output', str(folder), '--data', *map(str, replay),
                 '--shapes', *TRAIN_SHAPES, '--init', str(warm_start), '--steps', '20000', '--lr', lr,
                 '--endgame-weight', endgame, '--edge-weight', edge, '--endpoint-weight', endpoint,
                 '--width', '320', '--depth', '5', '--cloud-points', '128', '--tip-knn', '32',
                 '--solver', 'heun', '--logit-normal', '--sym-aug', '--cloud-noise', '0.0015',
                 '--weight-decay', '3e-4', '--device', 'cuda', '--threads', '4', '--seed', seed],
    )


def collect_and_train(q, base, drawn):
    from pointworld_dp3.final_fullrand_pipeline import base_clean_datasets
    from pointworld_dp3.pipeline import tally

    root = q.root
    path = root / 'reports' / 'train-multi-edge-r4.json'
    if any(not (root / 'policies' / name).resolve().is_relative_to(root) for name in MODELS):
        raise ValueError('Phase 2 policy directories must be inside the output workspace')
    plan = training_plan()
    seed_shapes, reserved = audit_training_seeds(plan, drawn)
    replay = base_clean_datasets(base) + [base / 'data' / name for name in (
        'fullrand-clean-successonly.npz', 'fullrand-clean-r2-successonly.npz',
        'triangle-fullrand-r3-successful.npz',
    )]
    warm_starts = {name: base / 'policies' / recipe[0] / 'best.pt' for name, recipe in MODELS.items()}
    for file in [*replay, *warm_starts.values()]:
        if not file.is_file():
            raise FileNotFoundError(file)
    datasets = audit_dataset_seeds(sorted((base / 'data').glob('*.npz')), seed_shapes.keys())
    audit_dataset_seeds(replay, reserved, replay=replay)

    report = dict(phase='collecting', base=str(base), training_seeds=plan, episodes_planned=len(seed_shapes),
                  audited_datasets=datasets, warm_starts={name: str(path) for name, path in warm_starts.items()})
    atomic(path, report)
    prepare(q)
    scene_folders, jobs = {}, []
    for scene, cases in plan.items():
        scene_folders[scene] = []
        for shape, case in cases.items():
            group = q.rollouts(
                f'{RUN}/{scene}', shape, [dict(seed=seed, scene=scene, hard=False) for seed in case['seeds']],
                shard=5, actor='teacher', label=True, beta=0.0, use_subgoal=True,
                max_replans=case['max_replans'], teacher_memory='persistent', seed_block=q.config['seed_block'],
            )
            scene_folders[scene].extend(group.folders)
            jobs.extend(group.jobs)
    q.require(jobs, 'phase2_collect_630')
    folders = [folder for group in scene_folders.values() for folder in group]
    for folder in folders:
        spec = json.loads((folder / 'spec.json').read_text())
        for episode in spec['episodes']:
            trial = folder / f'{spec["shape"]}-{episode["seed"]}' / 'trial.json'
            row = json.loads(trial.read_text())
            if ((row['seed'], row['shape'], row['scene']) != (episode['seed'], spec['shape'], episode['scene'])
                    or row['actor'] != 'teacher' or row['label'] is not True or row['beta'] != 0.0
                    or row['use_subgoal'] is not True or row['max_replans'] != spec['max_replans']
                    or row['teacher_memory'] != 'persistent'):
                raise ValueError(f'Unexpected Phase 2 teacher trial: {trial}')
    report.update(phase='merging', collection={scene: tally(folders) for scene, folders in scene_folders.items()})
    atomic(path, report)

    merged = root / 'data' / f'{RUN}-successonly.npz'
    meta_path = merged.with_suffix('.json')

    def merged_ok():
        if not merged.is_file() or not meta_path.is_file():
            return False
        meta = json.loads(meta_path.read_text())
        return (meta.get('success_only') is True and meta.get('source') == 2
                and meta.get('episodes_seen') == len(seed_shapes)
                and meta.get('kept_successful_episodes') == meta.get('episodes')
                and meta.get('sha256') == file_sha256(merged))

    q.require([dict(label=f'merge/{RUN}', kind='cpu', exclusive=False, done=merged_ok,
                    command=[*q.base(), 'pointworld_dp3.dataset', 'merge', '--success-only', '--folders',
                             *map(str, folders), '--output', str(merged), '--source', '2'])], 'phase2_merge')
    with np.load(merged, allow_pickle=False) as data:
        seed_shape_pairs = set(zip(map(int, data['seed'].flat), map(int, data['shape'].flat)))
        if not seed_shape_pairs or not seed_shape_pairs.issubset(seed_shapes.items()):
            raise ValueError('Merged Phase 2 data failed its seed and shape audit')

    replay.append(merged)
    data_sha256 = hashlib.sha256(json.dumps([[file_sha256(p) for p in replay], TRAIN_SHAPES]).encode()).hexdigest()
    report.update(phase='training', expansion=json.loads(meta_path.read_text()), data_sha256=data_sha256,
                  replay=list(map(str, replay)))
    atomic(path, report)
    q.require([train_job(q, name, replay, warm_starts[name], data_sha256) for name in MODELS], 'phase2_train_r4a_r4b')
    report.update(phase='complete', training_best={
        name: json.loads((root / 'policies' / name / 'best.json').read_text()) for name in MODELS
    })
    atomic(path, report)


def checkpoint_metadata(checkpoints):
    return {name: dict(path=str(path), sha256=file_sha256(path), bytes=path.stat().st_size)
            for name, path in checkpoints.items()}


def evaluate(q, base, stage, policy_mode, drawn, manifest_sha256, controller=CONTROLLER):
    from pointworld_dp3.eval_multi_phase1 import UNRESTRICTED_DISTRIBUTION, make_phase1_plan
    from pointworld_dp3.evaluate_push_t_suite import GENERAL, TRIANGLE, collect, multi_jobs

    root = q.root
    cohort = EVAL_COHORTS[stage]
    plan = make_phase1_plan(q.config['seed_block'], cohort, drawn)
    general, triangle = (EDGE_GENERAL, EDGE_TRIANGLE) if policy_mode == 'edge' else (GENERAL, TRIANGLE)
    if policy_mode == 'routed':
        triangle = EDGE_TRIANGLE
    for case in plan.values():
        case.update(policy=general, triangle_policy=triangle, controller=controller)
        if policy_mode == 'routed':
            case['edge_policy'] = EDGE_GENERAL
    seeds = {seed for case in plan.values() for seed in case['seeds']}
    reserved = PROTECTED | set(CODEX_DEV16) | (set(drawn['validation']) if drawn is not None else set())
    if seeds & reserved:
        raise ValueError('Phase 2 evaluation overlaps a protected or sealed validation cohort')
    datasets = audit_dataset_seeds(sorted((base / 'data').glob('*.npz')) + sorted((root / 'data').glob('*.npz')), seeds)
    if not datasets:
        raise ValueError('No training dataset seed fields were audited')

    general_paths = resolve_policy_paths(base, root, general)
    triangle_paths = resolve_policy_paths(base, root, triangle)
    edge_paths = resolve_policy_paths(base, root, EDGE_GENERAL) if policy_mode == 'routed' else ()
    checkpoints = dict(zip((*general, *triangle), (*general_paths, *triangle_paths)))
    if policy_mode == 'routed':
        checkpoints.update(zip(EDGE_GENERAL, edge_paths))
    checkpoints.update({'base-4a': Path(q.config['checkpoint_4a']), 'delta-4a': Path(q.config['delta_4a'])})
    weights = checkpoint_metadata(checkpoints)
    general_sha = '+'.join(weights[name]['sha256'] for name in general)
    triangle_sha = '+'.join(weights[name]['sha256'] for name in triangle)
    edge_sha = '+'.join(weights[name]['sha256'] for name in EDGE_GENERAL) if policy_mode == 'routed' else None
    run_key = hashlib.sha256(json.dumps([plan, weights], sort_keys=True).encode()).hexdigest()[:16]
    prefix = f'phase2/{stage}/{policy_mode}/{run_key}'
    prepare(q)

    folders, jobs = {}, []
    for tag, case in plan.items():
        folders[tag], group = multi_jobs(q, f'{prefix}/{tag}', case, shard=3)
        for job in group:
            command = job['command']
            command[command.index('--policy') + 1] = ','.join(map(str, general_paths))
            command.extend(('--controller-preset', controller, '--triangle-policy', ','.join(map(str, triangle_paths))))
            if policy_mode == 'routed':
                command.extend(('--edge-policy', ','.join(map(str, edge_paths))))
            if case.get('unrestricted_layout'):
                command.append('--unrestricted-layout')
        jobs.extend(group)
    q.require(jobs, f'phase2_{stage}_{policy_mode}')
    if checkpoint_metadata(checkpoints) != weights:
        raise ValueError('A Phase 2 evaluation checkpoint changed during the run')

    results, trials = {}, {}
    for tag, case in plan.items():
        results[tag] = collect(folders[tag], case)
        rows = [json.loads((folders[tag][0] / f'multi{case["n_objects"]}-{seed}' / 'trial.json').read_text())
                for seed in case['seeds']]
        distribution = UNRESTRICTED_DISTRIBUTION if case.get('unrestricted_layout') else None
        if any((row['controller_version'], row['policy_sha256'], row.get('triangle_policy_sha256'),
                row.get('layout_distribution')) != (controller, general_sha, triangle_sha, distribution)
               for row in rows):
            raise ValueError(f'Mismatched controller, checkpoint, or layout distribution in {tag}')
        if policy_mode == 'routed' and any(row.get('edge_policy_sha256') != edge_sha for row in rows):
            raise ValueError(f'Mismatched edge checkpoint in {tag}')
        trials[tag] = rows
    for tag, result in results.items():
        if tag.endswith('-4a'):
            geo = results.get(tag.removesuffix('-4a') + '-geo')
            if geo is not None and result['layouts'] != geo['layouts']:
                raise ValueError(f'Unmatched comparison: {tag}')

    report = dict(phase='complete', stage=stage, cohort=cohort, policy_mode=policy_mode, controller=controller, plan=plan,
                  results=results, trials=trials, weights=weights, audited_datasets=datasets, rollout_prefix=prefix)
    if cohort == 'random_probe':
        report['seed_manifest_sha256'] = manifest_sha256
    atomic(root / 'reports' / f'phase2-{stage}-{policy_mode}.json', report)
    for tag, result in results.items():
        print(f'{tag} {result["successes"]}/{result["episodes"]} ({result["rate"]:.1%}), '
              f'errors={result["errors"]}, mean replans={result["mean_replans"]:.1f}', flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('collect_and_train', *EVAL_COHORTS, 'all'), default='collect_and_train')
    parser.add_argument('--controller', choices=('unified_v25', 'unified_v26'), default=CONTROLLER)
    parser.add_argument('--policy-mode', choices=('edge', 'baseline', 'routed'), default='edge')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args(argv)
    if args.stage in ('eval_random_dev', 'all') and args.manifest is None:
        parser.error(f'--stage {args.stage} requires --manifest')
    base, output = args.base.resolve(), args.output.resolve()
    if base == output:
        parser.error('--output must be a separate Phase 2 workspace')
    return args


def main():
    args = parse_args()
    base, output = args.base.resolve(), args.output.resolve()

    import fcntl
    from pointworld_dp3.eval_multi_phase1 import development_seeds
    from pointworld_dp3.pipeline import Queue

    drawn, manifest_sha256 = None, None
    manifest = args.manifest
    if manifest is None:
        archived = base / 'reports' / 'unrestricted-two-object-seeds.json'
        if archived.is_file():
            manifest = archived
    if manifest is not None:
        raw = manifest.read_bytes()
        drawn = json.loads(raw)
        development_seeds(drawn)
        manifest_sha256 = hashlib.sha256(raw).hexdigest()
    config = json.loads((base / 'host.json').read_text())
    source = str(Path(__file__).resolve().parents[1])
    config.update(pythonpath=[source, *(p for p in config['pythonpath'] if p != source)],
                  workers_per_gpu=4, max_workers=32)
    config.setdefault('checkpoint_4a', str(Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'))
    config.setdefault('delta_4a', str(Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'))

    output.mkdir(parents=True, exist_ok=True)
    with (output / 'phase2.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(output, config)
        try:
            if args.stage in ('collect_and_train', 'all'):
                collect_and_train(q, base, drawn)
            for stage in EVAL_COHORTS:
                if args.stage in (stage, 'all'):
                    evaluate(q, base, stage, args.policy_mode, drawn, manifest_sha256, controller=args.controller)
        except BaseException:
            q.stop_owned()
            raise


if __name__ == '__main__':
    main()
