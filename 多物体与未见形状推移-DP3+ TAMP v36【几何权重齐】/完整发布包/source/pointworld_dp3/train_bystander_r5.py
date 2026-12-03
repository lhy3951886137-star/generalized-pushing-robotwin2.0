"""Resumable Phase 3b collection, two 40-state policies, and unified_v27 evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, ORDER, PROTECTED, TRAIN_SHAPES, atomic, file_sha256
from pointworld_dp3.train_multi_edge_r4 import EDGE_GENERAL, EDGE_TRIANGLE, checkpoint_metadata, prepare

RUN = 'bystander-r5'
CONTROLLER = 'unified_v27'
MODEL_A, MODEL_B = 'G-bystander-r5a', 'G-bystander-r5b'
MODELS = {
    MODEL_A: ('G-multi-edge-r4a', '7e-5', '1.65', '1.40', '2.20', '0.35', '18101'),
    MODEL_B: ('G-multi-edge-r4b', '8e-5', '1.75', '1.60', '2.80', '0.40', '18102'),
}
BYSTANDER = (MODEL_A, MODEL_B, 'G-multi-edge-r4a', 'G-fullrand-clean-r2', 'G-merged-r1', 'G-v4-r1')
EVAL_COHORTS = {'eval_normal': 'normal', 'eval_random_dev': 'random_probe'}


def training_plan():
    return {shape: [dict(seed=start + i * 1000 + k, n_objects=n,
                         mode='near_edge' if k % 2 else 'regular')
                    for n, start in ((2, 89400000), (3, 89500000)) for k in range(40)]
            for i, shape in enumerate(TRAIN_SHAPES)}


def archived_manifest():
    return json.loads((Path(__file__).resolve().parents[2] / 'reports' /
                       'unrestricted-two-object-seeds.json').read_text())


def forbidden_seed(seed):
    return (seed in PROTECTED or seed in CODEX_DEV16 or 88100000 <= seed <= 88899999
            or 89100000 <= seed <= 89299999)


def audit_training_seeds(plan, drawn=None):
    from pointworld_dp3.bystander_collect import validate_episode
    reserved = set(PROTECTED) | set(CODEX_DEV16)
    for manifest in (archived_manifest(), drawn):
        if manifest is not None:
            reserved.update(manifest['development'])
            reserved.update(manifest['validation'])
    pairs = {}
    if set(plan) != set(TRAIN_SHAPES):
        raise ValueError('Phase 3b must contain exactly the seven training shapes')
    for shape, episodes in plan.items():
        if len(episodes) != 80 or sum(e['n_objects'] == 2 for e in episodes) != 40:
            raise ValueError('Expected 40 two-object and 40 three-object episodes per shape')
        for episode in episodes:
            validate_episode(shape, episode)
            seed = episode['seed']
            if seed in pairs or seed in reserved or forbidden_seed(seed):
                raise ValueError(f'Duplicate or reserved training seed: {seed}')
            pairs[seed] = ORDER.index(shape)
    if len(pairs) != 560:
        raise ValueError('Expected exactly 560 fresh Phase 3b episodes')
    return pairs, reserved


def audit_datasets(paths, reserved, clean_replay=False):
    audited = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if 'seed' not in data:
                raise ValueError(f'Missing seed field: {path}')
            seeds = set(map(int, data['seed'].flat))
            if seeds & set(reserved):
                raise ValueError(f'Reserved seeds in {path}: {sorted(seeds & set(reserved))}')
            if clean_replay and any(forbidden_seed(s) for s in seeds):
                raise ValueError(f'Protected or prior evaluation seeds in replay: {path}')
            if clean_replay and ('shape' not in data or not set(map(int, data['shape'].flat)) <= set(range(7))):
                raise ValueError(f'Held-out or unknown shapes in replay: {path}')
        audited.append(str(path))
    return audited


def resolve_policy_paths(base, phase2, output, specs):
    return tuple((output if name in MODELS else phase2 if name.startswith('G-multi-edge-r4') else base)
                 / 'policies' / name / 'best.pt' for name in specs)


def train_job(q, name, replay, warm_start, data_sha256):
    _, lr, endgame, edge, bystander, endpoint, seed = MODELS[name]
    folder = q.root / 'policies' / name
    expected = dict(steps=20000, shapes=list(TRAIN_SHAPES), state_dim=40,
                    learning_rate=float(lr), weight_decay=3e-4, endgame_weight=float(endgame),
                    edge_weight=float(edge), bystander_weight=float(bystander), endpoint_weight=float(endpoint),
                    width=320, depth=5, cloud_points=128, tip_knn=32, solver='heun', logit_normal=True,
                    sym_aug=True, cloud_noise=.0015, seed=int(seed), initialized_from=file_sha256(warm_start))

    def trained():
        if not all((folder / f).is_file() for f in ('state', 'best.pt', 'best.json', 'recipe.json')):
            return False
        if (folder / 'state').read_text().strip() != 'complete':
            return False
        saved = json.loads((folder / 'recipe.json').read_text())
        if saved['data_sha256'] != data_sha256 or any(saved['recipe'].get(k) != v for k, v in expected.items()):
            raise ValueError(f'Completed Phase 3b training recipe changed: {folder}')
        return True

    return dict(label=f'train/{name}', kind='gpu', exclusive=True, done=trained,
                command=[*q.base(), 'pointworld_dp3.train', '--output', str(folder), '--data', *map(str, replay),
                         '--shapes', *TRAIN_SHAPES, '--init', str(warm_start), '--state-dim', '40',
                         '--steps', '20000', '--lr', lr, '--endgame-weight', endgame, '--edge-weight', edge,
                         '--bystander-weight', bystander, '--endpoint-weight', endpoint, '--width', '320',
                         '--depth', '5', '--cloud-points', '128', '--tip-knn', '32', '--solver', 'heun',
                         '--logit-normal', '--sym-aug', '--cloud-noise', '0.0015', '--weight-decay', '3e-4',
                         '--device', 'cuda', '--threads', '4', '--seed', seed])


def collection_jobs(q, plan):
    folders, jobs = [], []
    for shape, episodes in plan.items():
        for index in range(0, len(episodes), 5):
            folder = q.root / 'rollouts' / RUN / shape / str(index // 5)
            spec = dict(shape=shape, episodes=episodes[index:index + 5])
            spec_path = folder / 'spec.json'
            if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
                raise ValueError(f'Changed collection specification: {spec_path}')
            atomic(spec_path, spec)
            trials = [folder / f'{shape}-{e["seed"]}' / 'trial.json' for e in spec['episodes']]

            def done(trials=trials, spec=spec):
                if not all(t.is_file() for t in trials):
                    return False
                for path, episode in zip(trials, spec['episodes']):
                    row = json.loads(path.read_text())
                    if (row.get('shape') != spec['shape'] or row.get('actor') != 'teacher'
                            or row.get('state_dim') != 40 or row.get('max_replans') != 38
                            or any(row.get(k) != v for k, v in episode.items())):
                        raise ValueError(f'Unexpected Phase 3b trial: {path}')
                    if row.get('success') is True and not path.with_name('samples.npz').is_file():
                        raise ValueError(f'Successful trial has no samples: {path}')
                return True

            folders.append(folder)
            jobs.append(dict(label=f'collect/{RUN}/{shape}/{index // 5}', kind='gpu', exclusive=False,
                             done=done, command=[*q.base(), 'pointworld_dp3.bystander_collect', '--root', str(q.root),
                                                '--robotwin', q.config['robotwin'], '--spec', str(spec_path),
                                                '--output', str(folder), '--max-new', '5']))
    return folders, jobs


def collect_and_train(q, base, phase2, drawn):
    from pointworld_dp3.final_fullrand_pipeline import base_clean_datasets
    from pointworld_dp3.pipeline import tally
    plan = training_plan()
    pairs, reserved = audit_training_seeds(plan, drawn)
    replay = base_clean_datasets(base) + [base / 'data' / name for name in (
        'fullrand-clean-successonly.npz', 'fullrand-clean-r2-successonly.npz',
        'triangle-fullrand-r3-successful.npz',
    )] + [phase2 / 'data' / 'wide-edge-r4-successonly.npz']
    warm = {name: phase2 / 'policies' / recipe[0] / 'best.pt' for name, recipe in MODELS.items()}
    weights = checkpoint_metadata(warm)
    datasets = audit_datasets([*sorted((base / 'data').glob('*.npz')),
                               *sorted((phase2 / 'data').glob('*.npz'))], pairs)
    # Phase 2 collection seeds are allowed in its clean replay; they remain forbidden for new collection.
    for path in replay:
        with np.load(path, allow_pickle=False) as data:
            seeds = set(map(int, data['seed'].flat))
            if seeds & reserved or any(88100000 <= s <= 88899999 for s in seeds):
                raise ValueError(f'Evaluation seeds in clean replay: {path}')
            if not set(map(int, data['shape'].flat)) <= set(range(7)):
                raise ValueError(f'Held-out shapes in replay: {path}')
    report_path = q.root / 'reports' / 'train-bystander-r5.json'
    identity = dict(plan=plan, warm_starts=weights, replay_sha256={str(p): file_sha256(p) for p in replay})
    if report_path.exists() and json.loads(report_path.read_text()).get('identity') != identity:
        raise ValueError('Phase 3b resume inputs changed')
    report = dict(phase='collecting', identity=identity, episodes_planned=560, audited_datasets=datasets)
    atomic(report_path, report)
    prepare(q)
    folders, jobs = collection_jobs(q, plan)
    q.require(jobs, 'phase3b_collect_560')
    for job in jobs:
        if not job['done']():
            raise ValueError('Incomplete collection')
    merged = q.root / 'data' / f'{RUN}-successonly.npz'
    meta_path = merged.with_suffix('.json')

    def merged_ok():
        if not merged.is_file() or not meta_path.is_file():
            return False
        meta = json.loads(meta_path.read_text())
        return (meta.get('success_only') is True and meta.get('source') == 2 and meta.get('episodes_seen') == 560
                and meta.get('kept_successful_episodes') == meta.get('episodes')
                and meta.get('sha256') == file_sha256(merged))

    q.require([dict(label=f'merge/{RUN}', kind='cpu', exclusive=False, done=merged_ok,
                    command=[*q.base(), 'pointworld_dp3.dataset', 'merge', '--success-only', '--source', '2',
                             '--folders', *map(str, folders), '--output', str(merged)])], 'phase3b_merge')
    with np.load(merged, allow_pickle=False) as data:
        observed = set(zip(map(int, data['seed'].flat), map(int, data['shape'].flat)))
        if not observed or not observed <= pairs.items() or data['state'].shape[1] != 40:
            raise ValueError('Phase 3b merge failed seed, shape, or state-width audit')
    replay.append(merged)
    fingerprint = hashlib.sha256(json.dumps([[file_sha256(p) for p in replay], list(TRAIN_SHAPES)]).encode()).hexdigest()
    report.update(phase='training', collection=tally(folders), data_sha256=fingerprint, replay=list(map(str, replay)))
    atomic(report_path, report)
    q.require([train_job(q, name, replay, warm[name], fingerprint) for name in MODELS], 'phase3b_train_r5a_r5b')
    if checkpoint_metadata(warm) != weights:
        raise ValueError('Warm-start checkpoints changed during Phase 3b')
    report.update(phase='complete', training_best={
        name: json.loads((q.root / 'policies' / name / 'best.json').read_text()) for name in MODELS})
    atomic(report_path, report)


def evaluate(q, base, phase2, stage, drawn, manifest_sha256):
    from pointworld_dp3.eval_multi_phase1 import UNRESTRICTED_DISTRIBUTION, make_phase1_plan
    from pointworld_dp3.evaluate_push_t_suite import GENERAL, collect, multi_jobs
    root = q.root
    plan = make_phase1_plan(q.config['seed_block'], EVAL_COHORTS[stage], drawn)
    specs = dict(policy=GENERAL, edge_policy=EDGE_GENERAL, triangle_policy=EDGE_TRIANGLE, bystander_policy=BYSTANDER)
    paths = {key: resolve_policy_paths(base, phase2, root, names) for key, names in specs.items()}
    checkpoints = {name: p for key, names in specs.items() for name, p in zip(names, paths[key])}
    checkpoints.update({'base-4a': Path(q.config['checkpoint_4a']), 'delta-4a': Path(q.config['delta_4a'])})
    weights = checkpoint_metadata(checkpoints)
    expected_sha = {key + '_sha256': '+'.join(file_sha256(p) for p in value) for key, value in paths.items()}
    seeds = {s for case in plan.values() for s in case['seeds']}
    sealed = set(archived_manifest()['validation']) | set((drawn or {}).get('validation', []))
    if seeds & (set(PROTECTED) | set(CODEX_DEV16) | sealed):
        raise ValueError('Evaluation overlaps protected or sealed seeds')
    audited = audit_datasets([p for directory in (base, phase2, root)
                              for p in sorted((directory / 'data').glob('*.npz'))], seeds)
    for case in plan.values():
        case.update(specs, controller=CONTROLLER)
    run_key = hashlib.sha256(json.dumps([plan, weights], sort_keys=True).encode()).hexdigest()[:16]
    prepare(q)
    folders, jobs = {}, []
    for tag, case in plan.items():
        folders[tag], group = multi_jobs(q, f'phase3b/{stage}/{run_key}/{tag}', case, shard=3)
        for job in group:
            command = job['command']
            command[command.index('--policy') + 1] = ','.join(map(str, paths['policy']))
            command.extend(('--controller-preset', CONTROLLER))
            for key in ('edge_policy', 'triangle_policy', 'bystander_policy'):
                command.extend(('--' + key.replace('_', '-'), ','.join(map(str, paths[key]))))
            if case.get('unrestricted_layout'):
                command.append('--unrestricted-layout')
        jobs.extend(group)
    q.require(jobs, f'phase3b_{stage}')
    if checkpoint_metadata(checkpoints) != weights:
        raise ValueError('Evaluation checkpoints changed')
    results, trials = {}, {}
    for tag, case in plan.items():
        results[tag] = collect(folders[tag], case)
        rows = [json.loads((folders[tag][0] / f'multi{case["n_objects"]}-{s}' / 'trial.json').read_text())
                for s in case['seeds']]
        for row in rows:
            if row.get('controller_version') != CONTROLLER or any(row.get(k) != v for k, v in expected_sha.items()):
                raise ValueError(f'Mismatched Phase 3b controller or checkpoints: {tag}')
            if case.get('unrestricted_layout') and row.get('layout_distribution') != UNRESTRICTED_DISTRIBUTION:
                raise ValueError(f'Mismatched unrestricted distribution: {tag}')
        trials[tag] = rows
    for tag, result in results.items():
        if tag.endswith('-4a') and tag[:-3] + '-geo' in results:
            if result['layouts'] != results[tag[:-3] + '-geo']['layouts']:
                raise ValueError(f'Unmatched evaluation layouts: {tag}')
    atomic(root / 'reports' / f'phase3b-{stage}.json', dict(
        phase='complete', stage=stage, controller=CONTROLLER, plan=plan, results=results, trials=trials,
        weights=weights, audited_datasets=audited, seed_manifest_sha256=manifest_sha256,
    ))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'phase2', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', choices=('collect_and_train', *EVAL_COHORTS, 'all'), default='collect_and_train')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.base.resolve(), args.phase2.resolve()):
        parser.error('--output must be a separate Phase 3b workspace')
    if args.stage in ('eval_random_dev', 'all') and args.manifest is None:
        parser.error('--manifest is required for random development evaluation')
    return args


def main():
    args = parse_args()
    import fcntl
    from pointworld_dp3.eval_multi_phase1 import development_seeds
    from pointworld_dp3.pipeline import Queue
    base, phase2, output = args.base.resolve(), args.phase2.resolve(), args.output.resolve()
    drawn, manifest_sha256 = None, None
    if args.manifest is not None:
        raw = args.manifest.read_bytes()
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
    with (output / 'phase3b.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(output, config)  # Queue enforces Catlab effective_max_gpus, including exclusive training jobs.
        try:
            if args.stage in ('collect_and_train', 'all'):
                collect_and_train(q, base, phase2, drawn)
            for stage in EVAL_COHORTS:
                if args.stage in (stage, 'all'):
                    evaluate(q, base, phase2, stage, drawn, manifest_sha256)
        except BaseException:
            q.stop_owned()
            raise


if __name__ == '__main__':
    main()
