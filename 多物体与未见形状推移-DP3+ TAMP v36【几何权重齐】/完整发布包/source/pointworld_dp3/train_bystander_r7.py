"""Resumable Phase 10 crowded collection, r7 training and sealed evaluation.

Queue owns GPU allocation, exclusive training and the Catlab daytime cap.
The all stage stops after development; blind evaluation is always explicit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, ORDER, PROTECTED, TRAIN_SHAPES, atomic, file_sha256
from pointworld_dp3.evaluate_push_t_suite import GENERAL
from pointworld_dp3.train_bystander_r5 import archived_manifest
from pointworld_dp3.train_bystander_r6 import (
    INDEPENDENT_SEEDS, MANIFEST_SHA256, audit_datasets, make_blind_plan,
    read_manifest, require_dev_gates as _require_dev_gates, reserved_seeds,
)
from pointworld_dp3.train_multi_edge_r4 import EDGE_GENERAL, EDGE_TRIANGLE, checkpoint_metadata, prepare

CONTROLLER = 'unified_v34'
RUN = 'bystander-r7'
BYSTANDER_R7 = ('G-bystander-r7a', 'G-bystander-r7b', 'G-bystander-r6a', 'G-bystander-r6b',
                'G-multi-edge-r4a', 'G-v3-r0')
SPECS = dict(policy=GENERAL, edge_policy=EDGE_GENERAL, triangle_policy=EDGE_TRIANGLE, bystander_policy=BYSTANDER_R7)
MODELS = {
    'G-bystander-r7a': dict(warm='G-bystander-r6a', steps=14000, lr='3e-5', endgame='1.65', edge='1.40',
                          bystander='4.5', endpoint='0.35', seed=20101),
    'G-bystander-r7b': dict(warm='G-bystander-r6b', steps=16000, lr='2.5e-5', endgame='1.70', edge='1.50',
                          bystander='6.0', endpoint='0.40', seed=20102),
}
EVAL_COHORTS = dict(eval_normal='normal', eval_random_dev='random_probe')
STAGES = ('collect', 'train', *EVAL_COHORTS, 'eval_final_blind', 'eval_single_regression', 'all')


def replay_datasets(base, phase2, phase3b, output):
    from pointworld_dp3.final_fullrand_pipeline import base_clean_datasets
    return base_clean_datasets(base) + [base / 'data' / name for name in (
        'fullrand-clean-successonly.npz', 'fullrand-clean-r2-successonly.npz',
        'triangle-fullrand-r3-successful.npz',
    )] + [phase2 / 'data' / 'wide-edge-r4-successonly.npz', phase3b / 'datasets' / 'bystander-r5-successonly.npz',
          output / 'datasets' / 'bystander-r7-successonly.npz']


def all_datasets(*roots):
    return sorted({p for root in roots for directory in ('data', 'datasets') for p in (root / directory).glob('*.npz')})


def training_plan():
    """120 fresh episodes per shape; each mode has 20 n2 and 20 n3."""
    modes = ('regular', 'near_edge', 'tight_bystander')
    return {shape: [dict(seed=89600000 + 120 * i + k, n_objects=2 + k % 2,
                         mode=modes[k // 40]) for k in range(120)]
            for i, shape in enumerate(TRAIN_SHAPES)}


def audit_training_seeds(plan, drawn=None):
    from collections import Counter
    from pointworld_dp3.bystander_collect import validate_episode

    pairs, reserved = {}, reserved_seeds(drawn)
    if set(plan) != set(TRAIN_SHAPES):
        raise ValueError('Phase 10 requires exactly the seven TRAIN_SHAPES')
    for shape, episodes in plan.items():
        if (len(episodes) != 120 or Counter(e['n_objects'] for e in episodes) != {2: 60, 3: 60}
                or Counter(e['mode'] for e in episodes) != {'regular': 40, 'near_edge': 40, 'tight_bystander': 40}):
            raise ValueError('Unbalanced Phase 10 collection plan')
        for episode in episodes:
            validate_episode(shape, episode)
            seed = episode['seed']
            if (seed in pairs or seed in reserved or not 89600000 <= seed <= 89600839
                    or 88100000 <= seed <= 88899999 or 89400000 <= seed <= 89599999):
                raise ValueError(f'Duplicate or reserved Phase 10 collection seed: {seed}')
            pairs[seed] = ORDER.index(shape)
    if len(pairs) != 840:
        raise ValueError('Expected 840 fresh crowded episodes')
    return pairs, reserved


def collection_jobs(q, plan):
    """Five episodes per resumable shard; Queue allocates all eligible idle GPUs."""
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
                if not all(p.is_file() for p in trials):
                    return False
                for path, episode in zip(trials, spec['episodes']):
                    row = json.loads(path.read_text())
                    if (row.get('shape') != spec['shape'] or row.get('actor') != 'teacher'
                            or row.get('state_dim') != 40 or row.get('max_replans') != 38
                            or any(row.get(k) != v for k, v in episode.items())):
                        raise ValueError(f'Unexpected Phase 10 trial: {path}')
                    if row.get('success') is True and not path.with_name('samples.npz').is_file():
                        raise ValueError(f'Successful trial has no samples: {path}')
                return True

            folders.append(folder)
            jobs.append(dict(label=f'collect/{RUN}/{shape}/{index // 5}', kind='gpu', exclusive=False,
                             done=done, command=[*q.base(), 'pointworld_dp3.bystander_collect', '--root', str(q.root),
                                                '--robotwin', q.config['robotwin'], '--spec', str(spec_path),
                                                '--output', str(folder), '--max-new', '5']))
    return folders, jobs


def merge_clean_collection(folders, output, pairs, reserved=()):
    """Commit only clean successful episodes and valid teacher decision labels."""
    from pointworld_dp3.dataset import KEYS, held_out

    trials = sorted(p for folder in folders for p in folder.glob('*/trial.json'))
    if len(trials) != len(pairs):
        raise ValueError('Incomplete or unexpected collection trial count')
    seen, parts, accepted, dropped = set(), [], 0, 0
    sources = {}
    for trial in trials:
        row = json.loads(trial.read_text())
        seed = row['seed']
        if seed in seen or pairs.get(seed) != ORDER.index(row['shape']):
            raise ValueError(f'Unexpected collection seed or shape: {trial}')
        seen.add(seed)
        samples = trial.with_name('samples.npz')
        sources[str(trial)] = file_sha256(trial)
        if samples.exists():
            sources[str(samples)] = file_sha256(samples)
            audit_datasets([samples], reserved, clean_replay=True)
        if not (row.get('success') is True and row.get('status') == 'success'
                and row.get('max_bystander_drift_mm', float('inf')) <= 12.
                and row.get('minor_bumps', float('inf')) <= 1):
            continue
        if not samples.exists():
            raise ValueError(f'Successful trial has no samples: {trial}')
        with np.load(samples, allow_pickle=False) as data:
            if (data['state'].ndim != 2 or data['state'].shape[1] != 40
                    or set(map(int, data['seed'].flat)) != {seed}
                    or set(map(int, data['shape'].flat)) != {pairs[seed]}):
                raise ValueError(f'Collection sample identity or width mismatch: {samples}')
            keep = np.equal(data['label_valid'], True)
            dropped += int((~keep).sum())
            if not keep.any():
                continue
            part = {key: data[key][keep] for key in KEYS if key not in ('source', 'held')}
        count = len(part['seed'])
        part.update(source=np.full(count, 2, np.int16), held=np.full(count, held_out(seed), bool))
        parts.append(part)
        accepted += 1
    if seen != set(pairs) or not parts:
        raise ValueError('No clean labelled collection or missing episodes')
    arrays = {key: np.concatenate([part[key] for part in parts]) for key in KEYS}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    try:
        audit_datasets([temporary], reserved, clean_replay=True)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    audit_datasets([output], reserved, clean_replay=True)
    report = dict(success_only=True, source=2, episodes_seen=len(trials), episodes=accepted,
                  kept_successful_episodes=accepted, decisions=len(arrays['seed']),
                  dropped_invalid_teacher_prefixes=dropped, sha256=file_sha256(output), sources=sources)
    atomic(output.with_suffix('.json'), report)
    return report


def collect(q, base, phase2, phase3b, phase4, drawn=None):
    plan = training_plan()
    pairs, reserved = audit_training_seeds(plan, drawn)
    # Collection also audits all existing replay before launching any new work.
    audited = audit_datasets(all_datasets(base, phase2, phase3b, phase4, q.root), reserved, clean_replay=True)
    path = q.root / 'reports' / 'collect-bystander-r7.json'
    identity = dict(plan=plan, shapes=list(TRAIN_SHAPES))
    if path.exists() and json.loads(path.read_text()).get('identity') != identity:
        raise ValueError('Phase 10 resume collection inputs changed')
    report = dict(phase='collecting', identity=identity, episodes_planned=840, audited_datasets=audited)
    atomic(path, report)
    prepare(q)
    folders, jobs = collection_jobs(q, plan)
    q.require(jobs, 'phase10_collect_840')
    if not all(job['done']() for job in jobs):
        raise ValueError('Incomplete Phase 10 collection')
    merged = q.root / 'datasets' / 'bystander-r7-successonly.npz'
    result = merge_clean_collection(folders, merged, pairs, reserved)
    report.update(phase='complete', collection=result, dataset=str(merged),
                  audited_datasets=audit_datasets(all_datasets(base, phase2, phase3b, phase4, q.root),
                                                 reserved, clean_replay=True))
    atomic(path, report)


def resolve_policy_paths(base, phase2, phase3b, phase4, output, specs):
    def root(name):
        if name in MODELS:
            return output
        if name.startswith('G-bystander-r6'):
            return phase4
        if name.startswith('G-bystander-r5'):
            return phase3b
        return phase2 if name.startswith('G-multi-edge-r4') else base
    return tuple(root(name) / 'policies' / name / 'best.pt' for name in specs)


def train_job(q, name, replay, warm_start, data_sha256):
    spec = MODELS[name]
    folder = q.root / 'policies' / name
    expected = dict(steps=spec['steps'], shapes=list(TRAIN_SHAPES), state_dim=40,
                    learning_rate=float(spec['lr']), weight_decay=3e-4, endgame_weight=float(spec['endgame']),
                    edge_weight=float(spec['edge']), bystander_weight=float(spec['bystander']),
                    bystander_val_weight=.35, endpoint_weight=float(spec['endpoint']),
                    width=320, depth=5, cloud_points=128, tip_knn=32, solver='heun', logit_normal=True,
                    sym_aug=True, cloud_noise=.0015, seed=spec['seed'], initialized_from=file_sha256(warm_start))

    def trained():
        if not all((folder / f).is_file() for f in ('state', 'best.pt', 'best.json', 'recipe.json')):
            return False
        if (folder / 'state').read_text().strip() != 'complete':
            return False
        saved = json.loads((folder / 'recipe.json').read_text())
        if saved['data_sha256'] != data_sha256 or any(saved['recipe'].get(k) != v for k, v in expected.items()):
            raise ValueError(f'Completed Phase 10 training recipe changed: {folder}')
        return True

    return dict(label=f'train/{name}', kind='gpu', exclusive=True, done=trained,
                command=[*q.base(), 'pointworld_dp3.train', '--output', str(folder), '--data', *map(str, replay),
                         '--shapes', *TRAIN_SHAPES, '--init', str(warm_start), '--state-dim', '40',
                         '--steps', str(spec['steps']), '--lr', spec['lr'], '--endgame-weight', spec['endgame'],
                         '--edge-weight', spec['edge'], '--bystander-weight', spec['bystander'],
                         '--bystander-val-weight', '0.35', '--endpoint-weight', spec['endpoint'], '--width', '320',
                         '--depth', '5', '--cloud-points', '128', '--tip-knn', '32', '--solver', 'heun',
                         '--logit-normal', '--sym-aug', '--cloud-noise', '0.0015', '--weight-decay', '3e-4',
                         '--device', 'cuda', '--threads', '4', '--seed', str(spec['seed'])])


def train(q, base, phase2, phase3b, phase4, drawn=None):
    replay = replay_datasets(base, phase2, phase3b, q.root)
    audited = audit_datasets(all_datasets(base, phase2, phase3b, phase4, q.root), reserved_seeds(drawn))
    audit_datasets(replay, reserved_seeds(drawn), clean_replay=True)
    warm = {name: resolve_policy_paths(base, phase2, phase3b, phase4, q.root, (s['warm'],))[0] for name, s in MODELS.items()}
    weights = checkpoint_metadata(warm)
    fingerprint = hashlib.sha256(json.dumps([[file_sha256(p) for p in replay], list(TRAIN_SHAPES)]).encode()).hexdigest()
    identity = dict(warm_starts=weights, replay_sha256={str(p): file_sha256(p) for p in replay}, recipes=MODELS)
    report_path = q.root / 'reports' / 'train-bystander-r7.json'
    if report_path.exists() and json.loads(report_path.read_text()).get('identity') != identity:
        raise ValueError('Phase 10 resume inputs changed')
    report = dict(phase='training', identity=identity, replay=list(map(str, replay)),
                  audited_datasets=audited, data_sha256=fingerprint)
    atomic(report_path, report)
    jobs = [train_job(q, name, replay, warm[name], fingerprint) for name in MODELS]
    # Exclusive jobs use one GPU each. Queue controls concurrency and the Catlab daytime cap.
    q.require(jobs, 'phase10_train_r7a_r7b')
    if not all(job['done']() for job in jobs) or checkpoint_metadata(warm) != weights:
        raise ValueError('Incomplete training or changed warm-start checkpoints')
    if {str(p): file_sha256(p) for p in replay} != identity['replay_sha256']:
        raise ValueError('Replay changed during training')
    report.update(phase='complete', training_best={
        name: json.loads((q.root / 'policies' / name / 'best.json').read_text()) for name in MODELS})
    atomic(report_path, report)


def report_path(root, stage, controller=CONTROLLER):
    prefix = f'phase10-{controller}'
    return root / 'reports' / f'{prefix}-{stage}.json'


def require_dev_gates(root, weights, controller=CONTROLLER, random_gate_scope='all'):
    """Use the identical r6 fail-closed gates with Phase 10 report paths."""
    return _require_dev_gates(root, weights, controller, random_gate_scope,
                             report_path_fn=report_path)


def evaluate(q, base, phase2, phase3b, phase4, stage, drawn=None, manifest_sha256=None, controller=CONTROLLER,
             random_gate_scope='all'):
    from pointworld_dp3.eval_multi_phase1 import UNRESTRICTED_DISTRIBUTION, make_phase1_plan
    from pointworld_dp3.evaluate_push_t_suite import collect, multi_jobs
    paths = {key: resolve_policy_paths(base, phase2, phase3b, phase4, q.root, names) for key, names in SPECS.items()}
    checkpoints = {name: p for key, names in SPECS.items() for name, p in zip(names, paths[key])}
    checkpoints.update({'base-4a': Path(q.config['checkpoint_4a']), 'delta-4a': Path(q.config['delta_4a'])})
    weights = checkpoint_metadata(checkpoints)
    gates = None
    if stage == 'eval_final_blind':
        if drawn is None or manifest_sha256 != MANIFEST_SHA256:
            raise ValueError('Blind evaluation requires the exact sealed manifest SHA256')
        if drawn != archived_manifest():
            raise ValueError('Sealed manifest cohort mismatch')
        gates = require_dev_gates(q.root, weights, controller, random_gate_scope=random_gate_scope)
        plan = make_blind_plan(drawn)
    else:
        if stage == 'eval_random_dev' and (drawn is None or manifest_sha256 != MANIFEST_SHA256):
            raise ValueError('Random development requires the exact manifest SHA256')
        if stage == 'eval_random_dev' and drawn != archived_manifest():
            raise ValueError('Development manifest cohort mismatch')
        plan = make_phase1_plan(q.config['seed_block'], EVAL_COHORTS[stage], drawn)
        seeds = {s for case in plan.values() for s in case['seeds']}
        if seeds & (set(PROTECTED) | set(CODEX_DEV16) | INDEPENDENT_SEEDS
                    | set(archived_manifest()['validation']) | set((drawn or {}).get('validation', []))):
            raise ValueError('Development evaluation overlaps protected or sealed seeds')
    seeds = {s for case in plan.values() for s in case['seeds']}
    audited = audit_datasets(all_datasets(base, phase2, phase3b, phase4, q.root), seeds | reserved_seeds(drawn))
    audit_datasets(replay_datasets(base, phase2, phase3b, q.root), seeds | reserved_seeds(drawn), clean_replay=True)
    for case in plan.values():
        case.update(SPECS, controller=controller)
    run_key = hashlib.sha256(json.dumps([plan, weights], sort_keys=True).encode()).hexdigest()[:16]
    prepare(q)
    folders, jobs = {}, []
    for tag, case in plan.items():
        folders[tag], group = multi_jobs(q, f'phase10/{stage}/{run_key}/{tag}', case, shard=3)
        for job in group:
            command = job['command']
            command[command.index('--policy') + 1] = ','.join(map(str, paths['policy']))
            command.extend(('--controller-preset', controller))
            for key in ('edge_policy', 'triangle_policy', 'bystander_policy'):
                command.extend(('--' + key.replace('_', '-'), ','.join(map(str, paths[key]))))
            if case.get('unrestricted_layout'):
                command.append('--unrestricted-layout')
        jobs.extend(group)
    q.require(jobs, f'phase10_{stage}')
    if checkpoint_metadata(checkpoints) != weights:
        raise ValueError('Evaluation checkpoints changed')
    expected_sha = {key + '_sha256': '+'.join(file_sha256(p) for p in value) for key, value in paths.items()}
    results, trials = {}, {}
    for tag, case in plan.items():
        results[tag] = collect(folders[tag], case)
        rows = [json.loads((folders[tag][0] / f'multi{case["n_objects"]}-{s}' / 'trial.json').read_text()) for s in case['seeds']]
        for row in rows:
            if row.get('controller_version') != controller or any(row.get(k) != v for k, v in expected_sha.items()):
                raise ValueError(f'Mismatched Phase 10 controller or checkpoints: {tag}')
            if case.get('unrestricted_layout') and row.get('layout_distribution') != UNRESTRICTED_DISTRIBUTION:
                raise ValueError(f'Mismatched unrestricted distribution: {tag}')
        trials[tag] = rows
    for tag, result in results.items():
        if tag.endswith('-4a') and tag[:-3] + '-geo' in results:
            if result['layouts'] != results[tag[:-3] + '-geo']['layouts']:
                raise ValueError(f'Unmatched evaluation layouts: {tag}')
    report = dict(
        phase='complete', stage=stage, controller=controller, plan=plan, results=results, trials=trials,
        weights=weights, audited_datasets=audited, seed_manifest_sha256=manifest_sha256, dev_gate_sha256=gates)
    if stage == 'eval_final_blind':
        report['random_gate_scope'] = random_gate_scope
    atomic(report_path(q.root, stage, controller), report)


def evaluate_single(q, base, phase2, phase3b, phase4, controller=CONTROLLER):
    """Separate normal+random single-object benchmark using the existing suite machinery."""
    from pointworld_dp3.evaluate_push_t_suite import collect, make_plan
    from pointworld_dp3.final_fullrand_pipeline import sharded_single_jobs
    # The complete single-object normal+random suite is an explicitly supported regression option.
    plan = {tag: case for tag, case in make_plan(q.config['seed_block']).items() if case['kind'] == 'single'}
    for case in plan.values():
        case['policy'] = EDGE_TRIANGLE if case['shape'] == 'triangle' else GENERAL
    paths = {names: resolve_policy_paths(base, phase2, phase3b, phase4, q.root, names) for names in (GENERAL, EDGE_TRIANGLE)}
    weights = checkpoint_metadata({name: p for names, ps in paths.items() for name, p in zip(names, ps)})
    seeds = {s for case in plan.values() for s in case['seeds']}
    audited = audit_datasets(all_datasets(base, phase2, phase3b, phase4, q.root), seeds)
    audit_datasets(replay_datasets(base, phase2, phase3b, q.root), seeds, clean_replay=True)
    key = hashlib.sha256(json.dumps([plan, weights], sort_keys=True).encode()).hexdigest()[:16]
    prepare(q)
    folders, jobs = {}, []
    for tag, case in plan.items():
        policy = ','.join(map(str, paths[case['policy']]))
        if case['mode'] == 'random':
            folders[tag], group = sharded_single_jobs(
                q, 'phase10-single-random', f'{key}/{tag}', case['shape'], case['seeds'],
                actor='student', policy=policy, samples=case['samples'], short_fine_micro=True, finger_footprint=True)
        else:
            rows = [dict(seed=s, scene='benchmark', hard=False) for s in case['seeds']]
            result = q.rollouts(f'phase10-single-normal/{key}', case['shape'], rows, 4,
                                actor='student', label=False, beta=0.0, policy=policy, samples=case['samples'])
            folders[tag], group = result.folders, result.jobs
        jobs.extend(group)
    q.require(jobs, 'phase10_eval_single_regression')
    if checkpoint_metadata({name: p for names, ps in paths.items() for name, p in zip(names, ps)}) != weights:
        raise ValueError('Single regression checkpoints changed')
    atomic(report_path(q.root, 'eval_single_regression', controller), dict(
        phase='complete', plan=plan, results={tag: collect(folders[tag], case) for tag, case in plan.items()},
        weights=weights, audited_datasets=audited))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'phase2', 'phase3b', 'phase4', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, default='train')
    parser.add_argument('--controller', choices=('unified_v32', 'unified_v34', 'unified_v35'), default=CONTROLLER)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--random-gate-scope', choices=('all', '4a'), default='all')
    args = parser.parse_args(argv)
    roots = [getattr(args, name).resolve() for name in ('base', 'phase2', 'phase3b', 'phase4', 'output')]
    if roots[4] in roots[:4]:
        parser.error('--output must be separate from all input workspaces')
    if args.stage in ('eval_random_dev', 'eval_final_blind', 'all') and args.manifest is None:
        parser.error('--manifest is required for random development and blind evaluation')
    return args


def main():
    args = parse_args()
    import fcntl
    from pointworld_dp3.pipeline import Queue
    base, phase2, phase3b, phase4, output = (getattr(args, name).resolve() for name in ('base', 'phase2', 'phase3b', 'phase4', 'output'))
    drawn, digest = read_manifest(args.manifest) if args.manifest else (None, None)
    config = json.loads((base / 'host.json').read_text())
    source = str(Path(__file__).resolve().parents[1])
    config.update(pythonpath=[source, *(p for p in config['pythonpath'] if p != source)], workers_per_gpu=4, max_workers=32)
    config.setdefault('checkpoint_4a', str(Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'))
    config.setdefault('delta_4a', str(Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'phase10.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(output, config)
        try:
            if args.stage in ('collect', 'all'):
                collect(q, base, phase2, phase3b, phase4, drawn)
            if args.stage in ('train', 'all'):
                train(q, base, phase2, phase3b, phase4, drawn)
            for stage in EVAL_COHORTS:
                if args.stage in (stage, 'all'):
                    evaluate(q, base, phase2, phase3b, phase4, stage, drawn, digest, controller=args.controller,
                             random_gate_scope=args.random_gate_scope)
            # 'all' stops after development; opening sealed layouts requires the explicit blind stage.
            if args.stage == 'eval_final_blind':
                evaluate(q, base, phase2, phase3b, phase4, args.stage, drawn, digest, controller=args.controller,
                         random_gate_scope=args.random_gate_scope)
            if args.stage == 'eval_single_regression':
                evaluate_single(q, base, phase2, phase3b, phase4, controller=args.controller)
        except BaseException:
            q.stop_owned()
            raise


if __name__ == '__main__':
    main()
