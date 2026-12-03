"""Resumable Phase 4 replay training and gated unified_v28 evaluation.

Run on the existing Linux training hosts with --base, --phase2, --phase3b,
--output and --stage. No new collection is performed. Blind evaluation is
available only after the same policy hashes pass both development suites.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pointworld_dp3.common import CODEX_DEV16, HELD_OUT, ORDER, PROTECTED, TRAIN_SHAPES, atomic, file_sha256
from pointworld_dp3.evaluate_push_t_suite import GENERAL
from pointworld_dp3.train_bystander_r5 import archived_manifest
from pointworld_dp3.train_multi_edge_r4 import EDGE_GENERAL, EDGE_TRIANGLE, checkpoint_metadata, prepare

CONTROLLER = 'unified_v28'
MANIFEST_SHA256 = '9daedf45a011010311e552ce5b58b9bbe82aeb9b9e2d80feec97a4d78086b6bd'
BYSTANDER_R6 = ('G-bystander-r6a', 'G-bystander-r6b', 'G-bystander-r5b', 'G-multi-edge-r4a', 'G-fullrand-clean-r2', 'G-merged-r1')
SPECS = dict(policy=GENERAL, edge_policy=EDGE_GENERAL, triangle_policy=EDGE_TRIANGLE, bystander_policy=BYSTANDER_R6)
MODELS = {
    'G-bystander-r6a': dict(warm='G-bystander-r5b', steps=16000, lr='9e-5', endgame='1.65', edge='1.40',
                          bystander='4.50', endpoint='0.35', seed=19101),
    'G-bystander-r6b': dict(warm='G-multi-edge-r4a', steps=20000, lr='1.1e-4', endgame='1.70', edge='1.50',
                          bystander='6.00', endpoint='0.40', seed=19102),
}
EVAL_COHORTS = dict(eval_normal='normal', eval_random_dev='random_probe')
STAGES = ('train', *EVAL_COHORTS, 'eval_final_blind', 'eval_single_regression', 'all')
INDEPENDENT_SEEDS = set(range(88803000, 88803024)) | set(range(88803100, 88803300))


def read_manifest(path):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != MANIFEST_SHA256:
        raise ValueError('Seed manifest SHA256 mismatch')
    drawn = json.loads(raw)
    # Exact bytes pin both cohort membership and labels, without rendering sealed layouts.
    if (drawn.get('distribution') != 'unrestricted-table-v1'
            or len(drawn.get('validation', [])) != 60 or len(set(drawn['validation'])) != 60
            or len(drawn.get('development', [])) != 24 or len(set(drawn['development'])) != 24
            or set(drawn['development']) & set(drawn['validation'])
            or any(type(s) is not int for name in ('development', 'validation') for s in drawn[name])):
        raise ValueError('Invalid development or sealed validation cohort')
    return drawn, digest


def reserved_seeds(drawn=None):
    reserved = set(PROTECTED) | set(CODEX_DEV16) | INDEPENDENT_SEEDS
    for manifest in (archived_manifest(), drawn):
        if manifest is not None:
            reserved.update(manifest['development'])
            reserved.update(manifest['validation'])
    return reserved


def audit_datasets(paths, reserved=(), clean_replay=False):
    """Audit seed IDs in every dataset; enforce the seven-shape taxonomy in replay."""
    audited = []
    blocked = reserved_seeds() | set(reserved)
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if 'seed' not in data:
                raise ValueError(f'Missing seed field: {path}')
            seeds = set(map(int, data['seed'].flat))
            overlap = seeds & blocked
            if overlap or (clean_replay and any(88100000 <= s <= 88899999 for s in seeds)):
                raise ValueError(f'Reserved evaluation seeds in {path}: {sorted(overlap)}')
            if clean_replay:
                if ('shape' not in data or not np.issubdtype(data['shape'].dtype, np.integer)
                        or not set(map(int, data['shape'].flat)) <= set(range(len(TRAIN_SHAPES)))):
                    raise ValueError(f'Held-out or unknown shapes in replay: {path}')
                if not seeds:
                    raise ValueError(f'Empty replay: {path}')
        audited.append(str(path))
    if not audited:
        raise ValueError('No training datasets audited')
    return audited


def replay_datasets(base, phase2, phase3b):
    from pointworld_dp3.final_fullrand_pipeline import base_clean_datasets
    return base_clean_datasets(base) + [base / 'data' / name for name in (
        'fullrand-clean-successonly.npz', 'fullrand-clean-r2-successonly.npz',
        'triangle-fullrand-r3-successful.npz',
    )] + [phase2 / 'data' / 'wide-edge-r4-successonly.npz', phase3b / 'data' / 'bystander-r5-successonly.npz']


def all_datasets(*roots):
    return sorted({p for root in roots for p in (root / 'data').glob('*.npz')})


def resolve_policy_paths(base, phase2, phase3b, output, specs):
    def root(name):
        if name in MODELS:
            return output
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
            raise ValueError(f'Completed Phase 4 training recipe changed: {folder}')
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


def train(q, base, phase2, phase3b, drawn=None):
    replay = replay_datasets(base, phase2, phase3b)
    audited = audit_datasets(all_datasets(base, phase2, phase3b, q.root), reserved_seeds(drawn))
    audit_datasets(replay, reserved_seeds(drawn), clean_replay=True)
    warm = {name: resolve_policy_paths(base, phase2, phase3b, q.root, (s['warm'],))[0] for name, s in MODELS.items()}
    weights = checkpoint_metadata(warm)
    fingerprint = hashlib.sha256(json.dumps([[file_sha256(p) for p in replay], list(TRAIN_SHAPES)]).encode()).hexdigest()
    identity = dict(warm_starts=weights, replay_sha256={str(p): file_sha256(p) for p in replay}, recipes=MODELS)
    report_path = q.root / 'reports' / 'train-bystander-r6.json'
    if report_path.exists() and json.loads(report_path.read_text()).get('identity') != identity:
        raise ValueError('Phase 4 resume inputs changed')
    report = dict(phase='training', identity=identity, replay=list(map(str, replay)),
                  audited_datasets=audited, data_sha256=fingerprint)
    atomic(report_path, report)
    jobs = [train_job(q, name, replay, warm[name], fingerprint) for name in MODELS]
    # Exclusive jobs use one GPU each. Queue controls concurrency and the Catlab daytime cap.
    q.require(jobs, 'phase4_train_r6a_r6b')
    if not all(job['done']() for job in jobs) or checkpoint_metadata(warm) != weights:
        raise ValueError('Incomplete training or changed warm-start checkpoints')
    if {str(p): file_sha256(p) for p in replay} != identity['replay_sha256']:
        raise ValueError('Replay changed during training')
    report.update(phase='complete', training_best={
        name: json.loads((q.root / 'policies' / name / 'best.json').read_text()) for name in MODELS})
    atomic(report_path, report)


def make_held_out_seeds(start=88803100, count=8, stop=88803300):
    """Filter IDs as eval_multi_phase1's upstream make_plan does, without sampling poses."""
    seeds = []
    for seed in range(start, stop):
        if set(np.random.default_rng(seed).choice(ORDER, size=3, replace=False)) & set(HELD_OUT):
            seeds.append(seed)
            if len(seeds) == count:
                return seeds
    raise ValueError('Insufficient held-out seeds')


def make_blind_plan(drawn):
    def case(seeds, n=3, shield=True, pool=TRAIN_SHAPES, group='independent', **kwargs):
        return dict(kind='multi', mode='random', seeds=list(seeds), group=group, shape_pool=pool,
                    n_objects=n, shield_4a=shield, samples=84, recovery=False, **kwargs)
    return {
        'unrestricted-validation-n2-4a': case(drawn['validation'], n=2, pool=ORDER, group='validation', unrestricted_layout=True),
        'multi-random-n3-indep-4a': case(range(88803000, 88803024)),
        'multi-random-n3-indep-geo': case(range(88803000, 88803024), shield=False),
        'multi-random-n3-held-out-4a': case(make_held_out_seeds(), pool=ORDER, group='held-out'),
    }


def report_path(root, stage, controller=CONTROLLER):
    prefix = 'phase4' if controller == CONTROLLER else f'phase4-{controller}'
    return root / 'reports' / f'{prefix}-{stage}.json'


def require_dev_gates(root, weights, controller=CONTROLLER, random_gate_scope='all', *, report_path_fn=None):
    """Require normal and scoped random bucket rates; count errors in every cohort."""
    if random_gate_scope not in ('all', '4a'):
        raise ValueError(f'Invalid random gate scope: {random_gate_scope}')
    hashes = {}
    for stage, expected_count in (('eval_normal', 176), ('eval_random_dev', 96)):
        path = (report_path_fn or report_path)(root, stage, controller)
        report = json.loads(path.read_text())
        if (report.get('phase') != 'complete' or report.get('controller') != controller
                or report.get('stage') != stage or report.get('weights') != weights):
            raise ValueError(f'Development gate identity mismatch: {stage}')
        results = report['results']
        if (not results or set(results) != set(report['plan'])
                or sum(r['episodes'] for r in results.values()) != expected_count
                or any(r['episodes'] != len(report['plan'][tag]['seeds']) or r.get('errors', 0)
                       for tag, r in results.items())):
            raise ValueError(f'Invalid development gate counts: {stage}')
        buckets = {}
        for tag, result in results.items():
            case = report['plan'][tag]
            if stage == 'eval_random_dev' and random_gate_scope == '4a' and case.get('shield_4a') is not True:
                continue
            bucket = 'unrestricted' if case.get('unrestricted_layout') else f'n{case["n_objects"]}'
            successes, episodes = buckets.get(bucket, (0, 0))
            buckets[bucket] = (successes + result['successes'], episodes + result['episodes'])
        expected_buckets = {'n2', 'n3'} if stage == 'eval_normal' else {'n2', 'n3', 'unrestricted'}
        if (set(buckets) != expected_buckets or any(n <= 0 or s / n < .90 for s, n in buckets.values())
                or (stage == 'eval_random_dev' and report.get('seed_manifest_sha256') != MANIFEST_SHA256)):
            raise ValueError(f'Development gate below 90%: {stage}')
        hashes[stage] = file_sha256(path)
    return hashes


def evaluate(q, base, phase2, phase3b, stage, drawn=None, manifest_sha256=None, controller=CONTROLLER,
             random_gate_scope='all'):
    from pointworld_dp3.eval_multi_phase1 import UNRESTRICTED_DISTRIBUTION, make_phase1_plan
    from pointworld_dp3.evaluate_push_t_suite import collect, multi_jobs
    paths = {key: resolve_policy_paths(base, phase2, phase3b, q.root, names) for key, names in SPECS.items()}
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
    audited = audit_datasets(all_datasets(base, phase2, phase3b, q.root), seeds | reserved_seeds(drawn))
    audit_datasets(replay_datasets(base, phase2, phase3b), seeds | reserved_seeds(drawn), clean_replay=True)
    for case in plan.values():
        case.update(SPECS, controller=controller)
    run_key = hashlib.sha256(json.dumps([plan, weights], sort_keys=True).encode()).hexdigest()[:16]
    prepare(q)
    folders, jobs = {}, []
    for tag, case in plan.items():
        folders[tag], group = multi_jobs(q, f'phase4/{stage}/{run_key}/{tag}', case, shard=3)
        for job in group:
            command = job['command']
            command[command.index('--policy') + 1] = ','.join(map(str, paths['policy']))
            command.extend(('--controller-preset', controller))
            for key in ('edge_policy', 'triangle_policy', 'bystander_policy'):
                command.extend(('--' + key.replace('_', '-'), ','.join(map(str, paths[key]))))
            if case.get('unrestricted_layout'):
                command.append('--unrestricted-layout')
        jobs.extend(group)
    q.require(jobs, f'phase4_{stage}')
    if checkpoint_metadata(checkpoints) != weights:
        raise ValueError('Evaluation checkpoints changed')
    expected_sha = {key + '_sha256': '+'.join(file_sha256(p) for p in value) for key, value in paths.items()}
    results, trials = {}, {}
    for tag, case in plan.items():
        results[tag] = collect(folders[tag], case)
        rows = [json.loads((folders[tag][0] / f'multi{case["n_objects"]}-{s}' / 'trial.json').read_text()) for s in case['seeds']]
        for row in rows:
            if row.get('controller_version') != controller or any(row.get(k) != v for k, v in expected_sha.items()):
                raise ValueError(f'Mismatched Phase 4 controller or checkpoints: {tag}')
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


def evaluate_single(q, base, phase2, phase3b, controller=CONTROLLER):
    """Separate normal+random single-object benchmark using the existing suite machinery."""
    from pointworld_dp3.evaluate_push_t_suite import collect, make_plan
    from pointworld_dp3.final_fullrand_pipeline import sharded_single_jobs
    # The complete single-object normal+random suite is an explicitly supported regression option.
    plan = {tag: case for tag, case in make_plan(q.config['seed_block']).items() if case['kind'] == 'single'}
    for case in plan.values():
        case['policy'] = EDGE_TRIANGLE if case['shape'] == 'triangle' else GENERAL
    paths = {names: resolve_policy_paths(base, phase2, phase3b, q.root, names) for names in (GENERAL, EDGE_TRIANGLE)}
    weights = checkpoint_metadata({name: p for names, ps in paths.items() for name, p in zip(names, ps)})
    seeds = {s for case in plan.values() for s in case['seeds']}
    audited = audit_datasets(all_datasets(base, phase2, phase3b, q.root), seeds)
    audit_datasets(replay_datasets(base, phase2, phase3b), seeds, clean_replay=True)
    key = hashlib.sha256(json.dumps([plan, weights], sort_keys=True).encode()).hexdigest()[:16]
    prepare(q)
    folders, jobs = {}, []
    for tag, case in plan.items():
        policy = ','.join(map(str, paths[case['policy']]))
        if case['mode'] == 'random':
            folders[tag], group = sharded_single_jobs(
                q, 'phase4-single-random', f'{key}/{tag}', case['shape'], case['seeds'],
                actor='student', policy=policy, samples=case['samples'], short_fine_micro=True, finger_footprint=True)
        else:
            rows = [dict(seed=s, scene='benchmark', hard=False) for s in case['seeds']]
            result = q.rollouts(f'phase4-single-normal/{key}', case['shape'], rows, 4,
                                actor='student', label=False, beta=0.0, policy=policy, samples=case['samples'])
            folders[tag], group = result.folders, result.jobs
        jobs.extend(group)
    q.require(jobs, 'phase4_eval_single_regression')
    if checkpoint_metadata({name: p for names, ps in paths.items() for name, p in zip(names, ps)}) != weights:
        raise ValueError('Single regression checkpoints changed')
    atomic(report_path(q.root, 'eval_single_regression', controller), dict(
        phase='complete', plan=plan, results={tag: collect(folders[tag], case) for tag, case in plan.items()},
        weights=weights, audited_datasets=audited))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'phase2', 'phase3b', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, default='train')
    parser.add_argument('--controller', choices=('unified_v28', 'unified_v29', 'unified_v30', 'unified_v31', 'unified_v32', 'unified_v33', 'unified_v34', 'unified_v35', 'unified_v36'), default=CONTROLLER)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--random-gate-scope', choices=('all', '4a'), default='all')
    args = parser.parse_args(argv)
    roots = [getattr(args, name).resolve() for name in ('base', 'phase2', 'phase3b', 'output')]
    if roots[3] in roots[:3]:
        parser.error('--output must be separate from all input workspaces')
    if args.stage in ('eval_random_dev', 'eval_final_blind', 'all') and args.manifest is None:
        parser.error('--manifest is required for random development and blind evaluation')
    return args


def main():
    args = parse_args()
    import fcntl
    from pointworld_dp3.pipeline import Queue
    base, phase2, phase3b, output = (getattr(args, name).resolve() for name in ('base', 'phase2', 'phase3b', 'output'))
    drawn, digest = read_manifest(args.manifest) if args.manifest else (None, None)
    config = json.loads((base / 'host.json').read_text())
    source = str(Path(__file__).resolve().parents[1])
    config.update(pythonpath=[source, *(p for p in config['pythonpath'] if p != source)], workers_per_gpu=4, max_workers=32)
    config.setdefault('checkpoint_4a', str(Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'))
    config.setdefault('delta_4a', str(Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'phase4.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(output, config)
        try:
            if args.stage in ('train', 'all'):
                train(q, base, phase2, phase3b, drawn)
            for stage in EVAL_COHORTS:
                if args.stage in (stage, 'all'):
                    evaluate(q, base, phase2, phase3b, stage, drawn, digest, controller=args.controller,
                             random_gate_scope=args.random_gate_scope)
            # 'all' stops after development; opening sealed layouts requires the explicit blind stage.
            if args.stage == 'eval_final_blind':
                evaluate(q, base, phase2, phase3b, args.stage, drawn, digest, controller=args.controller,
                         random_gate_scope=args.random_gate_scope)
            if args.stage == 'eval_single_regression':
                evaluate_single(q, base, phase2, phase3b, controller=args.controller)
        except BaseException:
            q.stop_owned()
            raise


if __name__ == '__main__':
    main()
