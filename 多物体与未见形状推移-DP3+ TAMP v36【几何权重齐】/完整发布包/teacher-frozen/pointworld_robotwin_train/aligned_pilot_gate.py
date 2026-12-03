"""Verify completed physical evidence before matched pilot collection/training.

Old path replay is intentionally absent from every gate in this module.
"""
import hashlib
import json
from pathlib import Path
import statistics
from pointworld_robotwin_train.command_episode import PROTECTED, audit_episode


ORIGINAL20 = frozenset(range(510000, 510010)) | frozenset(range(530000, 530010))
ARCHIVE8 = PROTECTED-ORIGINAL20


def read_rows(folder, pattern):
    return [json.loads(p.read_text()) for p in Path(folder).glob(pattern)]


def cohort(rows, seeds, required, label):
    if len(rows) != len(seeds) or {r['seed'] for r in rows} != set(seeds):
        raise ValueError(f'{label}: incomplete or duplicated cohort')
    if any(r['status'] == 'error' for r in rows):
        raise ValueError(f'{label}: software errors')
    if any(bool(r['success']) and r.get('coverage', 0) < .90 for r in rows):
        raise ValueError(f'{label}: success contradicts terminal coverage')
    if sum(bool(r['success']) for r in rows) < required:
        raise ValueError(f'{label}: success threshold not reached')


def require_phase1(root, contract, require_baselines=True, baseline_root=None):
    root = Path(root)
    oracle = read_rows(root/'oracle', '*/T-*/trial.json')
    archive = read_rows(root/'archive-replanning', '[0-9]*.json')
    cohort(oracle, ORIGINAL20, 16, 'original20 Oracle')
    cohort(archive, ARCHIVE8, 7, 'same8 initial-state replanning')
    for row in archive:
        if row.get('control_profile') != contract['name']:
            raise ValueError('Archive evidence belongs to a different controller')
    # Benchmark settings, including resolved physical contract, are immutable
    # per output directory. Do not borrow another version's 16/20 result.
    for trial in (root/'oracle').glob('*/T-*/trial.json'):
        settings = trial.parent.parent/'benchmark-settings.json'
        if not settings.exists():
            raise ValueError('Oracle settings are missing')
        recorded = json.loads(settings.read_text())
        if recorded.get('resolved_control_contract') != contract:
            raise ValueError('Oracle evidence belongs to a different controller contract')
    if require_baselines:
        baseline_root = Path(baseline_root) if baseline_root else root
        for variant in ('fixed4a', 'fixed4a-v1'):
            folder = baseline_root/'baselines'/variant
            rows = read_rows(folder, '*/T-*/trial.json')
            cohort(rows, ORIGINAL20, 0, f'{variant} baseline')
            physical = {k: v for k, v in contract.items() if k != 'name'}
            for trial in folder.glob('*/T-*/trial.json'):
                settings = trial.parent.parent/'benchmark-settings.json'
                recorded = json.loads(settings.read_text()).get('resolved_control_contract', {})
                if {k: v for k, v in recorded.items() if k != 'name'} != physical:
                    raise ValueError('Model baseline uses a different controller contract')
    return {'oracle': sum(r['success'] for r in oracle),
            'archive_replanning': sum(r['success'] for r in archive),
            'old_path_replay_is_blocking': False}


def require_teacher(path, contract):
    payload = json.loads(Path(path).read_text())
    rows = payload['rows']
    seeds = {r['seed'] for r in rows}
    if payload.get('contract') != contract or len(rows) != 40 or len(seeds) != 40 or seeds & PROTECTED:
        raise ValueError('Teacher validation must be forty fresh unique cases under the final contract')
    counts = {}
    for hard in (False, True):
        group = [r for r in rows if bool(r['hard']) == hard]
        if len(group) != 20 or sum(r['success'] for r in group) < 17:
            raise ValueError('Teacher needs >=17/20 in each regular/hard cohort')
        if any(r['status'] == 'error' for r in group) or statistics.mean(r['steps'] for r in group) > 12:
            raise ValueError('Teacher errors or all-episode mean replans >12')
        counts['hard' if hard else 'regular'] = sum(r['success'] for r in group)
    return counts, seeds


def require_pilot(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'live_command_manifest_v1':
        raise ValueError('Expected command-level pilot manifest')
    contract = manifest['contract']
    phase1 = require_phase1(manifest['phase1_root'], contract, baseline_root=manifest.get('baseline_root'))
    teacher, teacher_seeds = require_teacher(manifest['teacher_validation'], contract)
    records = manifest['episodes']
    if not 2500 <= len(records) <= 3000:
        raise ValueError('Pilot requires 2500–3000 successful physical command episodes')
    seen, train, validation, commands = set(), [], [], 0
    for record in records:
        path = (manifest_path.parent/record['path']).resolve()
        row = audit_episode(path, contract)
        if row['seed'] in seen or row['seed'] in teacher_seeds:
            raise ValueError('Duplicate or teacher-validation seed in pilot')
        if row['seed'] != record['seed'] or row['sha256'] != record['sha256']:
            raise ValueError('Pilot manifest seed/hash mismatch')
        seen.add(row['seed'])
        (validation if row['validation'] else train).append(str(path))
        commands += row['commands']
    if len(validation) < 32 or not train:
        raise ValueError('Insufficient episode-separated validation data')
    return dict(phase1=phase1, teacher=teacher, episodes=len(seen), commands=commands,
                train=train, validation=validation, contract=contract,
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
