"""Strict live-command episode contract for the small aligned-teacher pilot.

Legacy interpolated macro trajectories are intentionally incompatible. The
policy batch exposes only present RGB-D points, goal points and the live tip.
Simulator poses and measured future tips are retained for audit only.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


PROTECTED = frozenset(range(510000, 510010)) | frozenset(range(530000, 530010)) | frozenset(
    (68000035, 68000065, 68000150, 68000200, 68000495, 68000505, 68000620, 68000750))


def validation_seed(seed):
    return int(hashlib.sha256(str(int(seed)).encode()).hexdigest()[:8], 16) % 20 == 0


def audit_episode(path, expected_contract):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata_json'].item()))
        seed = int(data['seed'])
        if seed in PROTECTED:
            raise ValueError(f'Protected evaluation seed {seed}')
        if meta.get('schema') != 'live_command_episode_v1' or meta.get('label_source') != 'live_simulator':
            raise ValueError('Expected actual live command labels')
        if meta.get('interpolated_labels') is not False or meta.get('contract') != expected_contract:
            raise ValueError('Interpolation or mismatched control contract')
        if not bool(data['success']):
            raise ValueError('Pilot policy supervision must use successful episodes')
        commands = data['commands']
        count = len(commands)
        if commands.shape != (count, 3) or count < 1:
            raise ValueError('No valid physical commands')
        for key in ('points', 'point_mask', 'tips', 'poses', 'coverage'):
            if len(data[key]) != count+1:
                raise ValueError(f'{key}: expected before/after data per actual command')
        if data['tips'].shape != (count+1, 3):
            raise ValueError('Invalid factual tip positions')
        if data['points'].shape[:2] != data['point_mask'].shape or data['points'].shape[-1] != 3:
            raise ValueError('Invalid observed point mask')
        if not data['point_mask'].any(-1).all():
            raise ValueError('Empty live observation')
        if data['poses'].shape[1:] != (1, 4, 4):
            raise ValueError('Pilot requires one object and actual pose matrices')
        if data['executed_frames'].shape != (count,) or (data['executed_frames'] <= 0).any():
            raise ValueError('Missing physical execution frames')
        ends = np.flatnonzero(data['prefix_end'])+1
        starts = np.r_[0, ends[:-1]]
        if not len(ends) or ends[-1] != count or data['prefix_observed_coverage'].shape != (len(ends),):
            raise ValueError('Missing executed-prefix boundaries')
        desired = np.where(data['prefix_observed_coverage'] >= .82, 3, 6)
        lengths = ends-starts
        # Only the final, successful prefix may terminate early.
        if not np.array_equal(lengths[:-1], desired[:-1]) or not 1 <= lengths[-1] <= desired[-1]:
            raise ValueError('Actual execution does not follow the 3/6-command contract')
        # Physical tracking drift is measured separately, not silently treated as
        # a change in the bounded planned polyline or fabricated command label.
        if data['planned_origins'].shape != (count, 3) or data['command_step_limits'].shape != (count,):
            raise ValueError('Missing planned path origin/limit audit')
        limits = data['command_step_limits']
        legal_limits = np.array([expected_contract[k] for k in ('coarse_delta', 'fine_delta', 'final_delta')])
        if not np.isclose(limits[:, None], legal_limits[None], atol=1e-8).any(1).all():
            raise ValueError('Step cap is outside the recorded controller contract')
        delta = np.linalg.norm(commands-data['planned_origins'], axis=1)
        if (delta > limits+1e-5).any():
            raise ValueError('Command exceeds recorded step cap')
        if data['coverage'][-1] < .90:
            raise ValueError('Success label contradicts physical terminal coverage')
        for key in ('points', 'tips', 'commands', 'planned_origins', 'command_step_limits',
                    'poses', 'coverage', 'goal_points'):
            if not np.isfinite(data[key]).all():
                raise ValueError(f'Nonfinite {key}')
        return {'seed': seed, 'commands': count, 'validation': validation_seed(seed),
                'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def chunk(data, index, horizon=6):
    """Future supervision is six commanded targets that were actually executed."""
    if not 0 <= index < len(data['commands']):
        raise IndexError(index)
    valid = min(horizon, len(data['commands'])-index)
    targets = np.zeros((horizon, 3), np.float32)
    targets[:valid] = data['commands'][index:index+valid]
    return {'points': data['points'][index].copy(), 'point_mask': data['point_mask'][index].copy(),
            'goal_points': data['goal_points'].copy(), 'tip': data['tips'][index].copy(),
            'targets': targets, 'action_mask': np.arange(horizon) < valid}
