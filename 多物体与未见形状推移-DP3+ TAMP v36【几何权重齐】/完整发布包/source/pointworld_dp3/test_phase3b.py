"""CPU-only Phase 3b feature, checkpoint, routing, and seed-isolation regressions.

Run: PYTHONPATH=source python -B -m unittest pointworld_dp3.test_phase3b -v
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointworld_dp3 import dataset
from pointworld_dp3 import bystander_collect as collector
from pointworld_dp3.bystander_collect import bystander_drift_mm, safe_prefix, validate_episode
from pointworld_dp3.common import CODEX_DEV16, PROTECTED, TRAIN_SHAPES
from pointworld_dp3.features import (
    Memory, bystander_sector_clearances, make_sample, rotation, state_vector,
)
from pointworld_dp3.multi_object import parse_args, select_active_student
from pointworld_dp3.policy import ChunkPolicy, PolicyConfig
from pointworld_dp3.rollout import Student
from pointworld_dp3.train import Corpus, adapt_state_weights, apply_symmetry_augmentation
from pointworld_dp3 import train_bystander_r5 as training
from pointworld_dp3 import train


class Pose:
    def __init__(self, xy=(0., 0.), yaw=0.):
        self.xy, self.yaw = np.asarray(xy), yaw

    def local(self, points):
        return (np.asarray(points) - self.xy) @ rotation(self.yaw)

    def world(self, points):
        return np.asarray(points) @ rotation(self.yaw).T + self.xy


class Geometry:
    shape, symmetry = 'square', 4
    polygon = np.array([[-.02, -.02], [.02, -.02], [.02, .02], [-.02, .02]])
    edges = np.roll(polygon, -1, axis=0) - polygon
    edge_sq = (edges ** 2).sum(-1)
    samples = np.tile(polygon, (64, 1))

    def distance(self, xy):
        d = np.abs(xy) - .02
        return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0)


class Phase3bTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rgbd_sector_clearance_and_se2(self):
        geom, pose = Geometry(), Pose()
        for bys in (None, [], [np.empty((0, 3))]):
            np.testing.assert_array_equal(bystander_sector_clearances(geom, pose, bys), np.ones(8))
        local = np.array([[.055, .001], [.18, .0], [0., -.09], [-.08, -.08]])
        bys = [np.column_stack([local, np.full(4, .77)])]
        result = bystander_sector_clearances(geom, pose, bys)
        self.assertAlmostEqual(float(result[0]), .035 / .14, places=6)
        self.assertEqual(result[2], 1.)
        for angle in (.37, -2.3, np.pi / 2):
            moved = Pose((.123, -.076), angle)
            points = np.column_stack([moved.world(local), np.full(4, .77)])
            np.testing.assert_allclose(result, bystander_sector_clearances(geom, moved, [points]), atol=1e-7)
        self.assertEqual(bystander_sector_clearances(geom, pose, [np.array([[.01, 0., .77]])])[0], 0.)

    def test_legacy_sample_is_exact_and_new_state_is_float32(self):
        geom, pose, goal, tip = Geometry(), Pose(), Pose((.05, 0.)), np.array([-.04, 0., .755])
        info = dict(coverage=.3, fine=False, commands=6, fine_step=.02, yaw_error=0.)
        memory = Memory(4)
        points = np.column_stack([geom.samples, np.full(256, .77)])
        args = (geom, goal, pose, tip, points, info, memory)
        old = make_sample(*args, np.random.default_rng(1))
        new = make_sample(*args, np.random.default_rng(1), include_bystander_sectors=True)
        np.testing.assert_array_equal(old['state'], state_vector(geom, goal, pose, tip, info, memory))
        for key in old:
            np.testing.assert_array_equal(old[key], new[key][:32] if key == 'state' else new[key])
        self.assertEqual(new['state'].shape, (40,))
        self.assertEqual(new['state'].dtype, np.float32)
        np.testing.assert_array_equal(new['state'][32:], np.ones(8))

    def test_exact_sector_symmetry(self):
        batch = dict(cloud=torch.zeros(3, 8, 3), goal=torch.zeros(3, 8, 3),
                     target=torch.zeros(3, 6, 3), state=torch.zeros(3, 40))
        batch['state'][:, 32:40] = torch.arange(8)
        with patch('torch.rand', return_value=torch.tensor([.26, .51, .76])):
            out = apply_symmetry_augmentation(batch, torch.tensor([4, 4, 4]), torch.Generator())
        for row, turns in enumerate((1, 2, 3)):
            self.assertTrue(torch.equal(out['state'][row, 32:40], torch.roll(torch.arange(8.), turns * 2)))
            self.assertEqual(float(out['state'][row, 32 + turns * 2]), 0.)
        with patch('torch.rand', return_value=torch.tensor([.51, .51, .51])):
            out = apply_symmetry_augmentation(batch, torch.tensor([3, 3, 3]), torch.Generator())
        self.assertTrue(torch.equal(out['state'][:, 32:40], torch.roll(batch['state'][:, 32:40], 4, -1)))

    def test_zero_init_checkpoint_outputs_bit_identical(self):
        torch.manual_seed(18101)
        config = dict(width=64, depth=1, cloud_points=16, tip_knn=4, integration_steps=2)
        legacy = ChunkPolicy(PolicyConfig(state_dim=32, **config)).eval()
        expanded = ChunkPolicy(PolicyConfig(state_dim=40, **config)).eval()
        saved = dict(model=copy.deepcopy(legacy.state_dict()), ema=copy.deepcopy(legacy.state_dict()))
        for key in ('model', 'ema'):
            adapted = adapt_state_weights(saved[key], 40)
            self.assertTrue(torch.equal(adapted['state_mlp.0.weight'][:, :32], saved[key]['state_mlp.0.weight']))
            self.assertEqual(int(torch.count_nonzero(adapted['state_mlp.0.weight'][:, 32:])), 0)
            expanded.load_state_dict(adapted)
            for size in (1, 2, 7):
                cloud, goal = torch.randn(size, 16, 3), torch.randn(size, 16, 3)
                state = torch.randn(size, 32)
                state40 = torch.cat([state, torch.randn(size, 8)], -1)
                mask = torch.ones(size, 6, dtype=torch.bool)
                a = legacy.sample(cloud, goal, state, mask, count=2, generator=torch.Generator().manual_seed(5))
                b = expanded.sample(cloud, goal, state40, mask, count=2, generator=torch.Generator().manual_seed(5))
                self.assertTrue(torch.equal(a, b))

    def test_mixed_ensemble_all_branches(self):
        calls = []
        class Model:
            def __init__(self, width):
                self.config = SimpleNamespace(state_dim=width)

            def sample(self, cloud, goal, state, mask, count, generator):
                self_outer.assertEqual(state.shape, (1, self.config.state_dim))
                calls.append(state.clone())
                return torch.zeros(1, count, 6, 3)
        self_outer = self
        student = Student.__new__(Student)
        student.torch, student.samples = torch, 16
        for models in ([Model(32), Model(40)], [Model(40)], [Model(32)]):
            student.models = models
            for width in (32, 40):
                row = dict(state=np.arange(width, dtype=np.float32), cloud=np.zeros((16, 3)), goal=np.zeros((16, 3)))
                for index in (None, 0, 1):
                    calls.clear()
                    result = student.chunks(row, 6, torch.Generator(), model_idx=index)
                    self.assertEqual(result.shape[1:], (6, 3))
                    for state in calls:
                        np.testing.assert_array_equal(state[0, :32], row['state'][:32])
                        if state.shape[-1] == 40:
                            np.testing.assert_array_equal(state[0, 32:], np.ones(8) if width == 32 else row['state'][32:])

    def test_real_mixed_ensemble(self):
        student = Student.__new__(Student)
        student.torch, student.samples = torch, 8
        student.models = [ChunkPolicy(PolicyConfig(state_dim=w, width=32, depth=1, cloud_points=8,
                                                   tip_knn=4, integration_steps=1)).eval() for w in (32, 40)]
        for width in (32, 40):
            result = student.chunks(dict(state=np.ones(width), cloud=np.zeros((8, 3)), goal=np.zeros((8, 3))),
                                    3, torch.Generator().manual_seed(1))
            self.assertEqual(result.shape, (16, 6, 3))
            self.assertTrue(np.isfinite(result).all())

    def test_dataset_padding_and_bystander_weight(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for width in (32, 40):
                part = {k: np.zeros(2, dtype=np.int64) for k in dataset.KEYS}
                part.update(state=np.ones((2, width), np.float32), held=np.array([False, True]),
                            cloud=np.zeros((2, 8, 3)), goal=np.zeros((2, 8, 3)),
                            target=np.zeros((2, 6, 3)), mask=np.ones((2, 6), bool))
                if width == 40:
                    part['state'][:, 32] = .3
                path = Path(folder) / f'{width}.npz'
                np.savez(path, **part)
                paths.append(path)
            data = dataset.load(paths)
            np.testing.assert_array_equal(data['state'][:2, 32:], np.ones((2, 8)))
            self.assertEqual(data['state'].shape, (4, 40))
            self.assertEqual(dataset.load(paths[:1], state_dim=40)['state'].shape, (2, 40))
            self.assertEqual(dataset.load(paths[:1])['state'].shape, (2, 32))
            plain = Corpus(data, 'cpu')
            weighted = Corpus(data, 'cpu', bystander_weight=2.8)
            np.testing.assert_allclose(weighted.sample_weight / plain.sample_weight, [1., 1., 2.8, 2.8])
            np.testing.assert_allclose(weighted.weights / plain.weights, [1., 2.])

    def test_v27_policy_routing_and_parser(self):
        general, triangle, edge, bystander = (object() for _ in range(4))
        args = (general, triangle, edge, SimpleNamespace(shape='triangle'), Pose(), Pose(), False)
        self.assertIs(select_active_student(*args), triangle)
        self.assertIs(select_active_student(*args, bystander, True), bystander)
        self.assertIs(select_active_student(*args, bystander, False), triangle)
        args = (general, triangle, edge, SimpleNamespace(shape='square'), Pose(), Pose(), False)
        self.assertIs(select_active_student(*args, bystander, False), general)
        self.assertIs(select_active_student(*args, bystander, True), bystander)
        args = (*args[:4], Pose((.24, 0.)), Pose(), False)
        self.assertIs(select_active_student(*args, bystander, False), edge)
        parsed = parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                             '--seeds', '89400000', '--controller-preset', 'unified_v27', '--bystander-policy', 'b'])
        self.assertTrue(parsed.use_subgoal and parsed.adaptive_layout and parsed.rear_micro_pull)
        self.assertEqual(parsed.bystander_policy, 'b')

    def test_seed_allocation_and_rejection(self):
        plan = training.training_plan()
        pairs, reserved = training.audit_training_seeds(plan)
        self.assertEqual(len(pairs), 560)
        self.assertEqual(set(plan), set(TRAIN_SHAPES))
        self.assertFalse(set(pairs) & (set(PROTECTED) | set(CODEX_DEV16) | reserved))
        self.assertFalse(any(88100000 <= s <= 88899999 or 89100000 <= s <= 89299999 for s in pairs))
        for i, shape in enumerate(TRAIN_SHAPES):
            self.assertEqual([e['seed'] for e in plan[shape]][:40], list(range(89400000 + i * 1000, 89400040 + i * 1000)))
            self.assertEqual([e['seed'] for e in plan[shape]][40:], list(range(89500000 + i * 1000, 89500040 + i * 1000)))
        invalid = copy.deepcopy(plan)
        invalid['T'][0]['seed'] = invalid['T'][1]['seed']
        with self.assertRaises(ValueError):
            training.audit_training_seeds(invalid)
        for shape, seed in (('hexagon', 89400000), ('T', 89100000), ('T', next(iter(PROTECTED)))):
            with self.assertRaises(ValueError):
                validate_episode(shape, dict(seed=seed, n_objects=2, mode='regular'))

    def test_teacher_disturbance_catches_yaw_and_safety_veto(self):
        initial = np.tile(np.eye(4), (2, 1, 1))
        after = initial.copy()
        after[1, 0, 3] = .007
        self.assertAlmostEqual(bystander_drift_mm(initial, after, [Geometry(), Geometry()]), 7.)
        after = initial.copy()
        after[1, :2, :2] = rotation(.4)
        self.assertGreater(bystander_drift_mm(initial, after, [Geometry(), Geometry()]), 6.)
        path = np.array([[.05, 0., .755], [.06, 0., .755]])
        env = SimpleNamespace(path_costs=lambda paths: np.zeros(len(paths)))
        with patch.dict(sys.modules, {'pointworld_robotwin_v2.geometry': SimpleNamespace(Pose=Pose)}):
            self.assertTrue(safe_prefix(path, Pose(), Geometry(), [], 1, env))
            self.assertFalse(safe_prefix(path, Pose(), Geometry(), [np.array([[.06, 0., .755]])], 1, env))

    def test_collector_labels_and_success_only_merge(self):
        # Exercise the real collector loop and merge with a deterministic physics double.
        # The first step has a permitted 7mm episode bump, so only the second label survives.
        class Env:
            def __init__(self):
                self.matrices = np.tile(np.eye(4), (2, 1, 1))
                self.tip = np.array([-.06, 0., .755])
                self.moves = 0
                self.actors = [SimpleNamespace(per_scene_id=i) for i in range(2)]
                self.articulation = SimpleNamespace(get_root_pose=lambda: SimpleNamespace(
                    to_transformation_matrix=lambda: np.eye(4)))

            def poses(self):
                return self.matrices.copy()

            def setup(self, *args):
                pass

            def position_pusher(self, *args):
                pass

            def tip_position(self):
                return self.tip.copy()

            def capture_clip(self, *args):
                return None

            def move_tip(self, target, duration):
                self.moves += 1
                self.tip = target.copy()
                if self.moves == 1:
                    self.matrices[1, 0, 3] += .007
                return True

            def settle(self):
                pass

            def close(self):
                pass

        geom, env = Geometry(), Env()
        geom.fit = lambda points, previous: Pose()
        teacher = SimpleNamespace(dynamics=SimpleNamespace(observe=lambda *args: None),
                                  advance=lambda executed: None)
        teacher.plan = lambda tip, *args: (
            np.stack([tip + [i * .001, 0., 0.] for i in range(4)]), None,
            dict(execution_commands=3, selected=dict(teacher_prefix_valid=True)))
        points = np.column_stack([geom.samples, np.full(256, .77)])
        scene = dict(top_points=points, points=points, object_mask=np.ones(256, bool),
                     bystanders=[np.array([[.08, 0., .77]])])
        modules = {
            'pointworld_robotwin_train.benchmark': SimpleNamespace(rgbd_scene=lambda *args, **kwargs: scene),
            'pointworld_robotwin_train.geometry': SimpleNamespace(Geometry=lambda shape: geom),
            'pointworld_robotwin_v2.control_contract': SimpleNamespace(contract=lambda profile: object()),
        }
        episode = dict(seed=89400000, n_objects=2, mode='regular')
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules), \
                patch.object(collector, 'generate_bystander_layout', return_value=(
                    [('T', np.zeros(2), 0.), ('L', np.ones(2) * .1, 0.)],
                    [('T', Pose()), ('L', Pose())], np.zeros(2))), \
                patch.object(collector, 'compute_active_subgoal', return_value=(Pose(), True, {})), \
                patch.object(collector, 'build_teacher', return_value=teacher), \
                patch.object(collector, 'set_teacher_goal'), patch.object(collector, 'safe_prefix', return_value=True), \
                patch.object(collector, 'phase', return_value=dict(
                    coverage=.5, fine=False, fine_step=.02, commands=3, yaw_error=0.)), \
                patch('pointworld_dp3.multi_object.object_coverage', side_effect=[(.5, False, Pose()), (.95, True, Pose())]):
            root = Path(temporary)
            gripper = SimpleNamespace(world_points=lambda articulation: (points, points))
            row = collector.run_episode(lambda: env, root, gripper, 'T', episode, root, np.zeros((4, 2)))
            self.assertTrue(row['success'])
            self.assertEqual(row['minor_bumps'], 1)
            trial = root / 'T-89400000' / 'trial.json'
            trial.write_text(json.dumps(row))
            with np.load(trial.with_name('samples.npz')) as data:
                self.assertEqual(set(data.files), set(collector.SAMPLE_KEYS))
                self.assertEqual(data['state'].shape, (2, 40))
                np.testing.assert_array_equal(data['label_valid'], [False, True])
                self.assertLess(float(data['state'][0, 32]), 1.)
            result = dataset.merge_rollouts([root], root / 'merged.npz', 2, success_only=True)
            self.assertEqual(result['decisions'], 1)
            self.assertEqual(result['dropped_invalid_teacher_prefixes'], 1)

    def test_pipeline_routes_all_four_ensembles_and_verifies_sha(self):
        with tempfile.TemporaryDirectory() as temporary:
            base, phase2, output = [Path(temporary) / name for name in ('base', 'phase2', 'output')]
            specs = dict(policy=('general',), edge_policy=training.EDGE_GENERAL,
                         triangle_policy=training.EDGE_TRIANGLE, bystander_policy=training.BYSTANDER)
            paths = {key: training.resolve_policy_paths(base, phase2, output, names) for key, names in specs.items()}
            for group in paths.values():
                for path in group:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(str(path).encode())
            shield = base / 'shield.pt'
            shield.write_bytes(b'shield')
            q = SimpleNamespace(root=output, config=dict(seed_block=0, checkpoint_4a=str(shield), delta_4a=str(shield)))
            commands, corrupt = [], False

            def jobs(q, tag, case, shard):
                folder = output / tag
                command = ['--policy', 'placeholder']
                commands.append(command)
                return [folder], [dict(command=command, folder=folder)]

            def require(jobs, stage):
                from pointworld_dp3.common import file_sha256
                for job in jobs:
                    command = job['command']
                    row = dict(controller_version=training.CONTROLLER)
                    for key in specs:
                        flag = '--' + key.replace('_', '-')
                        value = command[command.index(flag) + 1]
                        self.assertEqual(value, ','.join(map(str, paths[key])))
                        row[key + '_sha256'] = '+'.join(file_sha256(Path(p)) for p in value.split(','))
                    if corrupt:
                        row['bystander_policy_sha256'] = 'wrong'
                    trial = job['folder'] / 'multi2-42' / 'trial.json'
                    trial.parent.mkdir(parents=True, exist_ok=True)
                    trial.write_text(json.dumps(row))

            q.require = require
            phase1 = SimpleNamespace(UNRESTRICTED_DISTRIBUTION='unused', make_phase1_plan=lambda *args: {
                'case': dict(n_objects=2, seeds=[42])})
            suite = SimpleNamespace(GENERAL=specs['policy'], collect=lambda *args: dict(episodes=1), multi_jobs=jobs)
            with patch.dict(sys.modules, {'pointworld_dp3.eval_multi_phase1': phase1,
                                          'pointworld_dp3.evaluate_push_t_suite': suite}), \
                    patch.object(training, 'prepare'), patch.object(training, 'audit_datasets', return_value=['audited']):
                training.evaluate(q, base, phase2, 'eval_normal', None, None)
                self.assertTrue((output / 'reports' / 'phase3b-eval_normal.json').is_file())
                corrupt = True
                with self.assertRaisesRegex(ValueError, 'checkpoints'):
                    training.evaluate(q, base, phase2, 'eval_normal', None, None)

    def test_training_cli_warm_start_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = PolicyConfig(width=32, depth=1, cloud_points=8, tip_knn=4)
            legacy = ChunkPolicy(config)
            checkpoint = root / 'legacy.pt'
            torch.save(dict(model=legacy.state_dict(), ema=legacy.state_dict(), config=legacy.config_dict()), checkpoint)
            part = {k: np.zeros(2, dtype=np.int64) for k in dataset.KEYS}
            part.update(state=np.ones((2, 32), np.float32), held=np.array([False, True]),
                        cloud=np.zeros((2, 8, 3), np.float32), goal=np.zeros((2, 8, 3), np.float32),
                        target=np.zeros((2, 6, 3), np.float32), mask=np.ones((2, 6), bool))
            path = root / 'legacy-data.npz'
            np.savez(path, **part)
            argv = ['train', '--data', str(path), '--output', str(root / 'policy'), '--init', str(checkpoint),
                    '--state-dim', '40', '--bystander-weight', '2.2', '--steps', '1', '--width', '32',
                    '--depth', '1', '--cloud-points', '8', '--tip-knn', '4', '--device', 'cpu', '--threads', '1']
            with patch.object(sys, 'argv', argv), patch('builtins.print'):
                train.main()
                train.main()  # Actual last.pt resume must accept the new recipe fields.
            saved = torch.load(root / 'policy' / 'best.pt', map_location='cpu', weights_only=False)
            self.assertEqual(saved['config']['state_dim'], 40)
            self.assertEqual(saved['model']['state_mlp.0.weight'].shape, (128, 40))
            recipe = json.loads((root / 'policy' / 'recipe.json').read_text())['recipe']
            self.assertEqual(recipe['state_dim'], 40)
            self.assertEqual(recipe['bystander_weight'], 2.2)


if __name__ == '__main__':
    unittest.main()
