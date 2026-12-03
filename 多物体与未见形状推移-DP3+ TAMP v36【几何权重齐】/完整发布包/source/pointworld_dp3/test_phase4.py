"""Offline Phase 4 regressions; CPU only, no replay, sealed layouts or simulator.

Geometry protocol doubles cover rectangular parking/scheduling fixtures even on
Windows without RobotWin/Shapely. A* tests use the real NumPy grid planner.
Run: PYTHONPATH=source python -B -m unittest pointworld_dp3.test_phase4 -v
"""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointworld_dp3 import dataset, multi_object as multi, subgoal_planner as planner, train
from pointworld_dp3 import train_bystander_r6 as runner
from pointworld_dp3.common import CODEX_DEV16, HELD_OUT, ORDER, PROTECTED, TRAIN_SHAPES, atomic, file_sha256
from pointworld_dp3.test_phase3b import Pose


def corpus_data(n=12, width=40):
    data = {key: np.zeros(n, dtype=np.int64) for key in dataset.KEYS}
    data.update(state=np.ones((n, width), np.float32), held=np.arange(n) % 3 != 0,
                cloud=np.zeros((n, 8, 3), np.float32), goal=np.zeros((n, 8, 3), np.float32),
                target=np.zeros((n, 6, 3), np.float32), mask=np.ones((n, 6), bool), fine=np.arange(n) % 2)
    data['state'][:, 0] = np.linspace(.1, .9, n)
    if width >= 40:
        data['state'][::2, 35] = .60
    return data


class FixedModel:
    def __init__(self):
        self.calls = 0

    def loss(self, **batch):
        return torch.tensor(.125)

    def sample(self, cloud, goal, state, mask, count, generator):
        self.calls += 1
        chunks = torch.zeros((len(state), count, 6, 3))
        chunks[:, :, :, 0] = state[:, 0, None, None]
        # Different sample modes and generator use make determinism checks meaningful.
        chunks += .01 * torch.randn(chunks.shape, generator=generator)
        return chunks


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_crowded_validation_is_held_only_deterministic_and_capped(self):
        data = corpus_data(1500)
        a, b = train.Corpus(data, 'cpu'), train.Corpus(data, 'cpu')
        ids = a.bystander_validation.numpy()
        self.assertEqual(len(ids), 256)
        self.assertEqual(len(set(ids)), 256)
        self.assertTrue(data['held'][ids].all())
        self.assertTrue((data['state'][ids, 32:40].min(axis=1) < .80).all())
        np.testing.assert_array_equal(ids, b.bystander_validation.numpy())
        eligible = np.flatnonzero(data['held'] & (data['state'][:, 32:40].min(axis=1) < .80))
        np.testing.assert_array_equal(ids, np.random.default_rng(1701).permutation(eligible)[:256])
        self.assertEqual(len(train.Corpus(corpus_data(width=32), 'cpu').bystander_validation), 0)

    def test_blend_and_exact_legacy_formula(self):
        corpus = train.Corpus(corpus_data(), 'cpu')
        model = FixedModel()
        old = train.evaluate(model, corpus)
        calls = model.calls
        self.assertEqual(train.evaluate(FixedModel(), corpus, 0.0), old)
        self.assertNotIn('bystander_states', old)
        self.assertEqual(old['selection_mm'], .4 * old['coarse_modal_mm'] + .6 * old['fine_modal_mm'])
        with patch.object(train, 'modal_order', wraps=train.modal_order) as modal:
            new_model = FixedModel()
            new = train.evaluate(new_model, corpus, .35)
        self.assertEqual(new_model.calls, calls + 1)
        self.assertEqual(new['cells'], old['cells'])
        self.assertAlmostEqual(new['selection_mm'], .65 * old['selection_mm'] + .35 * new['bystander_modal_mm'])
        self.assertEqual(new['bystander_states'], len(corpus.bystander_validation))
        self.assertLessEqual(new['bystander_best_mm'], new['bystander_modal_mm'])
        radii = [c.args[1] for c in modal.call_args_list][-len(corpus.bystander_validation):]
        self.assertEqual(radii, [.005 if corpus.fine[i] else .011 for i in corpus.bystander_validation])

    def test_empty_crowded_and_single_phase_fallback(self):
        data = corpus_data()
        data['state'][:, 32:] = .80  # Strict inequality; equality is not crowded.
        data['fine'][:] = 1
        corpus = train.Corpus(data, 'cpu')
        old = train.evaluate(FixedModel(), corpus)
        self.assertEqual(old, train.evaluate(FixedModel(), corpus, .35))
        self.assertEqual(old['selection_mm'], old['fine_modal_mm'])

    def test_cli_recipe_and_actual_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'data.npz'
            np.savez(path, **corpus_data())
            for weight in (0., .35):
                output = root / str(weight)
                argv = ['train', '--data', str(path), '--output', str(output), '--steps', '1', '--width', '32',
                        '--depth', '1', '--cloud-points', '8', '--tip-knn', '4', '--device', 'cpu', '--threads', '1',
                        '--bystander-val-weight', str(weight)]
                with patch.object(sys, 'argv', argv), patch('builtins.print'):
                    train.main()
                    train.main()
                saved = json.loads((output / 'recipe.json').read_text())['recipe']
                if weight:
                    self.assertEqual(saved['bystander_val_weight'], weight)
                    self.assertIn('bystander_modal_mm', json.loads((output / 'best.json').read_text()))
                else:
                    self.assertNotIn('bystander_val_weight', saved)


class Box:
    """Exact axis-aligned square fixtures; never used by production code."""
    def __init__(self, bounds):
        self.lo, self.hi = np.array(bounds[:2]), np.array(bounds[2:])

    def buffer(self, amount):
        return Box([*(self.lo - amount), *(self.hi + amount)])

    def contains(self, other):
        return bool((other.lo > self.lo).all() and (other.hi < self.hi).all())

    def distance(self, other):
        return float(np.linalg.norm(np.maximum(0, np.maximum(self.lo - other.hi, other.lo - self.hi))))

    def intersects(self, other):
        return other.intersects(self) if isinstance(other, Corridor) else self.distance(other) == 0


class Corridor:
    def __init__(self, points, radius=0.):
        self.a, self.b = np.array(points[0]), np.array(points[1])
        self.radius = radius

    def buffer(self, radius):
        return Corridor([self.a, self.b], radius)

    def intersects(self, box):
        # All scheduler fixtures have horizontal/vertical corridors. Rectangular
        # buffers give exact intersection decisions for these non-tangent fixtures.
        return Box([*(np.minimum(self.a, self.b) - self.radius),
                    *(np.maximum(self.a, self.b) + self.radius)]).intersects(box)


def geometry_doubles():
    def footprint(shape, xy, yaw):
        xy = np.array(xy)
        return Box([*(xy - .018), *(xy + .018)])
    return patch.dict(sys.modules, {
        'shapely': ModuleType('shapely'), 'shapely.geometry': SimpleNamespace(LineString=Corridor),
        'pointworld_robotwin_train': ModuleType('pointworld_robotwin_train'),
        'pointworld_robotwin_train.shapes': SimpleNamespace(TABLE_REGION=Box([-.30, -.34, .30, .23]), footprint=footprint),
        'pointworld_robotwin_v2': ModuleType('pointworld_robotwin_v2'),
        'pointworld_robotwin_v2.geometry': SimpleNamespace(Pose=Pose),
    })


class PlannerTests(unittest.TestCase):
    def test_front_route_and_legacy_default(self):
        bys = [np.array([[x, y] for x in np.linspace(-.025, .025, 7) for y in np.linspace(.035, .085, 7)])]
        start, goal = np.array([-.18, .06]), np.array([.18, .06])
        new = planner.plan_obstacle_free_waypoints(start, goal, .048, bys, avoid_back_edge=True)
        self.assertGreater(len(new), 1)
        self.assertLess(max(p[1] for p in new), .132)
        self.assertLess(min(p[1] for p in new), .035)
        for a, b in zip([start] + new, new):
            self.assertTrue(planner._segment_clear(a, b, bys[0], .048 + .008))
        np.testing.assert_array_equal(planner.plan_obstacle_free_waypoints(start, goal, .048, bys),
                                      planner.plan_obstacle_free_waypoints(start, goal, .048, bys, avoid_back_edge=False))

    def test_relaxed_corridor_and_back_wall_endpoints(self):
        bys = [np.column_stack([np.zeros(90), np.linspace(-.31, .10, 90)])]
        path = planner.plan_obstacle_free_waypoints([-.18, .03], [.18, .03], .035, bys, avoid_back_edge=True)
        self.assertGreater(max(p[1] for p in path), .132)  # Only the uncapped fallback can cross.
        self.assertLessEqual(max(p[1] for p in path), .18)
        np.testing.assert_array_equal(path[-1], [.18, .03])
        near_back = planner.plan_obstacle_free_waypoints([-.16, .16], [.16, .16], .035,
                                                        [np.array([[0., .16]])], avoid_back_edge=True)
        self.assertGreater(len(near_back), 1)
        np.testing.assert_array_equal(near_back[-1], [.16, .16])

    def test_parking_prefers_interior_and_subgoal_forwards_flag(self):
        poses = [Pose([.0, .15]), Pose([.16, .0])]
        geometries = [SimpleNamespace(shape='square', polygon=np.array([[-.018, -.018], [.018, .018]]), symmetry=4)] * 2
        targets = [('square', Pose([-.16, -.14])), ('square', Pose([.16, -.14]))]
        with geometry_doubles():
            park = planner.find_temporary_parking_pose(0, poses, geometries, targets, prefer_interior=True)
            self.assertIsNotNone(park)
            self.assertLessEqual(park.xy[1], .105)
            with patch.object(planner, 'plan_obstacle_free_waypoints', return_value=[targets[0][1].xy]) as plan:
                planner.compute_active_subgoal(poses[0], targets[0][1], geometries[0], [], avoid_back_edge=True)
            self.assertTrue(plan.call_args.kwargs['avoid_back_edge'])


class ControllerTests(unittest.TestCase):
    def test_deadlock_path_initializes_relaxed_swept_each_step(self):
        # Execute the real initialization and queue branch without a simulator.
        tree = ast.parse(Path(multi.__file__).read_text(encoding='utf-8'))
        queue = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                     and isinstance(node.test, ast.Name) and node.test.id == 'deadlock_queue')
        body = next(node.body for node in ast.walk(tree)
                    if isinstance(getattr(node, 'body', None), list) and queue in node.body)
        start = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'chosen_path' for t in node.targets))
        code = compile(ast.Module(body=body[start:body.index(queue) + 1], type_ignores=[]),
                       multi.__file__, 'exec')
        for stale in (None, True):
            with self.subTest(previous_relaxed_swept=stale):
                state = dict(np=np, phase_a_transfer=False, shield=None, stall_recovery=False,
                             escape_mode='fine_micro', commands=1, tip=np.zeros(3, np.float32),
                             deadlock_queue=[np.ones(3, np.float32)], front_floor=0., rear_limit=1.,
                             lateral=1., obs_pose=object(), geom=object(), final_goal=object(),
                             workspace_path_safe=lambda *args: True, row={'micro_recoveries': 0})
                if stale is not None:
                    state['relaxed_swept'] = stale
                exec(code, state)
                self.assertIs(state['relaxed_swept'], False)
                self.assertEqual(state['chosen_k'], -2)
                self.assertEqual(state['deadlock_queue'], [])
                np.testing.assert_array_equal(state['chosen_path'], [np.zeros(3), np.ones(3)])

    def test_parking_back_edge_stagnation_v28_and_legacy(self):
        tree = ast.parse(Path(multi.__file__).read_text(encoding='utf-8'))
        counter = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                       and isinstance(node.test, ast.BoolOp)
                       and any(isinstance(n, ast.Name) and n.id == 'parking_target'
                               for n in ast.walk(node.test))
                       and any(isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)
                               and n.target.id == 'no_y_escape' for n in ast.walk(node)))
        code = compile(ast.Module(body=[counter], type_ignores=[]), multi.__file__, 'exec')
        for v28 in (False, True):
            for parking in (None, object()):
                for subgoal, back_edge, y_drop in ((True, True, .001), (False, True, .001),
                                                  (True, False, .001), (True, True, .008),
                                                  (True, True, None)):
                    with self.subTest(v28=v28, parking=parking is not None,
                                      subgoal=subgoal, back_edge=back_edge, y_drop=y_drop):
                        state = dict(use_subgoal=subgoal, parking_target=parking, unified_v28=v28,
                                     back_edge=back_edge, y_drop_prev=y_drop, no_y_escape=2)
                        exec(code, state)
                        expected = 3 if (subgoal and back_edge and (parking is None or v28)
                                         and y_drop is not None and y_drop < .008) else 0
                        self.assertEqual(state['no_y_escape'], expected)

    def test_v28_routing_and_legacy_triangle_override(self):
        general, triangle, edge, bys = object(), object(), object(), object()
        pose = Pose([0., -.10])
        def route(shape='square', clearance=.65, streak=0, random=False, n=2):
            return multi.select_active_student(general, triangle, edge, SimpleNamespace(shape=shape), pose, pose, random,
                                               bystander_student=bys, unified_v28=True,
                                               sample={'state': np.r_[np.ones(32), np.full(8, clearance)]},
                                               swept_veto_streak=streak, n_objects=n)
        self.assertIs(route(), general)
        self.assertIs(route('triangle', .60, random=True, n=3), triangle)
        self.assertIs(route(clearance=.45), bys)
        self.assertIs(route(clearance=.65, streak=1), bys)
        self.assertIs(route('triangle', .60, streak=1), bys)
        self.assertIs(route('triangle', .76, streak=1), triangle)
        self.assertIs(route(clearance=.60, n=3), bys)
        self.assertIs(route(clearance=.65, random=True), edge)
        self.assertIs(route(clearance=.85, streak=1), general)
        self.assertIs(multi.select_active_student(general, triangle, edge, SimpleNamespace(shape='triangle'), pose, pose,
                                                  False, bystander_student=bys, near_bystander=True), bys)
        self.assertIs(multi.select_active_student(general, triangle, edge, SimpleNamespace(shape='triangle'), pose, pose,
                                                  False, bystander_student=bys, near_bystander=True,
                                                  triangle_bystander_override=False), triangle)

    def test_confirmation_and_short_rear_guard(self):
        for shape in ORDER:
            wide = shape in ('rectangle', 'cross')
            self.assertEqual(multi.confirmation_threshold(shape, unified_v28=True), .938 if wide else .932)
            self.assertEqual(multi.confirmation_threshold(shape, unified_v28=True, plenty_budget=False), .925 if wide else .918)
        self.assertFalse(multi.short_rear_pull_allowed(.042, .107, .02, .8, 20, 20))
        self.assertTrue(multi.short_rear_pull_allowed(.095, .150, .06, .8, 5, 0))
        self.assertTrue(multi.short_rear_pull_allowed(.095, .150, .06, .8, 0, 6))
        for args in ((.081, .15, .06, .8, 8, 8), (.095, .137, .06, .8, 8, 8),
                     (.095, .15, .09, .8, 8, 8), (.095, .15, .06, .925, 8, 8), (.095, .15, .06, .8, 4, 5)):
            self.assertFalse(multi.short_rear_pull_allowed(*args))

    def test_topology_goal_corridor_and_current_blocker(self):
        geometries = [SimpleNamespace(shape='square')] * 2
        poses = [Pose([0., .10]), Pose([-.15, -.03])]
        targets = [('square', Pose([0., -.03])), ('square', Pose([.15, -.03]))]
        with geometry_doubles():
            # A has the shorter/easier push, but completing it would wall in B.
            self.assertEqual(multi.choose_next_object(poses, geometries, targets, [False, False]), 0)
            self.assertEqual(multi.choose_next_object(poses, geometries, targets, [False, False], unified_v28=True), 1)
            poses = [Pose([0., -.03]), Pose([-.15, -.03])]
            targets[0] = ('square', Pose([0., .10]))
            self.assertEqual(multi.choose_next_object(poses, geometries, targets, [False, False], unified_v28=True), 0)
            self.assertIsNone(multi.choose_next_object(poses, geometries, targets, [True, True], unified_v28=True))

    def test_cli_v28(self):
        args = multi.parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                                 '--seeds', '1', '--controller-preset', 'unified_v28'])
        self.assertTrue(args.rear_micro_pull and args.resilient_recovery and args.use_subgoal and args.adaptive_layout)


class RunnerTests(unittest.TestCase):
    def test_cli_and_manifest_hash(self):
        args = ['--base', 'base', '--phase2', 'phase2', '--phase3b', 'phase3b', '--output', 'phase4']
        self.assertEqual(runner.parse_args(args).stage, 'train')
        for stage in ('eval_random_dev', 'eval_final_blind'):
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                runner.parse_args(args + ['--stage', stage])
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            runner.parse_args(args[:-1] + ['base'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'manifest.json'
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                runner.read_manifest(path)
        path = Path(__file__).resolve().parents[2] / 'reports' / 'unrestricted-two-object-seeds.json'
        drawn, digest = runner.read_manifest(path)
        self.assertEqual(digest, runner.MANIFEST_SHA256)
        self.assertEqual(len(drawn['validation']), 60)

    def test_all_seed_and_shape_leaks_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'replay.npz'
            sealed = runner.archived_manifest()['validation'][0]
            for seed in (sealed, *CODEX_DEV16[:1], next(iter(PROTECTED)), 88100000, 88899999,
                         88803000, 88803023, 88803100, 88803107, 88803114):
                np.savez(path, seed=[seed], shape=[0])
                with self.assertRaisesRegex(ValueError, 'Reserved'):
                    runner.audit_datasets([path], clean_replay=True)
            np.savez(path, seed=[89400001], shape=[7])
            with self.assertRaisesRegex(ValueError, 'shape'):
                runner.audit_datasets([path], clean_replay=True)
            np.savez(path, seed=[89400001], shape=[0])
            self.assertEqual(runner.audit_datasets([path], clean_replay=True), [str(path)])
            np.savez(path, shape=[0])
            with self.assertRaisesRegex(ValueError, 'Missing seed'):
                runner.audit_datasets([path])

    def test_blind_plan_is_deterministic_116_and_held_out(self):
        # Synthetic sealed IDs: no simulator/layout calls and no actual sealed seed use.
        drawn = dict(validation=list(range(100_000_000, 100_000_060)))
        plan = runner.make_blind_plan(drawn)
        self.assertEqual(plan, runner.make_blind_plan(drawn))
        self.assertEqual(sum(len(c['seeds']) for c in plan.values()), 116)
        self.assertEqual(plan['multi-random-n3-indep-4a']['seeds'], plan['multi-random-n3-indep-geo']['seeds'])
        held = plan['multi-random-n3-held-out-4a']['seeds']
        self.assertEqual(len(set(held)), 8)
        self.assertTrue(set(held) <= runner.INDEPENDENT_SEEDS)
        for seed in held:
            self.assertTrue(set(np.random.default_rng(seed).choice(ORDER, 3, replace=False)) & set(HELD_OUT))
        self.assertEqual(tuple(plan['unrestricted-validation-n2-4a']['shape_pool']), ORDER)

    def test_jobs_recipes_paths_and_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, output = [Path(tmp) / name for name in ('base', 'p2', 'p3', 'output')]
            warm = Path(tmp) / 'warm.pt'
            warm.write_bytes(b'warm')
            q = SimpleNamespace(root=output, base=lambda: ['python', '-m'])
            for name, spec in runner.MODELS.items():
                job = runner.train_job(q, name, [Path('replay')], warm, 'fingerprint')
                command = job['command']
                self.assertEqual((job['kind'], job['exclusive']), ('gpu', True))
                for flag, value in (('--steps', str(spec['steps'])), ('--lr', spec['lr']),
                                    ('--bystander-val-weight', '.35'), ('--state-dim', '40')):
                    self.assertAlmostEqual(float(command[command.index(flag) + 1]), float(value))
                self.assertFalse(job['done']())
                folder = output / 'policies' / name
                folder.mkdir(parents=True)
                for filename in ('best.pt', 'best.json'):
                    (folder / filename).write_text('{}')
                (folder / 'state').write_text('complete')
                atomic(folder / 'recipe.json', dict(recipe={}, data_sha256='wrong'))
                with self.assertRaisesRegex(ValueError, 'recipe changed'):
                    job['done']()
            paths = runner.resolve_policy_paths(base, p2, p3, output, runner.BYSTANDER_R6)
            self.assertEqual([p.parents[2] for p in paths], [output, output, p3, p2, base, base])

    def test_dev_gates_fail_closed_and_pin_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, weights = Path(tmp), {'policy': {'sha256': 'same'}}
            for stage, counts in (('eval_normal', (88, 88)), ('eval_random_dev', (24, 48, 24))):
                plan, results = {}, {}
                for index, count in enumerate(counts):
                    tag = str(index)
                    plan[tag] = dict(n_objects=index + 2 if index < 2 else 2, seeds=list(range(count)),
                                     unrestricted_layout=index == 2)
                    results[tag] = dict(episodes=count, successes=count, errors=0)
                atomic(root / 'reports' / f'phase4-{stage}.json', dict(phase='complete', stage=stage,
                    controller=runner.CONTROLLER, weights=weights, plan=plan, results=results,
                    seed_manifest_sha256=runner.MANIFEST_SHA256))
            self.assertEqual(len(runner.require_dev_gates(root, weights)), 2)
            with self.assertRaisesRegex(ValueError, 'identity'):
                runner.require_dev_gates(root, {'policy': {'sha256': 'changed'}})
            path = root / 'reports' / 'phase4-eval_random_dev.json'
            report = json.loads(path.read_text())
            report['results']['2']['successes'] = 21
            atomic(path, report)
            with self.assertRaisesRegex(ValueError, '90%'):
                runner.require_dev_gates(root, weights)

    def test_evaluation_routes_sha_and_blind_guard_before_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, output = [Path(tmp) / n for n in ('base', 'p2', 'p3', 'output')]
            for names in runner.SPECS.values():
                for name, path in zip(names, runner.resolve_policy_paths(base, p2, p3, output, names)):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(name.encode())
            shield = Path(tmp) / 'shield.pt'
            shield.write_bytes(b'shield')
            q = SimpleNamespace(root=output, config={'seed_block': 0, 'checkpoint_4a': str(shield), 'delta_4a': str(shield)})
            commands, corrupt = [], False
            def jobs(queue, tag, case, shard):
                folder = output / tag
                command = ['--policy', 'placeholder']
                commands.append(command)
                return [folder], [dict(command=command, folder=folder, case=case)]
            def require(jobs, label):
                for job in jobs:
                    cmd = job['command']
                    row = dict(controller_version=cmd[cmd.index('--controller-preset')+1])
                    for key in runner.SPECS:
                        ps = cmd[cmd.index('--' + key.replace('_', '-'))+1].split(',')
                        row[key + '_sha256'] = '+'.join(file_sha256(Path(p)) for p in ps)
                    if corrupt:
                        row['bystander_policy_sha256'] = 'wrong'
                    trial = job['folder'] / 'multi2-42' / 'trial.json'
                    trial.parent.mkdir(parents=True, exist_ok=True)
                    trial.write_text(json.dumps(row))
            q.require = require
            fake_phase1 = SimpleNamespace(UNRESTRICTED_DISTRIBUTION='unrestricted-table-v1',
                make_phase1_plan=lambda *a: {'case': dict(n_objects=2, seeds=[42])})
            fake_suite = SimpleNamespace(multi_jobs=jobs, collect=lambda *a: dict(episodes=1, successes=1))
            with patch.dict(sys.modules, {'pointworld_dp3.eval_multi_phase1': fake_phase1,
                                          'pointworld_dp3.evaluate_push_t_suite': fake_suite}), \
                    patch.object(runner, 'prepare'), patch.object(runner, 'audit_datasets', return_value=['audit']), \
                    patch.object(runner, 'replay_datasets', return_value=[]):
                runner.evaluate(q, base, p2, p3, 'eval_normal')
                report = json.loads((output / 'reports' / 'phase4-eval_normal.json').read_text())
                self.assertEqual(report['controller'], 'unified_v28')
                self.assertIn(str(base / 'policies' / 'G-v4-r0' / 'best.pt'), commands[-1][1].split(','))
                corrupt = True
                with self.assertRaisesRegex(ValueError, 'checkpoints'):
                    runner.evaluate(q, base, p2, p3, 'eval_normal')
                before = len(commands)
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    runner.evaluate(q, base, p2, p3, 'eval_final_blind')
                with patch.object(runner, 'require_dev_gates', side_effect=ValueError('below 90%')), \
                        patch.object(runner, 'make_blind_plan') as blind:
                    with self.assertRaisesRegex(ValueError, '90%'):
                        runner.evaluate(q, base, p2, p3, 'eval_final_blind', runner.archived_manifest(), runner.MANIFEST_SHA256)
                    blind.assert_not_called()
                self.assertEqual(len(commands), before)

    def test_single_regression_resolves_policies_before_writing_resumable_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, output = [Path(tmp) / n for n in ('base', 'p2', 'p3', 'output')]
            for names in (runner.GENERAL, runner.EDGE_TRIANGLE):
                for name, path in zip(names, runner.resolve_policy_paths(base, p2, p3, output, names)):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(name.encode())
            calls = []
            def rollouts(name, shape, rows, shard, **spec):
                folder = output / name / shape
                path = folder / 'spec.json'
                value = dict(spec, episodes=rows)
                if path.exists():
                    self.assertEqual(json.loads(path.read_text()), value)
                atomic(path, value)
                calls.append((name, spec['policy']))
                return SimpleNamespace(folders=[folder], jobs=[])
            def random_jobs(q, prefix, tag, shape, seeds, **kwargs):
                calls.append((prefix + '/' + tag, kwargs['policy']))
                return [output / prefix / tag], []
            q = SimpleNamespace(root=output, config={'seed_block': 0}, rollouts=rollouts, require=lambda *a: None)
            cases = {mode: dict(kind='single', mode=mode, shape='triangle' if mode == 'random' else 'square',
                               seeds=[42], samples=84) for mode in ('normal', 'random')}
            suite = SimpleNamespace(make_plan=lambda b: cases, collect=lambda *a: dict(episodes=1))
            pipeline = SimpleNamespace(sharded_single_jobs=random_jobs)
            with patch.dict(sys.modules, {'pointworld_dp3.evaluate_push_t_suite': suite,
                                          'pointworld_dp3.final_fullrand_pipeline': pipeline}), \
                    patch.object(runner, 'prepare'), patch.object(runner, 'audit_datasets', return_value=['audit']), \
                    patch.object(runner, 'replay_datasets', return_value=[]):
                runner.evaluate_single(q, base, p2, p3)
                runner.evaluate_single(q, base, p2, p3)
            self.assertEqual(calls[:2], calls[2:])
            self.assertTrue(calls[0][0].startswith('phase4-single-normal/'))
            self.assertIn(str(base / 'policies' / 'G-v3-r0' / 'best.pt'), calls[0][1])
            self.assertIn(str(p2 / 'policies' / 'G-multi-edge-r4a' / 'best.pt'), calls[1][1])


if __name__ == '__main__':
    unittest.main()
