"""Deterministic Phase 10 regressions; no simulator, GPU, or sealed layout sampling.

On Windows use the same in-memory fcntl import stub as the earlier phase suites.
"""
import ast
from collections import Counter
import copy
import inspect
import itertools
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pointworld_dp3 import bystander_collect as collector, multi_object as multi
from pointworld_dp3 import train_bystander_r6 as r6, train_bystander_r7 as runner
from pointworld_dp3.common import CODEX_DEV16, HELD_OUT, ORDER, PROTECTED, TRAIN_SHAPES, atomic, file_sha256
from pointworld_dp3.dataset import KEYS
from pointworld_dp3.test_phase3b import Pose
from pointworld_dp3.test_phase4 import corpus_data, geometry_doubles
from pointworld_dp3.test_phase5 import assigns, episode_tree, execute


def call_branch(name):
    return next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                and any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == name
                        for x in ast.walk(n.test)))


class ParkingTests(unittest.TestCase):
    def fixture(self, **kwargs):
        return dict(active_idx=0, completed=[False, False, False], attempts=[0, 38, 38], budgets=[38] * 3,
                    observed_poses=[Pose([0., 0.]), Pose([.07, 0.]), Pose([-.05, 0.])],
                    geometries=[SimpleNamespace(shape='square')] * 3,
                    targets=[('square', Pose([.15, 0.]))] * 3, moved_blockers=set(),
                    yielded_objects={(0, 1), (0, 2)}, unified_v25=True, unified_v29=True) | kwargs

    def test_unfinished_requires_v34_severe_stall_and_directional_yield(self):
        with geometry_doubles():
            for enabled, severe in itertools.product((False, True), repeat=2):
                args = self.fixture(unified_v34=enabled, severe_stall=severe)
                expected = [2, 1] if enabled and severe else []
                self.assertEqual(multi.rank_override_blockers(**args), expected)
                self.assertEqual(multi.select_override_blocker(**args), expected[0] if expected else None)
            for yielded in (set(), {(1, 0), (2, 0)}):
                self.assertEqual(multi.rank_override_blockers(**self.fixture(
                    unified_v34=True, severe_stall=True, yielded_objects=yielded)), [])

    def test_completed_priority_legacy_budget_guard_and_moved_filter(self):
        with geometry_doubles():
            args = self.fixture(completed=[False, True, False], unified_v34=True, severe_stall=True)
            self.assertEqual(multi.rank_override_blockers(**args), [1])
            self.assertEqual(multi.rank_override_blockers(**(args | dict(unified_v29=False))), [2])
            self.assertEqual(multi.rank_override_blockers(**(args | dict(moved_blockers={1}))), [2])
            self.assertEqual(multi.rank_override_blockers(**(args | dict(moved_blockers={1, 2}))), [])
            # Without v25, legacy selection uses only the 35 mm proximity test.
            args = self.fixture(completed=[False, True, True], targets=[], unified_v25=False)
            self.assertEqual(multi.rank_override_blockers(**args), [1, 2])

    def test_nearest_ties_by_index_and_distant_unfinished_never_parked(self):
        with geometry_doubles():
            args = self.fixture(unified_v34=True, severe_stall=True,
                                observed_poses=[Pose(), Pose([.05, 0.]), Pose([-.05, 0.])])
            self.assertEqual(multi.rank_override_blockers(**args), [1, 2])
            args['observed_poses'][1:] = [Pose([-.2, .15]), Pose([-.2, -.15])]
            self.assertEqual(multi.rank_override_blockers(**args), [])

    def test_actual_parking_retries_later_completed_candidate(self):
        loop = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.For)
                    and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name)
                    and n.iter.func.id == 'rank_override_blockers')
        for enabled in (False, True):
            finder = Mock(side_effect=[None, Pose([-.15, -.15])])
            args = self.fixture(completed=[False, True, True])
            state = dict(vars(multi), **{k: v for k, v in args.items() if k != 'active_idx'},
                         a=0, unified_v34=enabled, unified_v28=True, macro_stall=8, anchor_stall=0,
                         swept_veto_streak=0, override_park=None, row={'blocker_parks': 0},
                         find_temporary_parking_pose=finder)
            with geometry_doubles():
                execute([loop], state)
            self.assertEqual([c.args[0] for c in finder.call_args_list], [1, 2])
            self.assertTrue(all(c.kwargs['prefer_interior'] for c in finder.call_args_list))
            self.assertEqual(state['override_park'][0], 2)
            self.assertEqual(state['budgets'][2], 50)
            self.assertEqual(state['moved_blockers'], {2})

    def test_actual_override_guard_parking_limits_and_stall_gate(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test).startswith('blocker_recovery and'))
        code = compile(ast.Expression(branch.test), multi.__file__, 'eval')
        base = dict(blocker_recovery=True, current_idx=0, completed=[False], parking_target=None,
                    deadlock_queue=[], anchor_stall=0, macro_stall=8, swept_veto_streak=0,
                    unified_v28=True, unified_v25=True, attempts=[0], budgets=[38])
        for enabled, n, limit in ((False, 2, 2), (False, 3, 3), (True, 2, 3), (True, 3, 4)):
            for parks in (limit - 1, limit):
                self.assertEqual(eval(code, base | dict(unified_v34=enabled, n_objects=n,
                    row={'blocker_parks': parks})), parks < limit)


class RescueTests(unittest.TestCase):
    def test_back_destination_exact_legacy_and_goal_first_clipped_dedup(self):
        obs, goal = np.array([.18, .15]), np.array([-.10, -.10])
        legacy = [[.04, .030], [.14, .030], [.11, .030], [.15, .030]]
        np.testing.assert_allclose(multi.build_back_destinations(obs, goal, 'T'), legacy)
        for shape in multi.PINCHABLE_SHAPES:
            dests = multi.build_back_destinations(obs, goal, shape, unified_v34=True)
            np.testing.assert_array_equal(dests[0], goal)
            np.testing.assert_allclose(dests[1:], legacy)
            clipped = multi.build_back_destinations([0., .15], [.3, -.3], shape, unified_v34=True)
            np.testing.assert_allclose(clipped[0], [.190, -.215])
            dedup = multi.build_back_destinations([.02, .095], [.02, .030], shape, unified_v34=True)
            self.assertTrue(all(np.linalg.norm(a - b) >= .001 for i, a in enumerate(dedup) for b in dedup[:i]))
        for shape in ('square', 'rectangle', 'triangle'):
            np.testing.assert_allclose(multi.build_back_destinations(obs, goal, shape, unified_v34=True), legacy)
        for y in (.135, .14):
            np.testing.assert_array_equal(multi.build_back_destinations(obs, [0., y], 'T', unified_v34=True),
                                          multi.build_back_destinations(obs, [0., y], 'T'))
        np.testing.assert_array_equal(obs, [.18, .15])

    def test_back_candidate_order_and_no_stale_pose_after_success_or_partial_motion(self):
        for shape in multi.PINCHABLE_SHAPES:
            for stop in range(6):
                for result in ((3, False), (0, True), (6, True)):
                    calls = []
                    def fn(kind):
                        def attempt(dest):
                            calls.append((kind, dest))
                            return result if len(calls) == stop + 1 else (0, False)
                        return attempt
                    actual = multi.run_back_rescue_candidates([0, 1, 2], fn('pinch'), fn('tilted'),
                                                              shape, unified_v34=True)
                    self.assertEqual(actual, result)
                    self.assertEqual(calls, [('pinch', 0), ('pinch', 1), ('pinch', 2),
                                             ('tilted', 0), ('tilted', 1), ('tilted', 2)][:stop + 1])
        for enabled, shape, expected in ((False, 'T', ['p0', 't0', 'p1', 't1']),
                                         (True, 'square', ['t0', 'p0', 't1', 'p1'])):
            calls = []
            def fail(kind):
                return lambda dest: (calls.append(f'{kind}{dest}') or 0, False)
            self.assertEqual(multi.run_back_rescue_candidates([0, 1], fail('p'), fail('t'), shape,
                                                              unified_v34=enabled), (0, False))
            self.assertEqual(calls, expected)

    def test_actual_back_loop_all_destinations_flags_and_partial_wrist_restore(self):
        loop = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.For)
                    and ast.unparse(n.target) == 'd_xy')
        for partial in (False, True):
            pinch = Mock(side_effect=[(0, False), (3, False) if partial else (0, False)])
            tilted, restore = Mock(return_value=(0, False)), Mock(return_value=(1, True))
            state = dict(vars(multi), unified_v34=True, unified_v33=False, unified_v32=True, unified_v31=True,
                         unified_v30=True, unified_v26=True, need_p_back=True, lift_over_bystanders=False,
                         all_back_first=True, cand_dests=[np.array([.1, -.1]), np.array([0., 0.])],
                         obs_pose=Pose([0., .15]), rescue_goal=Pose([.1, -.1]), geom=SimpleNamespace(shape='T'),
                         sc={'bystanders': []}, env=object(), resilient_recovery=True, phase_a_transfer=True,
                         row={'wrist_restores': 0, 'wrist_restore_failures': 0}, pinch_done=False,
                         execute_top_down_pinch_pull=pinch, execute_tilted_back_edge_pull=tilted,
                         restore_pusher_wrist=restore)
            execute([loop], state)
            self.assertEqual(pinch.call_count, 2)
            self.assertEqual(tilted.call_count, 0 if partial else 2)
            for call in pinch.call_args_list:
                for flag in ('high_lift', 'exact_dest_clearance', 'enforce_joint_limits', 'prefer_rotation_headroom'):
                    self.assertTrue(call.kwargs[flag])
            for call in tilted.call_args_list:
                for flag in ('wide_reach', 'corner_inward_offset', 'corner_angle_fallback', 'robust_ik_seed'):
                    self.assertTrue(call.kwargs[flag])
            self.assertEqual(restore.call_count, int(partial))
            if partial:
                self.assertTrue(state['pinch_done'])
                self.assertEqual(state['executed'], 4)

    def test_wide_convex_and_concave_v32_thresholds(self):
        for shape in ORDER:
            for stall, veto, reposition, final, no_progress in ((4, 2, 0, True, 0), (6, 2, 2, False, 6),
                    (7, 0, 0, True, 0), (0, 3, 0, True, 0), (0, 0, 3, True, 0), (0, 0, 0, False, 7)):
                args = dict(shape=shape, coverage=.4, macro_stall=stall, swept_veto_streak=veto,
                            reposition_streak=reposition, is_final=final, no_se2_prog=no_progress, unified_v31=True)
                result = multi.pinch_pocket_needed(**args, unified_v34=True)
                self.assertEqual(result, multi.pinch_pocket_needed(**args) if shape in multi.PINCHABLE_SHAPES else False)
        self.assertFalse(multi.pinch_pocket_needed('T', .4, 4, 2, unified_v34=True))
        self.assertTrue(multi.pinch_pocket_needed('T', .4, 4, 2, unified_v33=True))

    def test_corner_boundaries_and_actual_third_straight_back_candidate(self):
        base = dict(shape='rectangle', coverage=.4, macro_stall=8, steps_since_cov_gain=0,
                    is_final=False, obs_xy=[.18, .125], parking_target=None, pinch_cooldown=0, pinch_count=0)
        self.assertFalse(multi.corner_reset_pull_allowed(**base))
        self.assertTrue(multi.corner_reset_pull_allowed(**base, unified_v34=True))
        for change in (dict(macro_stall=7), dict(obs_xy=[.18, .12499]), dict(shape='T'),
                       dict(parking_target=object()), dict(pinch_count=3), dict(pinch_cooldown=1)):
            self.assertFalse(multi.corner_reset_pull_allowed(**(base | change), unified_v34=True))
        branch = call_branch('corner_reset_pull_allowed')
        for enabled in (False, True):
            pull = Mock(return_value=(0, False))
            restore = Mock(return_value=(0, True))
            state = dict(vars(multi), unified_v34=enabled, unified_v33=False, unified_v32=True,
                         unified_v31=True, unified_v30=True, unified_v29=True, unified_v28=True, unified_v27=True,
                         geom=SimpleNamespace(shape='rectangle'), info={'coverage': .4}, macro_stall=12,
                         steps_since_cov_gain=0, is_final=False, obs_pose=Pose([.18, .13]), obs_y=.13,
                         parking_target=None, pinch_cooldown=0, pinch_counts=[0], idx=0,
                         env=SimpleNamespace(poses=lambda: np.zeros((2, 3))), sc={'bystanders': []},
                         row={'wrist_restores': 0, 'wrist_restore_failures': 0}, edge_stages={},
                         deadlock_queue=[], pinch_done=False, execute_tilted_back_edge_pull=pull,
                         restore_pusher_wrist=restore)
            execute([branch], state)
            expected = [[.1296, .055], [.099, .030]] + ([[.18, .055]] if enabled else [])
            np.testing.assert_allclose([c.args[2] for c in pull.call_args_list], expected)
            self.assertTrue(all(c.kwargs['robust_ik_seed'] == enabled for c in pull.call_args_list))
            restore.assert_not_called()

    def test_rotation_wiring_and_v34_back_convex_flags(self):
        calls = [n for n in ast.walk(episode_tree()) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        rot = next(n for n in calls if n.func.id == 'build_rot_destinations')
        self.assertIn(('unified_v33', 'unified_v33 or unified_v34'), [(k.arg, ast.unparse(k.value)) for k in rot.keywords])
        with patch.object(multi, 'execute_top_down_pinch_pull', return_value=(0, False)) as pinch, \
                patch.object(multi, 'execute_tilted_back_edge_pull', return_value=(0, False)) as tilted:
            multi.execute_back_rescue_v30(object(), Pose(), [0., 0.], 0., SimpleNamespace(shape='rectangle'),
                                         [], unified_v34=True)
        self.assertTrue(tilted.call_args.kwargs['robust_ik_seed'])
        self.assertTrue(pinch.call_args.kwargs['prefer_rotation_headroom'])
        self.assertTrue(pinch.call_args.kwargs['enforce_joint_limits'])


class ConfirmationAndInheritanceTests(unittest.TestCase):
    def test_threshold_bump_requires_all_four_flags(self):
        for shape in ORDER:
            for enabled, random, abundant, clear in itertools.product((False, True), repeat=4):
                result = multi.confirmation_threshold(shape, unified_v26=True, unified_v29=True,
                    unified_v34=enabled, full_random=random, abundant_budget=abundant, clear_of_bystanders=clear)
                special = shape in ('rectangle', 'cross')
                self.assertEqual(result, (.932 if special else .928) if all((enabled, random, abundant, clear))
                                 else (.925 if special else .918))

    def test_actual_confirmation_uses_observed_footprints_and_exact_budget_boundaries(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'unified_v28' and any(assigns(x, 'fps_check') for x in ast.walk(n)))
        for separation, attempts, total, expected in ((.2, 26, 45, .932), (.2, 27, 45, .925),
                                                     (.2, 26, 46, .925), (.05, 26, 45, .925)):
            state = dict(vars(multi), unified_v34=True, unified_v29=True, unified_v28=True, full_random=True,
                         geometries=[SimpleNamespace(shape='rectangle')] * 2,
                         observed_poses=[Pose(), Pose([separation, 0.])], attempts=[attempts] * 2,
                         budgets=[38] * 2, total_step=total, max_total_replans=60,
                         n_objects=2, confirm_thresholds=[0., 0.], env=Mock())
            with geometry_doubles():
                from pointworld_robotwin_train.shapes import footprint
                execute([branch], state | {'footprint': footprint})
            # execute's globals dict is copied above; the shared list carries the result.
            self.assertEqual(state['confirm_thresholds'], [expected] * 2)
            self.assertEqual(state['env'].mock_calls, [])

    def test_v34_cascades_to_v32_and_retains_reset_and_relaxation(self):
        tree = episode_tree()
        cascade = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith('unified_v') for t in n.targets)]
        for version in range(24, 35):
            state = {f'unified_v{i}': i == version for i in range(24, 35)}
            execute(cascade, state)
            self.assertEqual(state['unified_v33'], version == 33)
            self.assertTrue(state['unified_v24'])
            if version == 34:
                self.assertTrue(state['unified_v32'])
        reset = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == 'unified_v33'
                     and any(assigns(x, 'swept_veto_streak') for x in ast.walk(n)))
        clearance = next(n for n in ast.walk(tree) if assigns(n, 'relaxed_clearance'))
        for v33, v34, shield, streak in itertools.product((False, True), (False, True), (None, object()), (0, 1)):
            state = dict(vars(multi), unified_v33=v33, unified_v34=v34, unified_v28=True, unified_v25=True,
                         executed=1, relaxed_swept=False, macro_stall=9, swept_veto_streak=3,
                         shield=shield, reposition_streak=streak)
            execute([reset, clearance], state)
            self.assertEqual(state['swept_veto_streak'], 3 if v33 else 0)
            self.assertEqual(state['relaxed_clearance'], (.004 if shield is None else .003) if v33
                             else .003 if shield is not None or streak else None)
        self.assertIs(inspect.signature(multi.run_multi_object_episode).parameters['unified_v34'].default, False)

    def test_cli_accepts_v34_with_r6_weights(self):
        self.assertEqual(multi.parse_args(['--root', 'root', '--robotwin', 'robotwin', '--policy', 'policy',
                                           '--output', 'out', '--seeds', '42', '--controller-preset', 'unified_v34']).controller_preset, 'unified_v34')
        argv = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'out']
        self.assertEqual(r6.parse_args(argv + ['--controller', 'unified_v34']).controller, 'unified_v34')


class CollectionAndTrainingTests(unittest.TestCase):
    def test_collector_seed_window_modes_shape_purity_and_reserved_seeds(self):
        for shape, seed, mode in itertools.product(TRAIN_SHAPES, (89600000, 89600839, 89799999),
                                                    ('regular', 'near_edge', 'tight_bystander')):
            collector.validate_episode(shape, dict(seed=seed, mode=mode, n_objects=2))
        for shape in HELD_OUT:
            with self.assertRaises(ValueError):
                collector.validate_episode(shape, dict(seed=89600000, mode='tight_bystander', n_objects=3))
        for seed in set(PROTECTED) | set(CODEX_DEV16) | {88100000, 88899999, 89399999, 89800000}:
            with self.assertRaises(ValueError):
                collector.validate_episode('T', dict(seed=seed, mode='regular', n_objects=2))
        tree = ast.parse(inspect.getsource(collector.generate_bystander_layout))
        comparison = next(n for n in ast.walk(tree) if isinstance(n, ast.Compare)
                          and any(isinstance(x, ast.IfExp) for x in n.comparators))
        check = compile(ast.Expression(comparison), collector.__file__, 'eval')
        p = SimpleNamespace(distance=lambda _: .10)
        args = dict(p=p, starts=[None], goals=[None], corridor=None)
        self.assertTrue(eval(check, args | dict(mode='regular')))
        self.assertTrue(eval(check, args | dict(mode='near_edge')))
        self.assertFalse(eval(check, args | dict(mode='tight_bystander')))
        p.distance = lambda _: .084999
        self.assertTrue(eval(check, args | dict(mode='tight_bystander')))

    def test_fresh_balanced_840_plan_and_fail_closed_audit(self):
        plan = runner.training_plan()
        self.assertEqual(plan, runner.training_plan())
        pairs, reserved = runner.audit_training_seeds(plan)
        self.assertEqual(set(pairs), set(range(89600000, 89600840)))
        self.assertFalse(set(pairs) & reserved)
        for episodes in plan.values():
            self.assertEqual(Counter((e['mode'], e['n_objects']) for e in episodes),
                             {(m, n): 20 for m in ('regular', 'near_edge', 'tight_bystander') for n in (2, 3)})
        for seed in (89400000, 89599999, 88100000, 88899999, next(iter(reserved))):
            bad = copy.deepcopy(plan)
            bad[TRAIN_SHAPES[0]][0]['seed'] = seed
            with self.assertRaises(ValueError):
                runner.audit_training_seeds(bad)
        bad = copy.deepcopy(plan)
        bad[HELD_OUT[0]] = bad.pop(TRAIN_SHAPES[0])
        with self.assertRaises(ValueError):
            runner.audit_training_seeds(bad)
        with self.assertRaises(ValueError):
            runner.audit_training_seeds(plan, dict(development=[89600000], validation=[]))

    def test_collection_shards_resume_and_spec_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = SimpleNamespace(root=Path(tmp), config={'robotwin': 'robotwin'}, base=lambda: ['python', '-m'])
            folders, jobs = runner.collection_jobs(q, runner.training_plan())
            self.assertEqual(len(jobs), 168)
            self.assertEqual(len(set(folders)), 168)
            self.assertTrue(all(j['kind'] == 'gpu' and not j['exclusive'] for j in jobs))
            self.assertFalse(jobs[0]['done']())
            spec = json.loads((folders[0] / 'spec.json').read_text())
            for e in spec['episodes']:
                atomic(folders[0] / f'{spec["shape"]}-{e["seed"]}' / 'trial.json',
                       dict(e, shape=spec['shape'], actor='teacher', state_dim=40, max_replans=38, success=False))
            self.assertTrue(jobs[0]['done']())
            spec['episodes'][0]['mode'] = 'near_edge'
            atomic(folders[0] / 'spec.json', spec)
            with self.assertRaisesRegex(ValueError, 'Changed collection'):
                runner.collection_jobs(q, runner.training_plan())

    def test_merge_excludes_dirty_episodes_and_invalid_labels_and_audits_all_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = {89600000 + i: 0 for i in range(6)}
            for i, seed in enumerate(pairs):
                folder = root / f'T-{seed}'
                atomic(folder / 'trial.json', dict(seed=seed, shape=TRAIN_SHAPES[0], success=True,
                    status='success' if i != 1 else 'time_limit',
                    max_bystander_drift_mm=12.001 if i == 2 else 12., minor_bumps=2 if i == 3 else 1))
                data = corpus_data(3)
                data.update(seed=np.full(3, seed, np.int64), shape=np.zeros(3, np.int16),
                            label_valid=np.array([False, False, False] if i == 4 else [True, False, True]))
                np.savez(folder / 'samples.npz', **data)
            output = root / 'datasets' / 'clean.npz'
            report = runner.merge_clean_collection([root], output, pairs)
            self.assertEqual(report['episodes'], 2)
            self.assertEqual(report['decisions'], 4)
            with np.load(output, allow_pickle=False) as data:
                self.assertEqual(set(data['seed']), {89600000, 89600005})
                self.assertEqual(set(data), set(KEYS))
                self.assertEqual(data['state'].shape, (4, 40))
            self.assertEqual(report['sha256'], file_sha256(output))
            # Even a rejected episode must not hide held-out/reserved samples.
            path = root / 'T-89600002' / 'samples.npz'
            with np.load(path, allow_pickle=False) as saved:
                bad = {key: saved[key] for key in saved.files}
            bad['shape'] = np.full(3, ORDER.index(HELD_OUT[0]))
            np.savez(path, **bad)
            with self.assertRaises(ValueError):
                runner.merge_clean_collection([root], output, pairs)

    def test_replay_paths_model_roots_flags_and_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, p4, out = [Path(tmp) / name for name in ('base', 'p2', 'p3', 'p4', 'out')]
            replay = runner.replay_datasets(base, p2, p3, out)
            self.assertIn(p3 / 'datasets' / 'bystander-r5-successonly.npz', replay)
            self.assertIn(out / 'datasets' / 'bystander-r7-successonly.npz', replay)
            q = SimpleNamespace(root=out, base=lambda: ['python', '-m'])
            for name, steps, lr, bystander, warm_name in (
                    ('G-bystander-r7a', 14000, '3e-5', '4.5', 'G-bystander-r6a'),
                    ('G-bystander-r7b', 16000, '2.5e-5', '6.0', 'G-bystander-r6b')):
                warm = runner.resolve_policy_paths(base, p2, p3, p4, out, (warm_name,))[0]
                self.assertEqual(warm, p4 / 'policies' / warm_name / 'best.pt')
                warm.parent.mkdir(parents=True, exist_ok=True)
                warm.write_bytes(b'warm')
                job = runner.train_job(q, name, replay, warm, 'data-hash')
                self.assertTrue(job['exclusive'])
                self.assertFalse(job['done']())
                command = job['command']
                for flag, value in (('--steps', str(steps)), ('--lr', lr), ('--bystander-weight', bystander),
                                    ('--bystander-val-weight', '0.35'), ('--state-dim', '40'), ('--init', str(warm))):
                    self.assertEqual(command[command.index(flag) + 1], value)
                start = command.index('--shapes') + 1
                self.assertEqual(command[start:start + 7], list(TRAIN_SHAPES))
                folder = out / 'policies' / name
                folder.mkdir(parents=True)
                (folder / 'state').write_text('complete')
                (folder / 'best.pt').write_bytes(b'best')
                atomic(folder / 'best.json', {})
                atomic(folder / 'recipe.json', dict(data_sha256='changed', recipe={}))
                with self.assertRaisesRegex(ValueError, 'recipe changed'):
                    job['done']()
            self.assertIs(runner.audit_datasets, r6.audit_datasets)

    def test_training_audits_clean_replay_and_writes_complete_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, p4, out = [Path(tmp) / name for name in ('base', 'p2', 'p3', 'p4', 'out')]
            data = base / 'data' / 'clean.npz'
            data.parent.mkdir(parents=True)
            np.savez(data, seed=np.array([89600000]), shape=np.array([0], np.int16))
            for spec in runner.MODELS.values():
                warm = p4 / 'policies' / spec['warm'] / 'best.pt'
                warm.parent.mkdir(parents=True, exist_ok=True)
                warm.write_bytes(b'warm')
            def require(jobs, label):
                self.assertEqual(label, 'phase10_train_r7a_r7b')
                self.assertEqual(len(jobs), 2)
                for name in runner.MODELS:
                    atomic(out / 'policies' / name / 'best.json', {'selection_mm': 1.})
            q = SimpleNamespace(root=out, require=require)
            with patch.object(runner, 'replay_datasets', return_value=[data]), \
                    patch.object(runner, 'audit_datasets', wraps=r6.audit_datasets) as audit, \
                    patch.object(runner, 'train_job', side_effect=lambda *a: dict(done=lambda: True)) as job:
                runner.train(q, base, p2, p3, p4)
            self.assertTrue(any(c.kwargs.get('clean_replay') is True for c in audit.call_args_list))
            self.assertEqual(job.call_count, 2)
            report = json.loads((out / 'reports' / 'train-bystander-r7.json').read_text())
            self.assertEqual(report['phase'], 'complete')
            self.assertEqual(set(report['training_best']), set(runner.MODELS))
            # A changed replay cannot silently reuse an already completed report.
            np.savez(data, seed=np.array([89600001]), shape=np.array([0], np.int16))
            with patch.object(runner, 'replay_datasets', return_value=[data]), self.assertRaisesRegex(ValueError, 'resume'):
                runner.train(q, base, p2, p3, p4)


class EvaluationTests(unittest.TestCase):
    argv = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--phase4', 'p4', '--output', 'out']

    def test_cli_scopes_stages_and_pinned_manifest(self):
        args = runner.parse_args(self.argv)
        self.assertEqual((args.controller, args.random_gate_scope), ('unified_v34', 'all'))
        for stage in runner.STAGES:
            args = runner.parse_args(self.argv + ['--stage', stage, '--manifest', 'manifest'])
            self.assertEqual(args.stage, stage)
        for controller in ('unified_v32', 'unified_v34'):
            self.assertEqual(runner.parse_args(self.argv + ['--controller', controller]).controller, controller)
        for extra in (['--controller', 'unified_v33'], ['--stage', 'eval_final_blind'],
                      ['--stage', 'all'], ['--output', 'p4'], ['--random-gate-scope', 'none']):
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                runner.parse_args(self.argv + extra)
        self.assertIs(runner.read_manifest, r6.read_manifest)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'manifest.json'
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                runner.read_manifest(path)
        self.assertEqual(runner.BYSTANDER_R7, ('G-bystander-r7a', 'G-bystander-r7b', 'G-bystander-r6a',
                                              'G-bystander-r6b', 'G-multi-edge-r4a', 'G-v3-r0'))

    def write_gates(self, root, weights):
        for stage, counts in (('eval_normal', (88, 88)), ('eval_random_dev', (24, 24, 24, 24))):
            plan, results = {}, {}
            for i, count in enumerate(counts):
                plan[str(i)] = dict(n_objects=3 if i == 1 else 2, unrestricted_layout=i == 2,
                                    shield_4a=i != 3, seeds=list(range(count)))
                results[str(i)] = dict(episodes=count, successes=0 if i == 3 else count, errors=0)
            atomic(runner.report_path(root, stage), dict(phase='complete', stage=stage,
                   controller=runner.CONTROLLER, weights=weights, plan=plan, results=results,
                   seed_manifest_sha256=runner.MANIFEST_SHA256))

    def test_exact_r6_gates_4a_scope_still_checks_errors_and_hash_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, weights = Path(tmp), {'policy': {'sha256': 'fixed'}}
            self.write_gates(root, weights)
            with self.assertRaisesRegex(ValueError, '90%'):
                runner.require_dev_gates(root, weights)
            self.assertEqual(set(runner.require_dev_gates(root, weights, random_gate_scope='4a')),
                             {'eval_normal', 'eval_random_dev'})
            path = runner.report_path(root, 'eval_random_dev')
            original = json.loads(path.read_text())
            for key, value in (('errors', 1), ('episodes', 23)):
                report = copy.deepcopy(original)
                report['results']['3'][key] = value
                atomic(path, report)
                with self.assertRaises(ValueError):
                    runner.require_dev_gates(root, weights, random_gate_scope='4a')
            for key, value in (('controller', 'unified_v32'), ('weights', {}), ('seed_manifest_sha256', 'wrong')):
                atomic(path, original | {key: value})
                with self.assertRaises(ValueError):
                    runner.require_dev_gates(root, weights, random_gate_scope='4a')

    def test_all_stage_queue_config_and_explicit_blind_and_single_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, p4, out = [Path(tmp) / name for name in ('base', 'p2', 'p3', 'p4', 'out')]
            atomic(base / 'host.json', dict(pythonpath=['existing'], host='catlab', max_gpus=4))
            argv = [flag for key, value in (('base', base), ('phase2', p2), ('phase3b', p3),
                                           ('phase4', p4), ('output', out)) for flag in ('--' + key, str(value))]
            locks = SimpleNamespace(flock=Mock(), LOCK_EX=1, LOCK_NB=2)
            queue = Mock()
            with patch.dict(sys.modules, {'fcntl': locks}), \
                    patch('pointworld_dp3.pipeline.Queue', return_value=queue) as ctor, \
                    patch.object(runner, 'read_manifest', return_value=({}, runner.MANIFEST_SHA256)), \
                    patch.object(runner, 'collect') as collect, patch.object(runner, 'train') as train, \
                    patch.object(runner, 'evaluate') as evaluate, patch.object(runner, 'evaluate_single') as single:
                for stage in ('all', 'eval_final_blind', 'eval_single_regression'):
                    args = runner.parse_args(argv + ['--stage', stage, '--manifest', 'manifest', '--random-gate-scope', '4a'])
                    with patch.object(runner, 'parse_args', return_value=args):
                        runner.main()
                    config = ctor.call_args.args[1]
                    self.assertEqual((config['workers_per_gpu'], config['max_gpus'], config['host']), (4, 4, 'catlab'))
                    if stage == 'all':
                        collect.assert_called_once()
                        train.assert_called_once()
                        single.assert_not_called()
                        self.assertEqual([c.args[5] for c in evaluate.call_args_list], ['eval_normal', 'eval_random_dev'])
                    elif stage == 'eval_final_blind':
                        self.assertEqual(evaluate.call_args.args[5], stage)
                        self.assertEqual(evaluate.call_args.kwargs['random_gate_scope'], '4a')
                    else:
                        single.assert_called_once()
                queue.stop_owned.assert_not_called()

    def test_evaluation_checkpoint_routes_controller_and_gates_before_blind_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, p4, out = [Path(tmp) / name for name in ('base', 'p2', 'p3', 'p4', 'out')]
            for names in runner.SPECS.values():
                for name, path in zip(names, runner.resolve_policy_paths(base, p2, p3, p4, out, names)):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(name.encode())
            shield = Path(tmp) / 'shield.pt'
            shield.write_bytes(b'shield')
            q = SimpleNamespace(root=out, config={'seed_block': 0, 'checkpoint_4a': str(shield), 'delta_4a': str(shield)})
            commands = []
            def jobs(queue, tag, case, shard):
                command = ['--policy', 'placeholder']
                commands.append(command)
                return [out / tag], [dict(command=command, folder=out / tag)]
            def require(jobs, label):
                for job in jobs:
                    command = job['command']
                    row = dict(controller_version=command[command.index('--controller-preset') + 1])
                    for key in runner.SPECS:
                        paths = command[command.index('--' + key.replace('_', '-')) + 1].split(',')
                        row[key + '_sha256'] = '+'.join(file_sha256(Path(p)) for p in paths)
                    atomic(job['folder'] / 'multi2-42' / 'trial.json', row)
            q.require = require
            drawn = dict(development=[42], validation=[100000000])
            plan = lambda *a: {'case': dict(n_objects=2, seeds=[42])}
            phase1 = SimpleNamespace(UNRESTRICTED_DISTRIBUTION='unrestricted-table-v1', make_phase1_plan=plan)
            suite = SimpleNamespace(multi_jobs=jobs, collect=lambda *a: dict(episodes=1, successes=1))
            with patch.dict(sys.modules, {'pointworld_dp3.eval_multi_phase1': phase1,
                                          'pointworld_dp3.evaluate_push_t_suite': suite}), \
                    patch.object(runner, 'archived_manifest', return_value=drawn), patch.object(runner, 'prepare'), \
                    patch.object(runner, 'audit_datasets', return_value=['audit']) as audit, \
                    patch.object(runner, 'replay_datasets', return_value=[]):
                for controller in ('unified_v32', 'unified_v34'):
                    for stage in ('eval_normal', 'eval_random_dev'):
                        runner.evaluate(q, base, p2, p3, p4, stage, drawn, runner.MANIFEST_SHA256, controller=controller)
                        report = json.loads(runner.report_path(out, stage, controller).read_text())
                        self.assertEqual(report['controller'], controller)
                        self.assertEqual(commands[-1][commands[-1].index('--controller-preset') + 1], controller)
                        self.assertTrue(audit.call_args.kwargs['clean_replay'])
                with patch.object(runner, 'require_dev_gates', side_effect=ValueError('below 90%')) as gates, \
                        patch.object(runner, 'make_blind_plan') as blind:
                    with self.assertRaisesRegex(ValueError, '90%'):
                        runner.evaluate(q, base, p2, p3, p4, 'eval_final_blind', drawn, runner.MANIFEST_SHA256,
                                        random_gate_scope='4a')
                    self.assertEqual(gates.call_args.kwargs['random_gate_scope'], '4a')
                    blind.assert_not_called()
                with patch.object(runner, 'make_blind_plan') as blind:
                    with self.assertRaisesRegex(ValueError, 'SHA256'):
                        runner.evaluate(q, base, p2, p3, p4, 'eval_final_blind', drawn, 'wrong')
                    blind.assert_not_called()


if __name__ == '__main__':
    unittest.main()
