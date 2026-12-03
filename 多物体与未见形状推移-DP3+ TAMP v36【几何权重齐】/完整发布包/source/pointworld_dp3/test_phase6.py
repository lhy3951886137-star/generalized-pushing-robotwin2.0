"""Offline v30 regressions: observed geometry only; no simulator or sealed layouts.

Run with PYTHONPATH=source python -B -m unittest pointworld_dp3.test_phase6 -v.
On Windows use the same in-memory fcntl import stub as test_phase5.
"""
import ast
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pointworld_dp3 import multi_object as multi, train_bystander_r6 as runner
from pointworld_dp3.common import atomic, file_sha256
from pointworld_dp3.test_phase3b import Pose
from pointworld_dp3.test_phase5 import assigns, episode_tree, execute


class NamoTests(unittest.TestCase):
    def state(self, distance=.010, done=False):
        # A distance protocol double avoids any simulator/Shapely dependency.
        return dict(next_idx=0, g_poly=SimpleNamespace(distance=lambda p: p.gap),
                    footprints=[SimpleNamespace(gap=0.), SimpleNamespace(gap=distance)],
                    completed=[False, done], namo_parked_objects=set())

    def test_unfinished_clearance_and_once_per_object(self):
        state = self.state()
        self.assertTrue(multi.should_initial_namo_park(**state, unified_v30=True))
        state['namo_parked_objects'].add(0)
        self.assertFalse(multi.should_initial_namo_park(**state, unified_v30=True))
        self.assertTrue(multi.should_initial_namo_park(**state))  # legacy permits retries
        state['namo_parked_objects'] = {1}  # another object's history is independent
        self.assertTrue(multi.should_initial_namo_park(**state, unified_v30=True))
        self.assertFalse(multi.should_initial_namo_park(**self.state(.014), unified_v30=True))

    def test_completed_neighbor_315522874_regression(self):
        for gap, expected in ((.010, False), (.012, False), (.006, False), (.005, True), (0., True)):
            with self.subTest(gap=gap):
                state = self.state(gap, done=True)
                self.assertEqual(multi.should_initial_namo_park(**state, unified_v30=True), expected)
                self.assertTrue(multi.should_initial_namo_park(**state))

    def test_actual_assignment_records_only_successful_automatic_parks(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'override_park is not None'
                      and any(assigns(x, 'parking_target') for x in n.body))
        for override, found in ((None, True), (None, False), ((0, Pose([.1, -.1])), True)):
            with self.subTest(override=override is not None, found=found):
                park = Pose([-.1, -.1]) if found else None
                parked = set()
                finder = Mock(return_value=park)
                state = dict(vars(multi), unified_v30=True, unified_v28=True, use_subgoal=True,
                             override_park=override, next_idx=0, row={'namo_parks': 0},
                             max_namo_parks=5, n_objects=2, geometries=[SimpleNamespace(shape='T')] * 2,
                             observed_poses=[Pose()] * 2, targets=[('T', Pose())] * 2,
                             completed=[False, False], namo_parked_objects=parked, parking_target=None,
                             footprint=lambda *a: SimpleNamespace(distance=lambda p: .01),
                             find_temporary_parking_pose=finder)
                execute([branch], state)
                self.assertEqual(parked, {0} if override is None and found else set())
                self.assertEqual(state['row']['namo_parks'], int(override is not None or found))
                if override is not None:
                    finder.assert_not_called()
                elif found:
                    state['parking_target'] = None  # the parking deadline expired
                    execute([branch], state)
                    self.assertEqual(state['row']['namo_parks'], 1)
                    self.assertEqual(finder.call_count, 1)


class CornerTests(unittest.TestCase):
    def test_actual_corner_guard_low_coverage_and_shape_split(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name)
                              and x.func.id == 'corner_reset_pull_allowed' for x in ast.walk(n.test)))
        code = compile(ast.Expression(branch.test), multi.__file__, 'eval')
        state = dict(vars(multi), unified_v30=True, unified_v27=True, unified_v28=True, unified_v29=True,
                     unified_v33=False, unified_v34=False,
                     is_final=False, parking_target=None, pinch_cooldown=0, info={'coverage': .26},
                     macro_stall=12, steps_since_cov_gain=0, obs_y=.121, obs_pose=Pose([0., .121]),
                     pinch_counts=[0], idx=0, geom=SimpleNamespace(shape='pentagon'))
        for coverage in (.26, .50, .58, .90):
            state['info'] = {'coverage': coverage}
            self.assertTrue(eval(code, state))
        for shape in multi.PINCHABLE_SHAPES:
            self.assertFalse(eval(code, dict(state, geom=SimpleNamespace(shape=shape))))
        for change in (dict(info={'coverage': .91}), dict(parking_target=object()),
                       dict(pinch_cooldown=1), dict(pinch_counts=[3]), dict(macro_stall=11),
                       dict(obs_pose=Pose([0., .094]))):
            self.assertFalse(eval(code, dict(state, **change)), change)
        self.assertTrue(eval(code, dict(state, macro_stall=0, steps_since_cov_gain=14, is_final=True)))
        self.assertFalse(eval(code, dict(state, macro_stall=0, steps_since_cov_gain=14)))
        self.assertTrue(eval(code, dict(state, obs_pose=Pose([-.145, .060]))))
        self.assertFalse(eval(code, dict(state, unified_v30=False, is_final=True, info={'coverage': .26})))


class BackRescueTests(unittest.TestCase):
    def test_order_fallback_and_partial_execution(self):
        for shape in (*multi.PINCHABLE_SHAPES, 'square', 'pentagon', 'hexagon'):
            for first_result in ((0, False), (3, False), (0, True), (4, True)):
                with self.subTest(shape=shape, first_result=first_result):
                    calls = Mock()
                    first_name = 'pinch' if shape in multi.PINCHABLE_SHAPES else 'tilted'
                    calls.pinch.return_value = calls.tilted.return_value = (6, True)
                    getattr(calls, first_name).return_value = first_result
                    geom, pose, env = SimpleNamespace(shape=shape), Pose([0., .12]), object()
                    destination, bystanders = np.array([0., .03]), [np.array([[.1, .1]])]
                    with patch.object(multi, 'execute_top_down_pinch_pull', calls.pinch), \
                            patch.object(multi, 'execute_tilted_back_edge_pull', calls.tilted):
                        result = multi.execute_back_rescue_v30(env, pose, destination, .4, geom, bystanders)
                    names = [c[0] for c in calls.mock_calls]
                    expected = [first_name]
                    if first_result == (0, False):
                        expected += ['tilted' if first_name == 'pinch' else 'pinch']
                    self.assertEqual(names, expected)
                    self.assertEqual(result, (6, True) if len(expected) == 2 else first_result)
                    for name in names:
                        call = getattr(calls, name).call_args
                        self.assertIs(call.kwargs['bystanders'], bystanders)
                        self.assertIs(call.args[1], pose)
                        self.assertIs(call.args[2], destination)
                        if name == 'pinch':
                            self.assertTrue(call.kwargs['high_lift'])
                            self.assertEqual(call.args[3], .4)
                        else:
                            self.assertTrue(call.kwargs['wide_reach'])
                            self.assertTrue(call.kwargs['corner_inward_offset'])

    def test_actual_need_p_back_branch_uses_helper_only_in_v30(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'need_p_back and (not lift_over_bystanders)')
        for v30 in (False, True):
            helper, tilted = Mock(return_value=(5, True)), Mock(return_value=(4, True))
            state = dict(vars(multi), unified_v31=False, unified_v30=v30, unified_v26=True, unified_v29=True,
                         need_p_back=True, lift_over_bystanders=False, phase_a_transfer=True,
                         env=object(), obs_pose=Pose(), d_xy=np.array([0., .03]),
                         geom=SimpleNamespace(shape='cross'), rescue_goal=Pose(yaw=.3), sc={'bystanders': []},
                         execute_back_rescue_v30=helper, execute_tilted_back_edge_pull=tilted)
            execute([branch], state)
            self.assertEqual(helper.call_count, int(v30))
            self.assertEqual(tilted.call_count, int(not v30))


class BackWallTests(unittest.TestCase):
    polygon = np.array([[-.04, -.04], [.04, -.04], [.04, .04], [-.04, .04]])

    def path_safe(self, current, predicted, limit, v30=True, parking=None):
        function = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.FunctionDef)
                        and n.name == 'workspace_path_safe')
        row = {'front_edge_vetoes': 0, 'rear_edge_vetoes': 0}
        state = dict(vars(multi), unified_v24=True, unified_v25=True, unified_v30=v30,
                     parking_target=parking, row=row, limit_surface_rollout=lambda *a: [current, *predicted])
        execute([function], state)
        # A fully covered endpoint would exercise the legacy goal-coverage exemption.
        geometry = SimpleNamespace(polygon=self.polygon, samples=self.polygon,
                                   distance=lambda xy: np.full(len(xy), -1.))
        result = state['workspace_path_safe'](None, None, limit, None, current, geometry, Pose())
        self.assertEqual(row['rear_edge_vetoes'], int(not result))
        return result

    def test_subgoal_center_clamp_preserves_x_yaw_and_parking(self):
        for current_y, goal_y, cap in ((.125, .04, .132), (.196, .04, .196), (.1, .17, .17)):
            subgoal, observed, goal = Pose([.07, .24], .8), Pose([0., current_y]), Pose([0., goal_y])
            result = multi.clamp_back_wall_subgoal(subgoal, observed, goal)
            np.testing.assert_array_equal(result.xy, [.07, cap])
            self.assertEqual(result.yaw, .8)
            self.assertEqual(subgoal.xy[1], .24)
            self.assertIs(multi.clamp_back_wall_subgoal(subgoal, observed, goal, object()), subgoal)
            safe = Pose([0., .09])
            self.assertIs(multi.clamp_back_wall_subgoal(safe, observed, goal), safe)

    def test_footprint_cap_and_escape_at_both_regression_positions(self):
        goal = Pose([0., .06], .2)
        goal_fp = goal.world(self.polygon)
        for current_y in (.125, .150, .155, .196, .228):
            current = Pose([0., current_y])
            fp = current.world(self.polygon)
            # Same footprint convention at .155 boundary; already-outside objects can move inward.
            limit = multi.back_wall_rear_limit(.195, fp, goal_fp, current_y, .06)
            self.assertAlmostEqual(limit, max(.195, float(fp[:, 1].max()) + .002)
                                   if fp[:, 1].max() > .195 else .195)
            self.assertTrue(self.path_safe(current, [Pose([0., current_y - .015])], limit))
            self.assertFalse(self.path_safe(current, [Pose([0., .227 if current_y == .125 else current_y + .032])], limit))
        # A center below .195 can still put its footprint outside the limit.
        current = Pose([0., .125])
        self.assertFalse(self.path_safe(current, [Pose([0., .170])], .195))
        # Rotation and intermediate outward excursions must also obey footprint max_y.
        self.assertFalse(self.path_safe(current, [Pose([0., .15], np.pi / 4)], .195))
        self.assertFalse(self.path_safe(current, [Pose([0., .18]), Pose([0., .10])], .195))

    def test_goal_footprint_margin_and_legacy_parking_behavior(self):
        fp = Pose([0., .10]).world(self.polygon)
        goal_fp = Pose([0., .12], np.pi / 4).world(self.polygon)
        self.assertAlmostEqual(multi.back_wall_rear_limit(.3, fp, goal_fp, .1, .12),
                               max(goal_fp[:, 1].max() + .018, .195))
        self.assertEqual(multi.back_wall_rear_limit(.3, fp, goal_fp, .1, .12, object()), .3)
        self.assertEqual(multi.back_wall_rear_limit(.3, fp, goal_fp, .156, .12), .3)
        self.assertEqual(multi.back_wall_rear_limit(.3, fp, goal_fp, .1, .130), .3)
        current, outward = Pose([0., .125]), Pose([0., .17])
        self.assertTrue(self.path_safe(current, [outward], .195, v30=False))
        self.assertTrue(self.path_safe(current, [outward], .195, parking=object()))

    def test_all_three_planning_sites_clamp_before_consuming_subgoals(self):
        tree = episode_tree()
        clamps = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                  and n.func.id == 'clamp_back_wall_subgoal']
        self.assertEqual({ast.unparse(n.args[0]) for n in clamps}, {'sub_init', 'subgoal', 'sub_a'})
        for call in clamps:
            self.assertTrue(any(isinstance(n, ast.If) and ast.unparse(n.test) == 'unified_v30'
                                and call in list(ast.walk(n)) for n in ast.walk(tree)))


class PresetAndRunnerTests(unittest.TestCase):
    def test_cli_implications_version_and_call_signatures(self):
        for version in range(24, 31):
            args = multi.parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                                     '--seeds', '1', '--controller-preset', f'unified_v{version}'])
            self.assertTrue(args.use_subgoal and args.rear_micro_pull and args.guarded_finish)
            main = next(n for n in ast.parse(Path(multi.__file__).read_text(encoding='utf-8')).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'main')
            nodes = [n for n in main.body if any(assigns(n, f'unified_v{i}') for i in range(24, 31))]
            state = execute(nodes, dict(a=args))
            for i in range(24, 31):
                self.assertEqual(state[f'unified_v{i}'], i <= version)
        # Direct episode calls must inherit all earlier flags even if only v30 is passed.
        tree = episode_tree()
        nodes = [n for n in tree.body if any(assigns(n, f'unified_v{i}') for i in range(24, 30))]
        state = execute(nodes, dict(unified_v30=True, **{f'unified_v{i}': False for i in range(24, 30)}))
        self.assertTrue(all(state[f'unified_v{i}'] for i in range(24, 31)))
        version_branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                              and ast.unparse(n.test) == 'unified_v30')
        self.assertEqual(execute([version_branch], state)['controller'], 'unified_v30')
        main_call = next(n for n in ast.walk(main) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Name) and n.func.id == 'run_multi_object_episode')
        self.assertIn(('unified_v30', 'unified_v30'), [(k.arg, ast.unparse(k.value)) for k in main_call.keywords])
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in (
                    'choose_next_object', 'should_initial_namo_park', 'execute_back_rescue_v30'):
                signature = inspect.signature(getattr(multi, call.func.id))
                signature.bind(*([None] * len(call.args)), **{k.arg: None for k in call.keywords})

    def test_runner_cli_and_report_path_isolation(self):
        args = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'out']
        self.assertEqual(runner.parse_args(args).controller, 'unified_v28')
        self.assertEqual(runner.parse_args(args + ['--controller', 'unified_v30']).controller, 'unified_v30')
        for stage in runner.STAGES:
            paths = [runner.report_path(Path('out'), stage, f'unified_v{i}') for i in (28, 29, 30)]
            self.assertEqual(len(set(paths)), 3)
            self.assertEqual(paths[2].name, f'phase4-unified_v30-{stage}.json')
        self.assertEqual(runner.BYSTANDER_R6[:2], ('G-bystander-r6a', 'G-bystander-r6b'))

    def test_v30_dev_gates_keep_combined_n3_strict_counts_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, weights = Path(tmp), {'policy': {'sha256': 'unchanged'}}
            for stage in ('eval_normal', 'eval_random_dev'):
                cases = [('n2', 2, 88, 80), ('n3', 3, 88, 80)] if stage == 'eval_normal' else [
                    ('n2', 2, 24, 22), ('unrestricted', 2, 24, 22),
                    ('multi-random-n3-core-geo', 3, 24, 24), ('multi-random-n3-core-4a', 3, 24, 20)]
                plan = {tag: dict(n_objects=n, seeds=list(range(count)), unrestricted_layout=tag == 'unrestricted')
                        for tag, n, count, success in cases}
                results = {tag: dict(episodes=count, successes=success, errors=0) for tag, n, count, success in cases}
                atomic(runner.report_path(root, stage, 'unified_v30'), dict(
                    phase='complete', stage=stage, controller='unified_v30', weights=weights,
                    plan=plan, results=results, seed_manifest_sha256=runner.MANIFEST_SHA256))
            hashes = runner.require_dev_gates(root, weights, 'unified_v30')
            self.assertEqual(hashes, {stage: file_sha256(runner.report_path(root, stage, 'unified_v30'))
                                      for stage in runner.EVAL_COHORTS})
            with self.assertRaises(FileNotFoundError):
                runner.require_dev_gates(root, weights, 'unified_v29')
            for stage, tag, successes in (('eval_normal', 'n2', 79),
                                           ('eval_random_dev', 'multi-random-n3-core-4a', 19),
                                           ('eval_random_dev', 'unrestricted', 21)):
                path = runner.report_path(root, stage, 'unified_v30')
                original = json.loads(path.read_text())
                modified = json.loads(json.dumps(original))
                modified['results'][tag]['successes'] = successes
                atomic(path, modified)
                with self.assertRaisesRegex(ValueError, 'below 90%'):
                    runner.require_dev_gates(root, weights, 'unified_v30')
                atomic(path, original)


if __name__ == '__main__':
    unittest.main()
