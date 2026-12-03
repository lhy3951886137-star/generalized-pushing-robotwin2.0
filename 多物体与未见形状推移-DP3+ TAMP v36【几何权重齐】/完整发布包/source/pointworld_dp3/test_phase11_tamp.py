"""Offline Phase 11 scheduling, motion and episode regressions.

No simulator or GPU is required. Axis-aligned footprint/corridor fixtures use
the earlier suites' scoped geometry doubles; robot doubles record actual IK
requests and drive commands. These checks do not measure physical success rates.
On Windows use the in-memory fcntl import stub documented by the earlier suites.
"""
import ast
import copy
import inspect
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pointworld_dp3 import contact_escaper as escaper, multi_object as multi, tamp_planner as tamp
from pointworld_dp3 import train_bystander_r6 as r6, train_bystander_r7 as r7
from pointworld_dp3.test_phase3b import Pose, Geometry
from pointworld_dp3.test_phase4 import Box, geometry_doubles
from pointworld_dp3.test_phase5 import assigns, episode_tree, execute
from pointworld_dp3.test_phase7 import robot_modules
from pointworld_dp3.test_phase9 import trace_calls
from pointworld_dp3.test_unified_v26 import Robot


def scene(starts, goals, shapes=None, completed=None):
    n = len(starts)
    geometries = []
    for shape in shapes or ['square'] * n:
        g = Geometry()
        g.shape = shape
        g.symmetry = 1 if shape in tamp.PICKABLE_SHAPES else 4
        g.contains = lambda points: (np.abs(points) <= .02).all(axis=-1)
        geometries.append(g)
    return dict(poses=[Pose(np.array(xy, float)) for xy in starts], geometries=geometries,
                targets=[(g.shape, Pose(np.array(xy, float))) for g, xy in zip(geometries, goals)],
                completed=completed or [False] * n)


def schedule(data, **kwargs):
    return tamp.plan_tamp_action(**data, attempts=[0] * len(data['poses']),
                                 budgets=[20] * len(data['poses']), **kwargs)


class DependencyTests(unittest.TestCase):
    def test_hard_goal_conflict_and_clear_corridor_flyover(self):
        data = scene([[-.14, 0.], [0., 0.]], [[.14, 0.], [0., -.16]], ['T', 'square'])
        with geometry_doubles():
            graph = tamp.build_dependency_graph(**data)
            self.assertEqual(graph['hard_deps'], [set(), set()])
            self.assertEqual(graph['corridor_deps'], [{1}, set()])
            self.assertEqual(graph['eff_deps'][0], set())
            self.assertIs(graph['pick_clear'][0], True)
            for options in (dict(pickable_exhausted={0}), dict(pickable_shapes=())):
                blocked = tamp.build_dependency_graph(**data, **options)
                self.assertEqual(blocked['eff_deps'][0], {1})
                self.assertIs(blocked['pick_clear'][0], False)
            data['targets'][0] = ('T', Pose(np.array([0., 0.])))
            graph = tamp.build_dependency_graph(**data)
            self.assertEqual(graph['hard_deps'][0], {1})
            self.assertFalse(graph['pick_clear'][0])
            self.assertNotIn(1, graph['corridor_deps'][0])

    def test_goal_traps_ignore_completed_and_available_flyovers(self):
        data = scene([[-.14, -.16], [0., 0.]], [[0., -.08], [0., -.16]])
        with geometry_doubles():
            self.assertEqual(tamp.build_dependency_graph(**data)['goal_traps'][0], {1})
            data['completed'][1] = True
            self.assertEqual(tamp.build_dependency_graph(**data)['goal_traps'][0], set())
            data['completed'][1] = False
            data['geometries'][1].shape = 'L'
            self.assertEqual(tamp.build_dependency_graph(**data)['goal_traps'][0], set())
            self.assertEqual(tamp.build_dependency_graph(**data, pickable_exhausted={1})['goal_traps'][0], {1})

    def test_two_cycle_hard_swap_and_corridor_lock(self):
        swap = scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [-.12, 0.]])
        corridor = scene([[-.12, 0.], [.12, 0.]], [[.20, 0.], [-.20, 0.]])
        with geometry_doubles():
            for data in (swap, corridor):
                graph = tamp.build_dependency_graph(**data)
                self.assertEqual(tamp.find_dependency_cycles(graph, data['completed']), [((0, 1), 'cycle')])
            self.assertEqual(tamp.build_dependency_graph(**corridor)['hard_deps'], [set(), set()])

    def test_three_cycle_scc_sorting_completed_lock_and_dag(self):
        cases = [([{1}, {2}, {0}], [False] * 3, [((0, 1, 2), 'cycle')]),
                 ([{1}, {0}, {3}, {4}, {2}], [False] * 5,
                  [((0, 1), 'cycle'), ((2, 3, 4), 'cycle')]),
                 ([{1}, {2}, set()], [False, False, True], [((0, 1, 2), 'completed_blocker')]),
                 ([{1}, {2}, set()], [False] * 3, []),
                 ([set()], [True], []), ([], [], [])]
        for deps, completed, expected in cases:
            with self.subTest(deps=deps):
                self.assertEqual(tamp.find_dependency_cycles({'eff_deps': deps}, completed), expected)

    def test_three_object_observed_goal_swap(self):
        starts = [[-.14, -.12], [.14, -.12], [0., .06]]
        data = scene(starts, starts[1:] + starts[:1])
        with geometry_doubles():
            graph = tamp.build_dependency_graph(**data)
            self.assertEqual(tamp.find_dependency_cycles(graph, data['completed']), [((0, 1, 2), 'cycle')])

    def test_pure_observed_module_ast_audit(self):
        tree = ast.parse(Path(tamp.__file__).read_text(encoding='utf-8'))
        forbidden = {'env', 'object_coverage'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden)
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden | {'poses'})
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                paths = ([node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names])
                self.assertFalse(any(any(part in (p or '').split('.') for part in ('sapien', 'env')) for p in paths))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {'getattr', 'eval', 'exec', '__import__'})


class StagingTests(unittest.TestCase):
    def fixture(self):
        return scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [-.12, 0.]])

    def test_deterministic_clear_of_current_goals_corridors_and_rear(self):
        data = self.fixture()
        with geometry_doubles():
            a, score = tamp.find_tamp_staging_pose(0, **data, pickable=True)
            b, other_score = tamp.find_tamp_staging_pose(0, **data, pickable=True)
            self.assertIsNotNone(a)
            np.testing.assert_array_equal(a.xy, b.xy)
            self.assertEqual(score, other_score)
            self.assertLessEqual(float(a.xy[1]), .085)
            self.assertGreaterEqual(np.linalg.norm(a.xy - data['poses'][0].xy), .075)
            graph = tamp.build_dependency_graph(**data)
            from shapely.geometry import LineString
            from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
            poly = footprint('square', a.xy, a.yaw)
            self.assertTrue(TABLE_REGION.buffer(-.022).contains(poly))
            self.assertGreaterEqual(poly.distance(graph['cur_polys'][1]), .032)
            self.assertGreaterEqual(poly.distance(graph['goal_polys'][1]), .024)
            self.assertFalse(poly.intersects(LineString([data['poses'][1].xy,
                                                        data['targets'][1][1].xy]).buffer(.050)))

    def test_wide_convex_push_must_be_accessible(self):
        data = self.fixture()
        with geometry_doubles(), patch.object(tamp, '_push_accessible', return_value=False) as path:
            self.assertEqual(tamp.find_tamp_staging_pose(0, **data), (None, float('-inf')))
            self.assertGreater(path.call_count, 0)
        with geometry_doubles(), patch.object(tamp, '_push_accessible', return_value=True) as path:
            self.assertIsNotNone(tamp.find_tamp_staging_pose(0, **data)[0])
            self.assertEqual(path.call_count, 1)
        with geometry_doubles(), patch.object(tamp, '_push_accessible', side_effect=AssertionError):
            self.assertIsNotNone(tamp.find_tamp_staging_pose(0, **data, pickable=True)[0])

    def test_clearance_passes_relax_only_after_earlier_passes_find_nothing(self):
        data = self.fixture()
        current, goal = object(), object()
        for cur_clr, goal_clr, expected_pass in ((.032, .024, 1), (.024, .014, 2),
                                                 (.016, .006, 3), (.015, .006, None),
                                                 (.016, .005, None)):
            class FixedClearance(Box):
                def distance(self, other):
                    return cur_clr if other is current else goal_clr
            def footprint(shape, xy, yaw):
                return FixedClearance([*(np.asarray(xy) - .018), *(np.asarray(xy) + .018)])
            with self.subTest(current=cur_clr, goal=goal_clr), geometry_doubles():
                shapes = sys.modules['pointworld_robotwin_train.shapes']
                with patch.object(tamp, '_polygons', return_value=([current] * 2, [goal] * 2)), \
                        patch.object(shapes, 'footprint', side_effect=footprint) as footprints:
                    pose, score = tamp.find_tamp_staging_pose(0, **data, pickable=True)
                    self.assertEqual(pose is not None, expected_pass is not None)
                    if pose is None:
                        self.assertEqual(score, float('-inf'))
                    # Every pass checks the full XY/yaw grid; a successful pass stops relaxation.
                    self.assertEqual(footprints.call_count, 13 * 13 * 2 * (expected_pass or 3))

    def test_pickable_rotates_into_pocket_at_expanded_rear_grid_limit(self):
        data = self.fixture()
        data['geometries'][0].shape = 'T'
        data['poses'][0].yaw = .2
        def footprint(shape, xy, yaw):
            c, s = abs(np.cos(yaw - .2)), abs(np.sin(yaw - .2))
            half = np.array([.04 * c + .012 * s, .04 * s + .012 * c])
            return Box([*(np.asarray(xy) - half), *(np.asarray(xy) + half)])
        with geometry_doubles():
            shapes = sys.modules['pointworld_robotwin_train.shapes']
            pocket = Box([-.085, .06, -.035, .15])
            with patch.object(shapes.TABLE_REGION, 'buffer', return_value=pocket), \
                    patch.object(shapes, 'footprint', side_effect=footprint) as footprints:
                pose, _ = tamp.find_tamp_staging_pose(0, **data, pickable=True)
                self.assertIsNotNone(pose)
                np.testing.assert_allclose(pose.xy, [-.06, .105])
                self.assertAlmostEqual(pose.yaw, .2 + .5 * np.pi)
                candidates = footprints.call_args_list[4:]  # Exclude current/goal footprints.
                self.assertEqual({call.args[2] for call in candidates}, {.2, .2 + .5 * np.pi})
                self.assertAlmostEqual(min(call.args[1][1] for call in candidates), -.20)
                footprints.reset_mock()
                self.assertIsNone(tamp.find_tamp_staging_pose(0, **data, pickable=False)[0])
                candidates = footprints.call_args_list[4:]
                self.assertEqual({call.args[2] for call in candidates}, {.2})
                self.assertAlmostEqual(max(call.args[1][1] for call in candidates), .085)

    def test_no_space_returns_none_and_negative_infinity(self):
        data = self.fixture()
        with geometry_doubles():
            from pointworld_robotwin_train.shapes import TABLE_REGION
            with patch.object(TABLE_REGION, 'buffer', return_value=SimpleNamespace(contains=lambda p: False)):
                self.assertEqual(tamp.find_tamp_staging_pose(0, **data, pickable=True), (None, float('-inf')))

    def test_push_route_revalidates_astar_fallback_and_every_segment(self):
        # Give the square fixture a sampled boundary, just as a Shapely polygon has.
        obstacle = Box([-.02, -.02, .02, .02])
        obstacle.exterior = SimpleNamespace(length=.16, interpolate=lambda d: SimpleNamespace(coords=[[-.02, -.02]]))
        start, goal = np.array([-.12, 0.]), np.array([.12, 0.])
        with geometry_doubles():
            with patch.object(tamp, 'plan_obstacle_free_waypoints', return_value=[goal]):
                self.assertFalse(tamp._push_accessible(start, goal, .02, [obstacle]))
            valid = [np.array([-.12, -.12]), np.array([.12, -.12]), goal]
            with patch.object(tamp, 'plan_obstacle_free_waypoints', return_value=valid) as planner:
                self.assertTrue(tamp._push_accessible(start, goal, .02, [obstacle]))
                self.assertGreaterEqual(len(planner.call_args.args[3][0]), 8)
            for bad in (None, [], [np.array([-.12, -.12])], [np.array([0., 0.]), goal]):
                with patch.object(tamp, 'plan_obstacle_free_waypoints', return_value=bad):
                    self.assertFalse(tamp._push_accessible(start, goal, .02, [obstacle]))
            with patch.object(tamp, 'plan_obstacle_free_waypoints', side_effect=AssertionError):
                self.assertTrue(tamp._push_accessible(start, goal, .02, []))


class ProactiveTests(unittest.TestCase):
    def evaluate(self, data, **kwargs):
        with geometry_doubles():
            graph = tamp.build_dependency_graph(**data, pickable_exhausted=kwargs.get('pickable_exhausted', ()))
        return tamp.should_proactive_pick_place(0, graph, data['poses'], data['geometries'], data['targets'], **kwargs)

    def test_all_trigger_reasons(self):
        data = scene([[-.14, 0.], [0., 0.]], [[.14, 0.], [0., -.16]], ['T', 'square'])
        self.assertEqual(self.evaluate(data), (True, 'corridor_flyover'))
        data = scene([[0., .12]], [[0., 0.]], ['L'])
        self.assertEqual(self.evaluate(data), (True, 'back_edge_spawn'))
        data = scene([[-.10, -.10]], [[.10, -.10]], ['cross'])
        self.assertEqual(self.evaluate(data, full_random=True), (True, 'large_se2_transfer'))
        self.assertEqual(self.evaluate(data, n_objects=3), (True, 'large_se2_transfer'))
        self.assertEqual(self.evaluate(data), (False, ''))
        data = scene([[0., 0.]], [[.03, 0.]], ['asymmetric'])
        data['targets'][0][1].yaw = 1.8
        self.assertEqual(self.evaluate(data, proactive_pick_counts=[1]), (True, 'regrasp_yaw_finish'))
        self.assertEqual(self.evaluate(data, full_random=True), (True, 'large_se2_transfer'))

    def test_every_prerequisite_vetoes(self):
        base = scene([[-.1, -.1]], [[.1, -.1]], ['T'])
        for change, options in ((None, dict(pickable_exhausted={0})),
                                (None, dict(proactive_pick_counts=np.array([2]))),
                                (None, dict(pickable_shapes=())),
                                ('square', {})):
            data = copy.deepcopy(base)
            if change:
                data['geometries'][0].shape = change
            self.assertEqual(self.evaluate(data, full_random=True, **options), (False, ''))
        occupied = scene([[-.1, 0.], [.1, 0.]], [[.1, 0.], [0., -.15]], ['T', 'square'])
        self.assertEqual(self.evaluate(occupied, full_random=True), (False, ''))
        base['poses'][0] = base['targets'][0][1]
        self.assertEqual(self.evaluate(base, full_random=True), (False, ''))

    def test_coverage_boundary_and_normal_n2_small_push(self):
        data = scene([[0., 0.]], [[.07, 0.]], ['T'])
        self.assertEqual(self.evaluate(data), (False, ''))
        data['targets'][0][1].yaw = 2.
        for coverage, expected in ((.779, True), (.780, False)):
            data['geometries'][0].contains = lambda points, cov=coverage: np.array([cov])
            self.assertEqual(self.evaluate(data, full_random=True)[0], expected)


class ActionTests(unittest.TestCase):
    def test_acyclic_goal_chain_highest_indegree_and_trap_priority(self):
        data = scene([[-.15, 0.], [0., 0.], [.15, 0.]], [[0., 0.], [.15, 0.], [.15, -.16]])
        with geometry_doubles():
            self.assertEqual(schedule(data)['obj_idx'], 2)
        data['targets'][0] = ('square', Pose(np.array([.20, 0.])))
        # Isolate the lexicographic ranking when multiple tasks are unblocked.
        graph = dict(eff_deps=[set(), set(), {0, 1}], hard_deps=[set(), set(), {0}],
                     corridor_deps=[set(), set(), {1}], goal_traps=[set(), set(), set()],
                     cur_polys=[Box([0., 0., .01, .01])] * 3)
        with patch.object(tamp, 'build_dependency_graph', return_value=graph):
            self.assertEqual(schedule(data, allow_proactive_pick=False)['obj_idx'], 1)  # closer goal
            graph['corridor_deps'][1] = {0}
            self.assertEqual(schedule(data, allow_proactive_pick=False)['obj_idx'], 0)  # greater in-degree
            graph['goal_traps'][0] = {2}
            self.assertEqual(schedule(data, allow_proactive_pick=False)['obj_idx'], 1)  # avoids trap first
            graph['goal_traps'][0] = set()
            self.assertEqual(schedule(data, allow_proactive_pick=False, moved_blockers={0})['obj_idx'], 1)

    def test_clear_goal_flyover_direct_pick_and_opt_out(self):
        data = scene([[-.14, 0.], [0., 0.]], [[.14, 0.], [0., -.16]], ['T', 'square'],
                     completed=[False, True])
        with geometry_doubles():
            action = schedule(data)
            self.assertEqual((action['mode'], action['obj_idx'], action['reason']),
                             ('direct_pick_place', 0, 'corridor_flyover'))
            self.assertIs(action['staging_pose'], data['targets'][0][1])
            self.assertEqual(schedule(data, allow_proactive_pick=False)['mode'], 'push')

    def test_two_cycle_prefers_pinchable_and_convex_push(self):
        for shapes, expected in ((['T', 'square'], 'cycle_break_pick'),
                                 (['square', 'rectangle'], 'cycle_break_push')):
            data = scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [-.12, 0.]], shapes)
            with geometry_doubles():
                action = schedule(data)
            self.assertEqual(action['mode'], expected)
            self.assertEqual(action['cycle_sig'], (action['obj_idx'], (0, 1)))
            if expected == 'cycle_break_pick':
                self.assertEqual(action['obj_idx'], 0)

    def test_completed_blocker_preferred_and_broken_signatures_bound_cycles(self):
        data = scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [.12, 0.]], completed=[False, True])
        with geometry_doubles():
            action = schedule(data)
            self.assertEqual((action['mode'], action['obj_idx'], action['reason']),
                             ('cycle_break_push', 1, 'completed_blocker'))
            data['completed'][1] = False
            data['targets'][1] = ('square', data['poses'][0])
            first = schedule(data)
            second = schedule(data, broken_cycles={first['cycle_sig']})
            self.assertNotEqual(first['obj_idx'], second['obj_idx'])
            fallback = schedule(data, broken_cycles={first['cycle_sig'], second['cycle_sig']})
            self.assertEqual(fallback['mode'], 'push')
            self.assertEqual(schedule(data, moved_blockers={0, 1})['mode'], 'push')

    def test_no_staging_pick_to_push_and_final_fallback(self):
        data = scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [-.12, 0.]], ['T', 'square'])
        calls = []
        def staging(b, *args, pickable):
            calls.append((b, pickable))
            return (None, -np.inf) if pickable else (Pose([0., -.15]), 1.)
        with geometry_doubles(), patch.object(tamp, 'find_tamp_staging_pose', side_effect=staging):
            self.assertEqual(schedule(data)['mode'], 'cycle_break_push')
            self.assertEqual(calls[:2], [(0, True), (0, False)])
        with geometry_doubles(), patch.object(tamp, 'find_tamp_staging_pose', return_value=(None, -np.inf)):
            self.assertEqual(schedule(data)['reason'], 'least_blocked_fallback')

    def test_no_budget_no_task_and_no_input_mutation(self):
        data = scene([[0., 0.]], [[.1, 0.]])
        with geometry_doubles():
            before = copy.deepcopy(data)
            schedule(data)
            np.testing.assert_array_equal(data['poses'][0].xy, before['poses'][0].xy)
            self.assertEqual(data['completed'], before['completed'])
            self.assertIsNone(tamp.plan_tamp_action(**data, attempts=[20], budgets=[20]))
            data['completed'] = [True]
            self.assertIsNone(schedule(data))


class PinchTests(unittest.TestCase):
    def pinch(self, robot=None, yaw=0., dest_yaw=2.8, **kwargs):
        robot = robot or Robot()
        pose, geometry = Pose(np.array([0., -.16])), Geometry()
        geometry.symmetry = 1
        with robot_modules(), trace_calls('_ik_ok', '_move_hand') as trace, patch.object(
                escaper, 'find_grasp_chords', return_value=[(pose.xy, yaw + np.pi / 2, .048)]):
            result = escaper.execute_top_down_pinch_pull(
                robot, pose, [.06, .04], dest_yaw, geometry, tamp_pick_place=True, **kwargs)
        return result, robot, trace

    def test_expanded_signed_rotation_and_smooth_duration(self):
        for sign in (-1., 1.):
            result, robot, trace = self.pinch(dest_yaw=sign * 2.8)
            self.assertEqual(result, (6, True))
            moves = [a for name, a in trace if name == '_move_hand']
            self.assertAlmostEqual(moves[4]['yaw_end'] - moves[4]['yaw_start'], sign * 2.15)
            self.assertAlmostEqual(moves[4]['duration'], .35 + .25 * 2.15)
            self.assertEqual(moves[3]['target_xyz'][2], .818)
            self.assertEqual(moves[2]['target_xyz'][2], .748)
            self.assertEqual(moves[5]['target_xyz'][2], .752)
        result, _, trace = self.pinch(yaw=-2., dest_yaw=2.8)
        moves = [a for name, a in trace if name == '_move_hand']
        self.assertEqual(result, (6, True))
        self.assertAlmostEqual(moves[1]['duration'], .32 + .18 * 2.)

    def test_joint_limit_rejection_falls_back_to_125_then_zero(self):
        for cap, expected in ((1.5, 1.25), (.2, 0.)):
            robot = Robot()
            base = robot.pin.compute_inverse_kinematics
            def limited(index, target, **kwargs):
                q, ok, error = base(index, target, **kwargs)
                yaw = 2 * np.arctan2(target.q[2], target.q[1])
                # Return solver success with an invalid joint: strict checking must reject it.
                if abs(yaw) > cap:
                    q[6] = 5.
                return q, ok, error
            robot.pin.compute_inverse_kinematics = limited
            result, _, trace = self.pinch(robot)
            self.assertEqual(result, (6, True))
            carry = [a for name, a in trace if name == '_move_hand'][4]
            self.assertAlmostEqual(carry['yaw_end'] - carry['yaw_start'], expected)
            self.assertTrue(all(escaper.ik_within_limits(q, True, robot.active_mask, robot.limits)
                                for _, q in robot.physics))

    def test_large_clipped_rotation_is_accepted_and_tiny_clip_falls_back(self):
        for start_yaw, expected in ((1.10, 1.50), (2.40, 0.0)):
            with self.subTest(start_yaw=start_yaw):
                robot = Robot()
                base = robot.pin.compute_inverse_kinematics
                def reject_alternate_wrist(index, target, **kwargs):
                    q, ok, error = base(index, target, **kwargs)
                    if 2 * np.arctan2(target.q[2], target.q[1]) < -.1:
                        q[6] = 5.
                    return q, ok, error
                robot.pin.compute_inverse_kinematics = reject_alternate_wrist
                result, _, trace = self.pinch(robot, yaw=start_yaw, dest_yaw=1.80)
                self.assertEqual(result, (6, True))
                carry = [a for name, a in trace if name == '_move_hand'][4]
                # The 2.40 start clips to .20, so both nonzero candidates must decline.
                self.assertAlmostEqual(carry['yaw_end'] - carry['yaw_start'], expected)

    def test_all_three_midpoints_are_checked_before_physics(self):
        result, _, trace = self.pinch()
        self.assertEqual(result, (6, True))
        first_move = next(i for i, (name, _) in enumerate(trace) if name == '_move_hand')
        checks = [a for name, a in trace[:first_move] if name == '_ik_ok']
        self.assertEqual(len(checks), 11)
        self.assertEqual([a['allow_neutral_retry'] for a in checks], [True] + [False] * 10)
        for index, xyz, yaw in ((1, [0., -.13, .860], 0.), (5, [.03, -.06, .818], 1.075),
                                 (9, [.06, .04, .860], 1.075)):
            np.testing.assert_allclose(checks[index]['pt_xyz'], xyz)
            self.assertAlmostEqual(checks[index]['ang_z'], yaw)
        for midpoint in ([0., -.13, .860], [.03, -.06, .818]):
            robot = Robot()
            base = robot.pin.compute_inverse_kinematics
            def reject(index, target, **kwargs):
                q, ok, error = base(index, target, **kwargs)
                if np.allclose(target.p, midpoint):
                    q[6] = 5.
                return q, ok, error
            robot.pin.compute_inverse_kinematics = reject
            self.assertEqual(self.pinch(robot)[0], (0, False))
            self.assertFalse(robot.physics)

    def test_no_neutral_retry_after_initial_hover_and_no_motion_on_precheck_failure(self):
        _, _, trace = self.pinch()
        move = -1
        for name, args in trace:
            if name == '_move_hand':
                move += 1
            elif move >= 0:
                self.assertEqual(args['allow_neutral_retry'], move == 0)
        self.assertEqual(self.pinch(Robot('fail'))[0], (0, False))
        self.assertFalse(self.pinch(Robot('fail'))[1].physics)

    def test_precheck_allows_initial_neutral_seed_but_rejects_midflight_branch_jump(self):
        # The initial hover retries once in pre-check and once during live motion.
        for waypoint, expected, retries in (([0., -.10, .860], (6, True), 2),
                                           ([.03, -.06, .818], (0, False), 0)):
            with self.subTest(waypoint=waypoint):
                robot = Robot()
                base = robot.pin.compute_inverse_kinematics
                neutral_seed = robot.qpos.copy()
                neutral_seed[4] = 1.  # Mark the alternative IK branch.
                def require_neutral_branch(index, target, **kwargs):
                    q, ok, error = base(index, target, **kwargs)
                    if np.allclose(target.p, waypoint):
                        ok = bool(kwargs['initial_qpos'][4] == 1.)
                    return q, ok, error
                robot.pin.compute_inverse_kinematics = require_neutral_branch
                with patch.object(escaper, '_neutral_arm_seed', return_value=neutral_seed) as neutral:
                    result, _, _ = self.pinch(robot)
                self.assertEqual(result, expected)
                self.assertEqual(neutral.call_count, retries)
                if not expected[1]:
                    self.assertFalse(robot.physics)

    def test_reset_midpoint_veto_and_rotation_candidates_are_deduplicated(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        def reject_reset_midpoint(index, target, **kwargs):
            q, ok, error = base(index, target, **kwargs)
            yaw = 2 * np.arctan2(target.q[2], target.q[1])
            if np.allclose(target.p, [.06, .04, .860]) and any(
                    np.isclose(yaw, a) for a in (1.075, .625, 0.)):
                q[6] = 5.
            return q, ok, error
        robot.pin.compute_inverse_kinematics = reject_reset_midpoint
        self.assertEqual(self.pinch(robot)[0], (0, False))
        self.assertFalse(robot.physics)
        # For small yaw, +/-2.15 and +/-1.25 clamp to the same candidate.
        _, _, trace = self.pinch(dest_yaw=.4)
        checks = [a for name, a in trace[:next(i for i, (name, _) in enumerate(trace)
                                              if name == '_move_hand')] if name == '_ik_ok']
        self.assertEqual(len(checks), 11)
        _, failed, _ = self.pinch(Robot('fail'), dest_yaw=.4)
        self.assertEqual(len(failed.ik_calls), 4)  # .4 and 0, each with one neutral retry

    def test_live_intermediate_ik_failure_does_not_retry_neutral(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        failures = []
        def fail_live(index, target, **kwargs):
            q, ok, error = base(index, target, **kwargs)
            if robot.physics and .76 < target.p[2] < .79:
                failures.append(target.p.copy())
                return q, False, error
            return q, ok, error
        robot.pin.compute_inverse_kinematics = fail_live
        with patch.object(escaper, '_neutral_arm_seed', wraps=escaper._neutral_arm_seed) as neutral:
            result, _, _ = self.pinch(robot)
        self.assertEqual(result, (6, False))
        self.assertTrue(failures)
        self.assertEqual(neutral.call_count, 0)

    def test_false_opt_in_preserves_legacy_commands(self):
        a, b = Robot(), Robot()
        pose, geom = Pose(np.array([0., -.16])), Geometry()
        with robot_modules(), patch.object(escaper, 'find_grasp_chords', return_value=[(pose.xy, 0., .048)]):
            for robot, options in ((a, {}), (b, dict(tamp_pick_place=False))):
                self.assertEqual(escaper.execute_top_down_pinch_pull(robot, pose, [.06, .04], .4, geom,
                    enforce_joint_limits=True, prefer_rotation_headroom=True, **options), (6, True))
        self.assertEqual(len(a.ik_calls), len(b.ik_calls))
        self.assertEqual(len(a.physics), len(b.physics))
        for (na, qa), (nb, qb) in zip(a.physics, b.physics):
            self.assertEqual(na, nb)
            np.testing.assert_array_equal(qa, qb)


class IntegrationTests(unittest.TestCase):
    def test_cli_all_presets_defaults_and_cascade(self):
        args = ['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.', '--seeds', '1']
        for version in range(24, 36):
            parsed = multi.parse_args(args + ['--controller-preset', f'unified_v{version}'])
            self.assertTrue(parsed.use_subgoal and parsed.resilient_recovery)
        for runner, versions, default in ((r6, range(28, 36), 'unified_v28'),
                                           (r7, (32, 34, 35), 'unified_v34')):
            argv = ['--base', 'b', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'o']
            if runner is r7:
                argv += ['--phase4', 'p4']
            self.assertEqual(runner.parse_args(argv).controller, default)
            for version in versions:
                self.assertEqual(runner.parse_args(argv + ['--controller', f'unified_v{version}']).controller,
                                 f'unified_v{version}')
        tree = episode_tree()
        flags = [n for n in tree.body if isinstance(n, ast.Assign)
                 and any(assigns(n, f'unified_v{i}') for i in range(24, 35))]
        for version in range(24, 36):
            state = {f'unified_v{i}': i == version for i in range(24, 36)}
            execute(flags, state)
            self.assertEqual([i for i in range(24, 36) if state[f'unified_v{i}']],
                             list(range(24, 33)) + [34, 35] if version == 35 else
                             list(range(24, 33)) + [34] if version == 34 else list(range(24, version + 1)))
        self.assertFalse(inspect.signature(multi.run_multi_object_episode).parameters['unified_v35'].default)
        self.assertFalse(inspect.signature(escaper.execute_top_down_pinch_pull).parameters['tamp_pick_place'].default)

    def test_destination_retries_stop_on_partial_or_success_and_all_declines_bounded(self):
        for mode, count in (('cycle_break_pick', 5), ('direct_pick_place', 5)):
            action = dict(mode=mode, staging_pose=Pose(np.array([0., -.10])))
            with geometry_doubles(), patch.object(multi, 'execute_top_down_pinch_pull', return_value=(0, False)) as pinch:
                self.assertEqual(multi.execute_tamp_pick_candidates(object(), Pose(), Geometry(), [], action), (0, False))
                self.assertEqual(pinch.call_count, count)
                self.assertTrue(all(c.kwargs['tamp_pick_place'] for c in pinch.call_args_list))
            for result in ((3, False), (6, True), (0, True)):
                with geometry_doubles(), patch.object(multi, 'execute_top_down_pinch_pull', side_effect=[(0, False), result]) as pinch:
                    self.assertEqual(multi.execute_tamp_pick_candidates(object(), Pose(), Geometry(), [], action), result)
                    self.assertEqual(pinch.call_count, 2)

    def test_cycle_destination_offsets_preserve_interior_and_footprint_bounds(self):
        action = dict(mode='cycle_break_pick', staging_pose=Pose(np.array([.18, .085])))
        with geometry_doubles(), patch.object(multi, 'execute_top_down_pinch_pull', return_value=(0, False)) as pinch:
            multi.execute_tamp_pick_candidates(object(), Pose(), Geometry(), [], action)
            self.assertEqual(pinch.call_count, 3)
            for call in pinch.call_args_list:
                self.assertLessEqual(float(call.args[2][0]), .18)
                self.assertLessEqual(float(call.args[2][1]), .085)
        with geometry_doubles(), patch.object(multi, 'execute_top_down_pinch_pull') as pinch:
            from pointworld_robotwin_train.shapes import TABLE_REGION
            with patch.object(TABLE_REGION, 'buffer', return_value=SimpleNamespace(contains=lambda p: False)):
                self.assertEqual(multi.execute_tamp_pick_candidates(object(), Pose(), Geometry(), [], action), (0, False))
            pinch.assert_not_called()

    def test_early_step_logging_is_serializable_and_accounts_commands(self):
        stream, row = io.StringIO(), dict(total_commands=7, total_replans=1)
        action = dict(mode='cycle_break_pick', staging_pose=Pose(np.array([0., -.15])),
                      reason='cycle', cycle_sig=(0, (0, 1)))
        multi.log_tamp_step(stream, row, 2, 0, Geometry(), Pose(np.array([0., 0.])),
                            Pose(np.array([.1, 0.])), .987654, action, 8, False,
                            observed_coverage=.529123)
        logged = json.loads(stream.getvalue())
        self.assertEqual((row['total_commands'], row['total_replans']), (15, 2))
        self.assertEqual((logged['step'], logged['executed'], logged['recovery_mode']), (2, 8, 'cycle_break_pick'))
        self.assertEqual(logged['tamp_cycle_sig'], [0, [0, 1]])
        self.assertEqual(logged['coverage'], .9877)
        self.assertEqual(logged['observed_coverage'], .5291)
        self.assertEqual(logged['coverage_source'], 'ground_truth')
        self.assertFalse(logged['completed'])

    def run_pick_branch(self, mode, result, drift_mm=(0., 0., 0.), *, post_obs_cov=.5, gt_cov=.987654):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test).startswith('unified_v35 and tamp_pending_action is not None'))
        action = dict(mode=mode, obj_idx=0, staging_pose=Pose(np.array([0., -.15])),
                      reason='cycle', cycle_sig=(0, (0, 1)))
        data = scene([[0., 0.], [.12, 0.]], [[.12, 0.], [0., 0.]], ['T', 'square'])
        data['poses'][0].yaw = np.deg2rad(123.)
        fresh_pose = Pose([.15, 0.], 0.)
        top_points = [np.array([[.15, 0., .7705]]), np.array([[.12, 0., .7705]])]
        for i, geom in enumerate(data['geometries']):
            geom.fit = Mock(side_effect=lambda points, prev, i=i:
                            fresh_pose if i == 0 and prev is None else prev)
        poses = np.tile(np.eye(4), (2, 1, 1))
        def move(phase, outcome):
            # Mutate the same pose buffer to check that the baseline is copied.
            poses[0, 0, 3] += .1
            poses[1, 0, 3] += drift_mm[phase] / 1000
            return outcome
        state = dict(vars(multi), unified_v35=True, tamp_pending_action=action,
                     observed_poses=data['poses'], geometries=data['geometries'], targets=data['targets'],
                     completed=data['completed'], scenes=[{'bystanders': []}] * 2,
                     env=SimpleNamespace(poses=Mock(return_value=poses), cameras_rgbd=[], articulation=object(),
                                         capture_clip=Mock(return_value=object())), n_objects=2,
                     unified_v24=True, unified_v25=True, extra_camera=None,
                     gripper=SimpleNamespace(world_points=Mock(return_value=(None, None))),
                     rng=object(), actor_ids=[10, 11],
                     rgbd_scene=Mock(side_effect=[dict(top_points=p, bystanders=[]) for p in top_points]),
                     row=dict(total_commands=0, total_replans=0, pinch_rescues=0,
                        tamp_cycle_breaks=0, tamp_cycle_break_picks=0, tamp_cycle_break_pushes=0,
                        tamp_proactive_picks=0, namo_parks=0, bystander_disturbances_over_10mm=0),
                     attempts=[0, 0], budgets=[20, 20], proactive_pick_counts=[0, 0],
                     pickable_exhausted={1}, broken_cycles=set(), moved_blockers=set(),
                     current_idx=0, parking_target=None, total_step=1, stream=io.StringIO(), control=object(),
                     tamp_recheck_pick=True,
                     completion_thresholds=[.935, .925],
                     phase=Mock(return_value={'coverage': post_obs_cov}),
                     object_coverage=Mock(return_value=(gt_cov, gt_cov >= .9, None)),
                     execute_tamp_pick_candidates=Mock(side_effect=lambda *a: move(0, result)),
                     restore_pusher_wrist=Mock(side_effect=lambda *a, **k: move(1, (1, True))),
                     approach_tamp_object=Mock(side_effect=lambda *a: move(2, 2)))
        # Exercise the real RGB-D observation loop and inspect the fit seed, rather
        # than replacing observe_all with a mock that cannot catch stale tracking.
        observation = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.FunctionDef)
                           and n.name == 'observe_all')
        execute([observation], state)
        state['observe_all'] = Mock(wraps=state['observe_all'])
        state['top_points'] = top_points
        state['fresh_pose'] = fresh_pose
        # A real loop is required because successful/partial TAMP branches continue.
        loop = ast.For(target=ast.Name(id='_turn', ctx=ast.Store()), iter=ast.List(elts=[ast.Constant(1)], ctx=ast.Load()),
                       body=[copy.deepcopy(branch)], orelse=[])
        ast.fix_missing_locations(loop)
        with geometry_doubles(), patch.object(tamp, 'find_tamp_staging_pose', return_value=(Pose([0., -.15]), 1.)):
            execute([loop], state)
        return state

    def test_atomic_cycle_pick_success_partial_and_no_motion_fallback(self):
        for result in ((6, True), (3, False)):
            state = self.run_pick_branch('cycle_break_pick', result)
            self.assertIsNone(state['current_idx'])
            self.assertEqual(state['attempts'], [1, 0])
            self.assertEqual(state['moved_blockers'], {0})
            self.assertEqual(state['broken_cycles'], {(0, (0, 1))})
            self.assertFalse(state['pickable_exhausted'])
            self.assertEqual(state['row']['tamp_cycle_break_picks'], 1)
            self.assertEqual(state['row']['total_commands'], result[0] + 1)
            self.assertEqual(state['approach_tamp_object'].call_count, 0)
            self.assertEqual(len(state['stream'].getvalue().splitlines()), 1)
        state = self.run_pick_branch('cycle_break_pick', (0, False))
        self.assertEqual(state['pickable_exhausted'], {0, 1})
        self.assertEqual(state['park_deadline'], 12)
        self.assertEqual(state['row']['tamp_cycle_break_pushes'], 1)
        self.assertEqual(state['restore_pusher_wrist'].call_count, 0)

    def test_direct_pick_resumes_fine_push_with_fresh_observation(self):
        for result in ((6, True), (3, False), (0, False)):
            state = self.run_pick_branch('direct_pick_place', result)
            self.assertEqual(state['current_idx'], 0)
            self.assertEqual(state['proactive_pick_counts'][0], int(result[1]))
            self.assertEqual(state['attempts'][0], int(result[0] > 0))
            self.assertEqual(state['row']['tamp_proactive_picks'], int(result[1]))
            self.assertEqual(state['approach_tamp_object'].call_count, 1)
            self.assertEqual(state['observe_all'].call_count, 1)
            if result[0]:
                self.assertEqual(state['tamp_recheck_pick'], result[1])
            else:
                self.assertIn(0, state['pickable_exhausted'])

    def test_pick_invalidates_local_fit_seed_before_rgbd_observation(self):
        for mode in ('direct_pick_place', 'cycle_break_pick'):
            for result in ((6, True), (3, False)):
                with self.subTest(mode=mode, result=result):
                    state = self.run_pick_branch(mode, result)
                    fit = state['geometries'][0].fit
                    fit.assert_called_once()
                    self.assertIs(fit.call_args.args[0], state['top_points'][0])
                    self.assertIsNone(fit.call_args.args[1])
                    self.assertIs(state['observed_poses'][0], state['fresh_pose'])
                    # Other objects retain their local tracker seed.
                    self.assertIsNotNone(state['geometries'][1].fit.call_args.args[1])
                    state['observe_all'].assert_called_once_with(verify=True)
                    if mode == 'direct_pick_place':
                        self.assertIs(state['approach_tamp_object'].call_args.args[1], state['fresh_pose'])

    def test_completed_direct_pick_stays_lifted_and_clears_recheck(self):
        for result in ((6, True), (3, False)):
            for coverage in (.934999, .935, .987):
                with self.subTest(result=result, coverage=coverage):
                    state = self.run_pick_branch('direct_pick_place', result, post_obs_cov=coverage)
                    solved = coverage >= state['completion_thresholds'][0]
                    self.assertEqual(state['approach_tamp_object'].call_count, int(not solved))
                    self.assertEqual(state['tamp_recheck_pick'], bool(result[1] and not solved))
                    self.assertEqual(state['row']['total_commands'], result[0] + 1 + 2 * int(not solved))
                    self.assertEqual(state['current_idx'], 0)
                    # Completion is verified by the next episode observation.
                    self.assertFalse(state['completed'][0])

    def test_pick_telemetry_keeps_ground_truth_out_of_completion_decision(self):
        for observed, actual in ((.529123, .987654), (.987654, .529123)):
            state = self.run_pick_branch('direct_pick_place', (6, True),
                                         post_obs_cov=observed, gt_cov=actual)
            logged = json.loads(state['stream'].getvalue())
            self.assertEqual(logged['coverage'], round(actual, 4))
            self.assertEqual(logged['observed_coverage'], round(observed, 4))
            self.assertEqual(state['approach_tamp_object'].call_count, int(observed < .935))
            state['object_coverage'].assert_called_once_with(
                state['env'], 0, state['geometries'][0], state['targets'][0][1])

    def test_corner_and_short_pull_invalidate_only_v35_after_motion(self):
        tree = episode_tree()
        for mode in ('corner_reset_pull', 'short_rear_pull'):
            branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                          and (ast.unparse(n.test).startswith('unified_v27 and') if mode == 'corner_reset_pull'
                               else ast.unparse(n.test).startswith('not pinch_done and rear_micro_pull')))
            for version in range(24, 36):
                for commands in (0, 3, 6):
                    with self.subTest(mode=mode, version=version, commands=commands):
                        pose = Pose([.1, .12])
                        state = dict(vars(multi), idx=0, obs_pose=pose, observed_poses=[pose], obs_y=.12,
                                     geom=Geometry(), final_goal=Pose(), sc={'bystanders': []},
                                     env=SimpleNamespace(poses=Mock(return_value=np.eye(4)[None])),
                                     pinch_counts=[0], short_pull_counts=[0], edge_stages={}, deadlock_queue=[],
                                     row=dict(wrist_restores=0, wrist_restore_failures=0,
                                              short_pull_attempts=0, short_pulls=0),
                                     execute_tilted_back_edge_pull=Mock(return_value=(commands, commands == 6)),
                                     restore_pusher_wrist=Mock(return_value=(1, True)))
                        state.update({f'unified_v{i}': i <= version for i in range(24, 36)})
                        execute(branch.body, state)
                        if version == 35 and commands > 0:
                            self.assertIsNone(state['observed_poses'][0])
                        else:
                            self.assertIs(state['observed_poses'][0], pose)

    def test_reactive_pinch_invalidates_before_success_observation_or_partial_exit(self):
        loop = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == 'd_xy')
        for version in range(24, 36):
            for commands, ok in ((0, False), (3, False), (6, True)):
                with self.subTest(version=version, commands=commands, ok=ok):
                    pose, fresh = Pose(yaw=np.deg2rad(123.)), Pose([.15, 0.])
                    state = dict(vars(multi), idx=0, obs_pose=pose, observed_poses=[pose],
                                 geom=Geometry(), env=object(), sc={'bystanders': []},
                                 cand_dests=[fresh.xy], need_p_back=False, lift_over_bystanders=True,
                                 all_back_first=False, rescue_goal=fresh, active_goal=fresh, final_goal=fresh,
                                 parking_target=None, resilient_recovery=True, phase_a_transfer=True,
                                 pinch_counts=[0], row=dict(wrist_restores=0, wrist_restore_failures=0,
                                                           pinch_rescues=0),
                                 memory=SimpleNamespace(stagnant=9), finish_recheck_objects=set(),
                                 execute_top_down_pinch_pull=Mock(return_value=(commands, ok)),
                                 restore_pusher_wrist=Mock(return_value=(1, True)),
                                 compute_active_subgoal=Mock(return_value=(fresh, None, None)),
                                 clamp_back_wall_subgoal=Mock(return_value=fresh),
                                 find_safe_approach_xy=Mock(return_value=fresh.xy),
                                 safe_transit_and_descend=Mock(return_value=2))
                    state.update({f'unified_v{i}': i <= version for i in range(24, 36)})
                    def observe(**kwargs):
                        if version == 35:
                            self.assertIsNone(state['observed_poses'][0])
                        else:
                            self.assertIs(state['observed_poses'][0], pose)
                        state['observed_poses'][0] = fresh
                        return [{'bystanders': []}], None, None
                    state['observe_all'] = Mock(side_effect=observe)
                    execute([loop], state)
                    self.assertEqual(state['observe_all'].call_count, int(ok))
                    if ok:
                        self.assertIs(state['observed_poses'][0], fresh)
                    elif version == 35 and commands > 0:
                        self.assertIsNone(state['observed_poses'][0])
                    else:
                        self.assertIs(state['observed_poses'][0], pose)

    def test_pick_drift_includes_wrist_and_approach_but_excludes_active_object(self):
        for mode in ('cycle_break_pick', 'direct_pick_place'):
            for result in ((6, True), (3, False)):
                for drift in ((0., 0., 0.), (10., 0., 0.), (6., 6.346, 4.)):
                    with self.subTest(mode=mode, result=result, drift=drift):
                        state = self.run_pick_branch(mode, result, drift)
                        expected = sum(drift[:2]) + (drift[2] if mode == 'direct_pick_place' else 0.)
                        logged = json.loads(state['stream'].getvalue())
                        self.assertEqual(logged['bystander_drift_mm'], round(expected, 2))
                        self.assertEqual(state['row']['bystander_disturbances_over_10mm'], int(expected > 10.))

    def test_same_object_push_preserves_stall_counters_memory_and_planner(self):
        tree = episode_tree()
        assignment = next(n for n in ast.walk(tree) if assigns(n, 'tamp_switch'))
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                      and ast.unparse(n.test).startswith('tamp_switch or'))
        counters = dict(macro_stall=10, anchor_stall=14, obj_stalled=8, no_best_gain=9,
                        no_se2_prog=11, steps_since_cov_gain=12, reposition_streak=3, pinch_cooldown=4)
        memory, planner, rejected = object(), object(), {'blocked contact'}
        state = dict(counters, tamp_pending_action=dict(mode='push', obj_idx=0), current_idx=0,
                     parking_target=None, override_park=None, yield_to=None,
                     completed=[False], attempts=[10], budgets=[20],
                     memory=memory, planner=planner, rejected_contacts=rejected)
        loop = ast.For(target=ast.Name(id='_turn', ctx=ast.Store()), iter=ast.List(elts=[ast.Constant(1)], ctx=ast.Load()),
                       body=copy.deepcopy([assignment, branch]), orelse=[])
        ast.fix_missing_locations(loop)
        execute([loop], state)
        self.assertFalse(state['tamp_switch'])
        self.assertEqual({name: state[name] for name in counters}, counters)
        self.assertIs(state['memory'], memory)
        self.assertIs(state['planner'], planner)
        self.assertEqual(rejected, {'blocked contact'})
        for action, parking in ((dict(mode='push', obj_idx=1), None),
                                (dict(mode='direct_pick_place', obj_idx=0), None),
                                (dict(mode='cycle_break_push', obj_idx=0), None),
                                (dict(mode='push', obj_idx=0), Pose())):
            self.assertTrue(execute([assignment], state | dict(tamp_pending_action=action,
                                                              parking_target=parking))['tamp_switch'])

    def test_scheduler_exact_stall_boundaries_and_proactive_layout_gate(self):
        tree = episode_tree()
        assignment = next(n for n in ast.walk(tree) if assigns(n, 'schedule_tamp'))
        base = dict(current_idx=0, completed=[False, False], attempts=[0, 0], budgets=[20, 20],
                    tamp_recheck_pick=False, parking_target=None, deadlock_queue=[],
                    macro_stall=0, anchor_stall=0, swept_veto_streak=0)
        for changes, expected in (({}, False), ({'current_idx': None}, True),
                                  ({'completed': [True, False]}, True),
                                  ({'attempts': [20, 0]}, True), ({'tamp_recheck_pick': True}, True),
                                  ({'macro_stall': 5, 'anchor_stall': 5, 'swept_veto_streak': 2}, False),
                                  ({'macro_stall': 6}, True), ({'anchor_stall': 6}, True),
                                  ({'swept_veto_streak': 3}, True),
                                  ({'macro_stall': 6, 'parking_target': Pose()}, False),
                                  ({'anchor_stall': 6, 'deadlock_queue': [object()]}, False)):
            self.assertEqual(execute([assignment], base | changes)['schedule_tamp'], expected)
        for counter in ('macro_stall', 'anchor_stall'):
            for value in range(5, 16):
                with self.subTest(counter=counter, value=value):
                    self.assertEqual(execute([assignment], base | {counter: value})['schedule_tamp'],
                                     value in (6, 10, 14))
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'unified_v35' and assignment in n.body)
        for random, n, allow in ((False, 2, False), (True, 2, True), (False, 3, True)):
            planner = Mock(return_value=dict(mode='push', obj_idx=0))
            state = dict(base, unified_v35=True, current_idx=None, full_random=random, n_objects=n,
                         plan_tamp_action=planner, observed_poses=[], geometries=[], targets=[],
                         moved_blockers={1}, broken_cycles={(1, (0, 1))}, pickable_exhausted={0},
                         proactive_pick_counts=[0] * n)
            # Execute the true arm, whose None-action branch contains a break.
            loop = ast.For(target=ast.Name(id='_turn', ctx=ast.Store()), iter=ast.List(elts=[ast.Constant(1)], ctx=ast.Load()),
                           body=copy.deepcopy(branch.body), orelse=[])
            ast.fix_missing_locations(loop)
            execute([loop], state)
            self.assertEqual(planner.call_count, 1)
            self.assertEqual(planner.call_args.kwargs['allow_proactive_pick'], allow)
            self.assertIs(planner.call_args.kwargs['pickable_exhausted'], state['pickable_exhausted'])
            self.assertIs(planner.call_args.kwargs['broken_cycles'], state['broken_cycles'])

    def test_cycle_push_budget_and_completed_blocker_remains_active(self):
        tree = episode_tree()
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "tamp_pending_action['mode'] == 'cycle_break_push'")
        action = dict(mode='cycle_break_push', obj_idx=0, staging_pose=Pose([0., -.15]), cycle_sig=(0, (0, 1)))
        state = dict(tamp_pending_action=action, next_idx=0, budgets=[20], attempts=[19],
                     broken_cycles=set(), moved_blockers=set(),
                     row=dict(tamp_cycle_breaks=0, tamp_cycle_break_pushes=0, namo_parks=0))
        execute([branch], state)
        self.assertEqual(state['budgets'], [31])
        self.assertIs(state['parking_target'], action['staging_pose'])
        self.assertEqual(state['broken_cycles'], {(0, (0, 1))})
        self.assertEqual(state['moved_blockers'], {0})
        guard = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                     and ast.unparse(n.test).startswith('unified_v35 and i == current_idx'))
        for enabled, parking, expected in ((True, Pose(), False), (True, None, True), (False, Pose(), True)):
            self.assertEqual(execute([guard], dict(unified_v35=enabled, i=0, current_idx=0,
                                                  parking_target=parking, ok=True))['ok'], expected)

    def test_exhaustion_resets_only_after_completion_or_another_objects_motion(self):
        tree = episode_tree()
        movement = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                        and ast.unparse(n.test) == 'unified_v35 and tamp_reference_xy is not None')
        completion = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                          and ast.unparse(n.test) == 'unified_v35'
                          and any(assigns(x, 'tamp_reference_completed') for x in n.body))
        for active, displacement, cleared in ((0, .026, True), (0, .024, False), (1, .026, False)):
            state = dict(unified_v35=True, tamp_reference_xy=[np.zeros(2), np.zeros(2)],
                         tamp_last_active=active, observed_poses=[Pose(), Pose([displacement, 0.])],
                         pickable_exhausted={0}, np=np)
            execute([movement], state)
            self.assertEqual(not state['pickable_exhausted'], cleared)
        for previous, completed, cleared in (([False, False], [False, True], True),
                                             ([True, False], [True, False], False)):
            state = dict(unified_v35=True, tamp_reference_completed=previous, completed=completed,
                         observed_poses=[Pose(), Pose()], current_idx=0, pickable_exhausted={0})
            execute([completion], state)
            self.assertEqual(not state['pickable_exhausted'], cleared)


if __name__ == '__main__':
    unittest.main()
