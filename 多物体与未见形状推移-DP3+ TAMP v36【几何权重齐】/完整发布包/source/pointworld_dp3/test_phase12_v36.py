"""Offline v36 regressions: synthetic observed geometry and recorded robot commands.

No simulator, checkpoints, evaluation seeds or manifests are used. On Windows,
run unittest with the earlier suites' in-memory fcntl import stub.
"""
import ast
import copy
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pointworld_dp3 import contact_escaper as escaper, multi_object as multi, tamp_planner as tamp
from pointworld_dp3 import train_bystander_r6 as runner
from pointworld_dp3.test_phase3b import Pose, Geometry
from pointworld_dp3.test_phase4 import geometry_doubles
from pointworld_dp3.test_phase5 import assigns, episode_tree, execute
from pointworld_dp3.test_phase7 import robot_modules
from pointworld_dp3.test_phase9 import trace_calls
from pointworld_dp3.test_phase11_tamp import scene, schedule
from pointworld_dp3.test_unified_v26 import Robot


class HighCarryTests(unittest.TestCase):
    def pinch(self, robot=None, chords=None, **options):
        robot = robot or Robot()
        pose = Pose([0., -.16])
        chords = chords or [(pose.xy, np.pi / 2, .048)]
        geometry = Geometry(); geometry.symmetry = 1
        with robot_modules(), patch.object(escaper, 'find_grasp_chords', return_value=chords), \
                trace_calls('_move_hand', '_ik_ok', '_drive_fingers') as trace:
            result = escaper.execute_top_down_pinch_pull(
                robot, pose, [.06, .04], 1.8, geometry, **options)
        return result, robot, trace

    def test_high_tier_settle_closed_fingers_and_gentle_descent(self):
        result, robot, trace = self.pinch(tamp_high_carry=True)
        self.assertEqual(result, (6, True))
        moves = [a for n, a in trace if n == '_move_hand']
        self.assertAlmostEqual(moves[0]['target_xyz'][2], .868)
        self.assertAlmostEqual(moves[3]['target_xyz'][2], .848)
        self.assertAlmostEqual(moves[4]['target_xyz'][2], .848)
        self.assertAlmostEqual(moves[3]['duration'], .34)
        self.assertAlmostEqual(moves[5]['duration'], .26)
        hold = next(i for i, (steps, _) in enumerate(robot.physics) if steps == 18)
        np.testing.assert_allclose(robot.physics[hold][1][:3], [0., -.16, .848])
        np.testing.assert_array_equal(robot.physics[hold][1][-2:], [0., 0.])
        np.testing.assert_array_equal(robot.physics[hold - 1][1], robot.physics[hold][1])
        self.assertGreater(robot.physics[hold + 1][1][0], robot.physics[hold][1][0])
        self.assertAlmostEqual(robot.physics[hold + 1][1][2], .848)

    def test_entire_upper_tier_exhausted_before_lower_tier(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        def reject_high(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            return q, ok and not np.isclose(target.p[2], .848), err
        robot.pin.compute_inverse_kinematics = reject_high
        chords = [(np.array([x, -.16]), np.pi / 2, .048) for x in (0., .01)]
        result, robot, trace = self.pinch(robot, chords, tamp_high_carry=True)
        self.assertEqual(result, (6, True))
        first_move = next(i for i, (n, _) in enumerate(trace) if n == '_move_hand')
        checks = [a for n, a in trace[:first_move] if n == '_ik_ok']
        lower = next(i for i, a in enumerate(checks) if np.isclose(a['pt_xyz'][2], .860))
        high = [a for a in checks[:lower] if np.isclose(a['pt_xyz'][2], .848)]
        # Three rotations, two chords; each candidate fails at the upper carry check.
        self.assertGreaterEqual(len(high), 6)
        self.assertEqual({round(a['ang_z'], 4) for a in high}, {0.})
        self.assertEqual({round(a['pt_xyz'][0], 4) for a in high}, {0., .01})
        moves = [a for n, a in trace if n == '_move_hand']
        self.assertAlmostEqual(moves[3]['target_xyz'][2], .818)
        self.assertAlmostEqual(moves[3]['duration'], .28)
        self.assertAlmostEqual(moves[5]['duration'], .22)
        self.assertEqual(sum(steps == 18 for steps, _ in robot.physics), 1)

    def test_later_upper_candidate_wins_before_any_lower_candidate(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        def reject_first_chord(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            return q, ok and not (np.isclose(target.p[2], .848) and np.isclose(target.p[0], 0.)), err
        robot.pin.compute_inverse_kinematics = reject_first_chord
        chords = [(np.array([x, -.16]), np.pi / 2, .048) for x in (0., .01)]
        result, _, trace = self.pinch(robot, chords, tamp_high_carry=True)
        self.assertEqual(result, (6, True))
        moves = [a for n, a in trace if n == '_move_hand']
        np.testing.assert_allclose(moves[3]['target_xyz'], [.01, -.16, .848])
        self.assertFalse(any(np.isclose(a['pt_xyz'][2], .818) for n, a in trace if n == '_ik_ok'))

    def test_low_start_uses_continuous_seed_precheck_and_live(self):
        for xy in ((.03, -.10), (.03, .16)):
            robot = Robot()
            robot.qpos[:3] = [*xy, .755]
            with patch.object(escaper, '_neutral_arm_seed', side_effect=AssertionError('low branch flip')):
                result, _, trace = self.pinch(robot, tamp_high_carry=True)
            self.assertEqual(result, (6, True))
            checks = [a for n, a in trace if n == '_ik_ok']
            self.assertTrue(all(not a['allow_neutral_retry'] for a in checks))
            np.testing.assert_allclose(checks[0]['q_init'], [*xy, .755, 0., 0., 0., 0., .04, .04])
            move = next(a for n, a in trace if n == '_move_hand')
            np.testing.assert_allclose(move['target_xyz'],
                [xy[0] * .85, .13, .868] if xy[1] > .14 else [*xy, .868])
            self.assertAlmostEqual(move['duration'], .24)

    def test_low_lift_ik_failure_declines_without_neutral_retry_or_physics(self):
        robot = Robot('fail')
        robot.qpos[2] = .755
        with patch.object(escaper, '_neutral_arm_seed', side_effect=AssertionError('branch flip')):
            self.assertEqual(self.pinch(robot, tamp_high_carry=True)[0], (0, False))
        self.assertFalse(robot.physics)

    def test_safe_high_start_can_retry_initial_hover(self):
        _, _, trace = self.pinch(tamp_high_carry=True)
        first_check = next(a for n, a in trace if n == '_ik_ok')
        first_move = next(a for n, a in trace if n == '_move_hand')
        self.assertTrue(first_check['allow_neutral_retry'])
        self.assertTrue(first_move['allow_neutral_retry'])

    def test_neutral_branch_retry_is_available_only_from_safe_initial_hover(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        neutral = robot.qpos.copy(); neutral[4] = 1.
        def require_neutral(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            if np.allclose(target.p, [0., -.1, .868]):
                ok = kwargs['initial_qpos'][4] == 1.
            return q, ok, err
        robot.pin.compute_inverse_kinematics = require_neutral
        with patch.object(escaper, '_neutral_arm_seed', return_value=neutral) as retry:
            self.assertEqual(self.pinch(robot, tamp_high_carry=True)[0], (6, True))
        self.assertEqual(retry.call_count, 2)  # Pre-check and live safe hover.

    def test_failed_live_low_lift_never_retries_neutral_or_cleans_up_laterally(self):
        robot = Robot()
        robot.qpos[2] = .755
        base = robot.pin.compute_inverse_kinematics
        def fail_intermediate(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            # Endpoints pass pre-check; the first live low-lift substep fails.
            return q, ok and not (.755 < target.p[2] < .810), err
        robot.pin.compute_inverse_kinematics = fail_intermediate
        with patch.object(escaper, '_neutral_arm_seed', side_effect=AssertionError('low retry')):
            result, _, trace = self.pinch(robot, tamp_high_carry=True)
        self.assertEqual(result, (6, False))
        moves = [a for n, a in trace if n == '_move_hand']
        for move in moves:
            np.testing.assert_allclose(move['target_xyz'][:2], [0., -.1])
        self.assertFalse(any(steps == 18 for steps, _ in robot.physics))

    def test_false_flag_preserves_full_v35_motion_trace(self):
        a, ra, ta = self.pinch(tamp_pick_place=True)
        b, rb, tb = self.pinch(tamp_pick_place=True, tamp_high_carry=False)
        self.assertEqual(a, b)
        self.assertEqual(len(ta), len(tb))
        for (na, qa), (nb, qb) in zip(ra.physics, rb.physics):
            self.assertEqual(na, nb)
            np.testing.assert_array_equal(qa, qb)
        self.assertFalse(any(n == 18 for n, _ in ra.physics))


class StagingTests(unittest.TestCase):
    def test_three_cycle_staging_maximizes_actual_unblocking_and_avoids_corridors(self):
        starts = [[-.14, -.12], [.14, -.12], [0., .06]]
        data = scene(starts, starts[1:] + starts[:1], ['L', 'rectangle', 'square'])
        with geometry_doubles():
            from pointworld_robotwin_train.shapes import footprint, TABLE_REGION
            from shapely.geometry import LineString
            graph = tamp.build_dependency_graph(**data)
            self.assertEqual(tamp.find_dependency_cycles(graph, data['completed']), [((0, 1, 2), 'cycle')])
            pose, score = tamp.find_tamp_staging_pose(0, **data, pickable=True, unified_v36=True)
            self.assertIsNotNone(pose)
            poly = footprint('L', pose.xy, pose.yaw)
            for j in (1, 2):
                self.assertFalse(poly.intersects(LineString([data['poses'][j].xy,
                    data['targets'][j][1].xy]).buffer(.056)))
            def unblocked(candidate):
                hypothetical = dict(data, poses=[candidate] + data['poses'][1:])
                deps = tamp.build_dependency_graph(**hypothetical)['eff_deps']
                return sum(not deps[j] for j in (1, 2))
            counts = []
            for x in np.linspace(-.18, .18, 13):
                for y in np.linspace(-.20, .105, 13):
                    for yaw in (0., np.pi / 2):
                        candidate = Pose([x, y], yaw)
                        p = footprint('L', candidate.xy, yaw)
                        if (np.linalg.norm(candidate.xy - data['poses'][0].xy) >= .075
                                and TABLE_REGION.buffer(-.022).contains(p)
                                and all(p.distance(graph['cur_polys'][j]) >= .032
                                        and p.distance(graph['goal_polys'][j]) >= .024 for j in (1, 2))):
                            counts.append(unblocked(candidate))
            self.assertGreater(unblocked(pose), 0)
            self.assertEqual(unblocked(pose), max(counts))
            cur_dist = min(poly.distance(graph['cur_polys'][j]) for j in (1, 2))
            goal_dist = min(poly.distance(graph['goal_polys'][j]) for j in (1, 2))
            base_score = (5. + 1.5 * min(cur_dist, .12) + 1.2 * min(goal_dist, .10)
                          - .8 * max(0., pose.xy[1] - .05)
                          - .5 * np.linalg.norm(pose.xy - data['poses'][0].xy)
                          - .25 * np.linalg.norm(pose.xy - data['targets'][0][1].xy))
            self.assertAlmostEqual(score - base_score, 2.5 * unblocked(pose))
            other, other_score = tamp.find_tamp_staging_pose(0, **data, pickable=True, unified_v36=True)
            np.testing.assert_array_equal(other.xy, pose.xy)
            self.assertEqual(score, other_score)

    def test_third_blocker_and_exhausted_pick_still_block_after_relocation(self):
        data = scene([[-.14, 0.], [0., 0.], [.14, 0.]],
                     [[0., 0.], [.14, 0.], [-.14, 0.]], ['L', 'rectangle', 'T'])
        with geometry_doubles():
            pose, score = tamp.find_tamp_staging_pose(0, **data, pickable=True,
                                                     unified_v36=True, pickable_exhausted={2})
            hypothetical = dict(data, poses=[pose] + data['poses'][1:])
            graph = tamp.build_dependency_graph(**hypothetical, pickable_exhausted={2})
            self.assertIn(2, graph['eff_deps'][1])
            self.assertFalse(graph['pick_clear'][2])
            self.assertIsNotNone(pose)

    def test_nonpickable_still_requires_push_route_all_three_passes(self):
        data = scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [-.12, 0.]])
        with geometry_doubles(), patch.object(tamp, '_push_accessible', return_value=False) as route:
            self.assertEqual(tamp.find_tamp_staging_pose(0, **data, unified_v36=True), (None, float('-inf')))
            self.assertGreater(route.call_count, 3)

    def test_v36_retains_the_exact_three_clearance_passes(self):
        from pointworld_dp3.test_phase4 import Box
        data = scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [-.12, 0.]])
        for cur_clr, goal_clr, passes in ((.032, .024, 1), (.024, .014, 2),
                                          (.016, .006, 3), (.015, .006, None)):
            current = object()
            goal = SimpleNamespace(distance=lambda p: goal_clr)
            class Candidate(Box):
                def distance(self, other):
                    return cur_clr if other is current else goal_clr
            def footprint(shape, xy, yaw):
                return Candidate([*(np.asarray(xy) - .018), *(np.asarray(xy) + .018)])
            graph = dict(hard_deps=[set(), {0}], corridor_deps=[set(), set()])
            with geometry_doubles():
                shapes = sys.modules['pointworld_robotwin_train.shapes']
                with patch.object(tamp, '_polygons', return_value=([current] * 2, [goal] * 2)), \
                        patch.object(tamp, 'build_dependency_graph', return_value=graph), \
                        patch.object(shapes, 'footprint', side_effect=footprint) as footprints:
                    pose, _ = tamp.find_tamp_staging_pose(0, **data, pickable=True, unified_v36=True)
                    self.assertEqual(pose is not None, passes is not None)
                    self.assertEqual(footprints.call_count, 13 * 13 * 2 * (passes or 3))

    def test_planner_forwards_version_and_pick_exhaustion(self):
        data = scene([[-.12, 0.], [.12, 0.]], [[.12, 0.], [-.12, 0.]], ['L', 'rectangle'])
        with geometry_doubles(), patch.object(tamp, 'find_tamp_staging_pose', return_value=(Pose([0., -.18]), 1.)) as find:
            action = schedule(data, unified_v36=True, pickable_exhausted={1})
        self.assertEqual(action['mode'], 'cycle_break_pick')
        self.assertTrue(all(c.kwargs['unified_v36'] for c in find.call_args_list))
        self.assertTrue(all(c.kwargs['pickable_exhausted'] == {1} for c in find.call_args_list))


# Execute the production scheduler and switching code in a single real loop,
# including all state updates and None guards, without constructing a simulator.
def scheduler_nodes():
    for node in ast.walk(episode_tree()):
        body = getattr(node, 'body', [])
        if isinstance(body, list) and any(assigns(n, 'preferred_after_park') for n in body):
            start = next(i for i, n in enumerate(body) if assigns(n, 'preferred_after_park'))
            end = next(i for i, n in enumerate(body) if isinstance(n, ast.If)
                       and ast.unparse(n.test).startswith('unified_v35 and tamp_pending_action is not None'))
            return body[start:end]
    raise AssertionError('scheduler missing')


def run_scheduler(**changes):
    data = scene([[-.12, 0.], [-.05, 0.]], [[.14, 0.], [-.05, -.16]])
    state = dict(vars(multi), **{f'unified_v{i}': i != 33 for i in range(24, 37)})
    state.update(observed_poses=data['poses'], geometries=data['geometries'], targets=data['targets'],
        completed=data['completed'], attempts=[6, 0], budgets=[20, 20], n_objects=2,
        current_idx=0, full_random=False, macro_stall=6, anchor_stall=0, swept_veto_streak=0,
        parking_target=None, park_deadline=None, resume_after_park=None, just_parked_idx=None,
        tamp_parking_action=None, tamp_recheck_pick=False, deadlock_queue=[], moved_blockers=set(),
        broken_cycles=set(), pickable_exhausted=set(), proactive_pick_counts=[0, 0],
        blocker_recovery=True, adaptive_layout=True, unfinished=[0, 1], observed_goals=[.5, .5],
        yielded_objects=set(), row=dict(blocker_parks=0, namo_parks=0, early_yields=0, total_commands=0),
        use_subgoal=False, scenes=[dict(bystanders=[])] * 2, seed=1,
        env=SimpleNamespace(tip_position=lambda: np.array([0., -.1, .84]), path_costs=object()),
        plan_tamp_action=Mock(return_value=dict(mode='push', obj_idx=0, reason='topological_unblocked')),
        rank_override_blockers=Mock(return_value=[1]),
        find_temporary_parking_pose=Mock(return_value=Pose([-.05, -.16])),
        find_safe_approach_xy=Mock(return_value=np.array([0., -.1])),
        safe_transit_and_descend=Mock(return_value=2), observe_all=Mock(return_value=([dict(bystanders=[])] * 2, None, None)),
        rejected_contacts=set(), finish_recheck_objects=set(), Memory=Mock(), mppi=SimpleNamespace(MPPI=Mock()),
        namo_parked_objects=set(), max_namo_parks=2)
    state.update(changes)
    with geometry_doubles():
        from pointworld_robotwin_train.shapes import footprint
        state['footprint'] = footprint
        loop = ast.For(target=ast.Name(id='_turn', ctx=ast.Store()),
                       iter=ast.List(elts=[ast.Constant(1)], ctx=ast.Load()),
                       body=copy.deepcopy(scheduler_nodes()), orelse=[])
        ast.fix_missing_locations(loop)
        execute([loop], state)
    return state


class SchedulerTests(unittest.TestCase):
    def test_unscheduled_tamp_stall_windows_still_override_park(self):
        for anchor, macro in ((7, 3), (8, 3), (0, 8)):
            for random in (False, True):
                with self.subTest(anchor_stall=anchor, macro_stall=macro, full_random=random):
                    state = run_scheduler(anchor_stall=anchor, macro_stall=macro, full_random=random)
                    self.assertFalse(state['schedule_tamp'])
                    state['plan_tamp_action'].assert_not_called()
                    self.assertIsNone(state['tamp_pending_action'])
                    self.assertEqual(state['current_idx'], 1)
                    self.assertIs(state['parking_target'], state['find_temporary_parking_pose'].return_value)
                    self.assertEqual(state['resume_after_park'], 0)
                    self.assertEqual(state['park_deadline'], 12)
                    self.assertEqual(state['moved_blockers'], {1})
                    self.assertEqual(state['row']['blocker_parks'], 1)
                    self.assertEqual(state['row']['namo_parks'], 1)
                    self.assertEqual(state['row']['early_yields'], 0)
                    self.assertEqual(state['rank_override_blockers'].call_args.kwargs['severe_stall'],
                                     anchor >= 8 or macro >= 8)
                    state['safe_transit_and_descend'].assert_called_once()

    def test_unscheduled_tamp_stall_windows_still_yield_without_park(self):
        for anchor, macro in ((7, 3), (8, 3), (0, 8)):
            for random in (False, True):
                with self.subTest(anchor_stall=anchor, macro_stall=macro, full_random=random):
                    state = run_scheduler(anchor_stall=anchor, macro_stall=macro, full_random=random,
                                          find_temporary_parking_pose=Mock(return_value=None))
                    self.assertFalse(state['schedule_tamp'])
                    state['plan_tamp_action'].assert_not_called()
                    self.assertIsNone(state['tamp_pending_action'])
                    self.assertEqual(state['current_idx'], 1)
                    self.assertIsNone(state['override_park'])
                    self.assertIsNone(state['parking_target'])
                    self.assertEqual(state['yielded_objects'], {(0, 1)})
                    self.assertEqual(state['row']['early_yields'], 1)
                    self.assertEqual(state['row']['blocker_parks'], 0)
                    self.assertEqual(state['row']['namo_parks'], 0)
                    state['safe_transit_and_descend'].assert_called_once()

    def test_noncycle_override_park_normal_and_random_no_none_crash(self):
        for random in (False, True):
            state = run_scheduler(full_random=random)
            self.assertIsNone(state['tamp_pending_action'])
            self.assertEqual(state['current_idx'], 1)
            self.assertIs(state['parking_target'], state['find_temporary_parking_pose'].return_value)
            self.assertEqual(state['resume_after_park'], 0)
            self.assertEqual(state['park_deadline'], 12)
            self.assertEqual(state['moved_blockers'], {1})
            self.assertEqual(state['row']['namo_parks'], 1)
            self.assertEqual(state['row']['blocker_parks'], 1)
            self.assertEqual(state['row']['early_yields'], 0)
            state['safe_transit_and_descend'].assert_called_once()
            kwargs = state['rank_override_blockers'].call_args.kwargs
            self.assertTrue(all(kwargs[k] for k in ('unified_v25', 'unified_v29', 'unified_v34')))
            self.assertTrue(state['find_temporary_parking_pose'].call_args.kwargs['prefer_interior'])

    def test_no_park_yields_to_nearby_unfinished_blocker_both_modes(self):
        for random in (False, True):
            state = run_scheduler(full_random=random, find_temporary_parking_pose=Mock(return_value=None))
            self.assertIsNone(state['tamp_pending_action'])
            self.assertEqual(state['current_idx'], 1)
            self.assertIsNone(state['parking_target'])
            self.assertEqual(state['yielded_objects'], {(0, 1)})
            self.assertEqual(state['row']['early_yields'], 1)
            self.assertEqual(state['row']['namo_parks'], 0)
            state['safe_transit_and_descend'].assert_called_once()

    def test_park_limits_and_yield_guards(self):
        for changes in (dict(moved_blockers={1}), dict(yielded_objects={(0, 1)}), dict(observed_goals=[.86, .5])):
            state = run_scheduler(row=dict(blocker_parks=3, namo_parks=0, early_yields=0, total_commands=0), **changes)
            state['rank_override_blockers'].assert_not_called()
            self.assertEqual(state['row']['early_yields'], 0)
            self.assertIsNotNone(state['tamp_pending_action'])
        for changes in (dict(macro_stall=5), dict(parking_target=Pose([-.18, -.18]), park_deadline=18),
                        dict(deadlock_queue=[object()]), dict(unified_v36=False)):
            state = run_scheduler(**changes)
            state['rank_override_blockers'].assert_not_called()
            self.assertEqual(state['row']['namo_parks'], 0)
            self.assertEqual(state['row']['early_yields'], 0)

    def test_pending_pick_cycle_break_or_other_object_push_blocks_fallback(self):
        for mode, idx in (('push', 1), ('direct_pick_place', 0),
                          ('cycle_break_pick', 1), ('cycle_break_push', 1)):
            state = run_scheduler(plan_tamp_action=Mock(return_value=dict(mode=mode, obj_idx=idx,
                staging_pose=Pose([0., -.18]), reason='cycle', cycle_sig=(1, (0, 1)))),
                row=dict(blocker_parks=0, namo_parks=0, early_yields=0, total_commands=0,
                         tamp_cycle_breaks=0, tamp_cycle_break_pushes=0))
            state['rank_override_blockers'].assert_not_called()
            self.assertIsNone(state['override_park'])
            self.assertIsNone(state['yield_to'])
            self.assertEqual(state['tamp_pending_action']['mode'], mode)
            self.assertEqual(state['row']['blocker_parks'], 0)
            self.assertEqual(state['row']['early_yields'], 0)
            if 'pick' in mode:
                state['safe_transit_and_descend'].assert_not_called()

    def test_park_completion_schedules_again_with_moved_blocker(self):
        state = run_scheduler(current_idx=1, parking_target=Pose([-.05, 0.]), park_deadline=12,
                              resume_after_park=0, moved_blockers={1}, macro_stall=0)
        self.assertTrue(state['park_done'])
        self.assertEqual(state['preferred_after_park'], 0)
        self.assertEqual(state['current_idx'], 0)
        state['plan_tamp_action'].assert_called_once()
        self.assertEqual(state['plan_tamp_action'].call_args.kwargs['moved_blockers'], {1})

    def test_normal_push_order_matches_v32_and_random_retains_tamp(self):
        # Multiple ordinary DAG layouts and moved-blocker masks exercise actual v32 ranking.
        cases = [scene([[-.15, -.12], [.12, .04]], [[-.04, -.12], [.12, -.15]]),
                 scene([[-.15, -.12], [.12, -.12], [0., .06]],
                       [[-.15, 0.], [.12, .02], [0., -.04]])]
        for data in cases:
            for moved in (set(), {0}):
                n = len(data['poses'])
                with geometry_doubles():
                    expected = multi.choose_next_object(data['poses'], data['geometries'], data['targets'],
                        data['completed'], unified_v24=True, unified_v28=True, unified_v29=True, moved_blockers=moved)
                for random in (False, True):
                    selected = (expected + 1) % n
                    state = run_scheduler(current_idx=None, macro_stall=0, full_random=random,
                        observed_poses=data['poses'], geometries=data['geometries'], targets=data['targets'],
                        completed=data['completed'], attempts=[0]*n, budgets=[20]*n, n_objects=n,
                        moved_blockers=moved, scenes=[dict(bystanders=[])]*n,
                        plan_tamp_action=Mock(return_value=dict(mode='push', obj_idx=selected, reason='topological_unblocked')))
                    self.assertEqual(state['current_idx'], selected if random else expected)


class WiringAndPurityTests(unittest.TestCase):
    def test_confirmation_normal_abundant_uncrowded_and_legacy(self):
        for shape in ('L', 'T', 'asymmetric', 'square', 'rectangle', 'cross'):
            options = dict(unified_v29=True, unified_v34=True, full_random=False,
                           abundant_budget=True, clear_of_bystanders=True)
            self.assertEqual(multi.confirmation_threshold(shape, unified_v36=True, **options),
                             .932 if shape in ('rectangle', 'cross') else .928)
            legacy = .925 if shape in ('rectangle', 'cross') else .918
            self.assertEqual(multi.confirmation_threshold(shape, **options), legacy)
            for key in ('abundant_budget', 'clear_of_bystanders'):
                self.assertEqual(multi.confirmation_threshold(shape, unified_v36=True,
                                 **(options | {key: False})), legacy)

    def test_actual_normal_confirmation_uses_observed_clearance_and_budget_boundaries(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'unified_v28'
                      and any(assigns(x, 'fps_check') for x in ast.walk(n)))
        for separation, attempts, total, expected in ((.2, 26, 45, .932), (.2, 27, 45, .925),
                                                     (.2, 26, 46, .925), (.05, 26, 45, .925)):
            state = dict(vars(multi), unified_v36=True, unified_v34=True, unified_v29=True,
                unified_v28=True, full_random=False, geometries=[SimpleNamespace(shape='rectangle')] * 2,
                observed_poses=[Pose(), Pose([separation, 0.])], attempts=[attempts] * 2,
                budgets=[38] * 2, total_step=total, max_total_replans=60,
                n_objects=2, confirm_thresholds=[0., 0.], env=Mock())
            with geometry_doubles():
                from pointworld_robotwin_train.shapes import footprint
                execute([branch], state | dict(footprint=footprint))
            self.assertEqual(state['confirm_thresholds'], [expected] * 2)
            self.assertEqual(state['env'].mock_calls, [])

    def test_cli_presets_cascade_and_default_off(self):
        args = multi.parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                                 '--seeds', '1', '--controller-preset', 'unified_v36'])
        self.assertEqual(args.controller_preset, 'unified_v36')
        self.assertTrue(args.blocker_recovery and args.adaptive_layout and args.use_subgoal)
        args = runner.parse_args(['--base', 'b', '--phase2', 'p2', '--phase3b', 'p3',
                                  '--output', 'o', '--controller', 'unified_v36'])
        self.assertEqual(args.controller, 'unified_v36')
        tree = episode_tree()
        cascade = [n for n in tree.body if isinstance(n, ast.Assign) and any(
                   isinstance(t, ast.Name) and t.id.startswith('unified_v') for t in n.targets)]
        state = {f'unified_v{i}': i == 36 for i in range(24, 37)}
        execute(cascade, state)
        self.assertTrue(all(state[f'unified_v{i}'] for i in range(24, 37) if i != 33))
        self.assertFalse(state['unified_v33'])
        for fn in (multi.run_multi_object_episode, multi.confirmation_threshold, multi.execute_back_rescue_v30,
                   multi.execute_tamp_pick_candidates, tamp.find_tamp_staging_pose, tamp.plan_tamp_action):
            self.assertIs(inspect.signature(fn).parameters['unified_v36'].default, False)
        self.assertIs(inspect.signature(escaper.execute_top_down_pinch_pull).parameters['tamp_high_carry'].default, False)

    def test_runner_command_really_forwards_controller(self):
        tree = ast.parse(inspect.getsource(runner.evaluate))
        append = next(n for n in ast.walk(tree) if isinstance(n, ast.Expr)
                      and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                      and n.value.func.attr == 'extend' and n.value.args
                      and '--controller-preset' in ast.unparse(n.value.args[0]))
        state = dict(command=['python', '-m', 'pointworld_dp3.multi_object'], controller='unified_v36')
        exec(compile(ast.Module(body=[append], type_ignores=[]), runner.__file__, 'exec'), state)
        self.assertEqual(state['command'][-2:], ['--controller-preset', 'unified_v36'])

    def test_tamp_pick_and_back_rescue_forward_high_carry(self):
        action = dict(mode='direct_pick_place', staging_pose=Pose([0., -.1]))
        with patch.object(multi, 'execute_top_down_pinch_pull', return_value=(6, True)) as pinch:
            multi.execute_tamp_pick_candidates(object(), Pose(), Geometry(), [], action, unified_v36=True)
            self.assertTrue(pinch.call_args.kwargs['tamp_high_carry'])
            self.assertTrue(pinch.call_args.kwargs['tamp_pick_place'])
            geom = Geometry(); geom.shape = 'L'
            multi.execute_back_rescue_v30(object(), Pose(), [0., -.1], 0., geom, [], unified_v36=True)
            self.assertTrue(pinch.call_args.kwargs['tamp_high_carry'])
            self.assertTrue(pinch.call_args.kwargs['tamp_pick_place'])

    def test_every_reactive_pinch_call_forwards_high_carry(self):
        calls = [n for n in ast.walk(episode_tree()) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == 'execute_top_down_pinch_pull']
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertIn('tamp_high_carry', {kw.arg for kw in call.keywords})
        back = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == 'execute_back_rescue_v30')
        self.assertIn('unified_v36', {kw.arg for kw in back.keywords})

    def test_planner_and_pinch_are_free_of_simulator_object_truth(self):
        # `poses` is the existing public observed-pose argument, preserved for keyword
        # compatibility. No .poses access (or other simulator object APIs) is allowed.
        for module in (tamp, escaper):
            tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, {'poses', 'actors', 'object_coverage'})
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, {'object_coverage', 'actors'} | ({'env'} if module is tamp else set()))
        # The whole production scheduler runs with an env double exposing no GT API.
        state = run_scheduler()
        self.assertFalse(hasattr(state['env'], 'poses'))
        for node in scheduler_nodes():
            for nested in ast.walk(node):
                if isinstance(nested, ast.Attribute):
                    self.assertNotIn(nested.attr, {'poses', 'actors', 'object_coverage'})
                if isinstance(nested, ast.Name):
                    self.assertNotEqual(nested.id, 'object_coverage')


if __name__ == '__main__':
    unittest.main()
