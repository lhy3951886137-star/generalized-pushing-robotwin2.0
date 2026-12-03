"""Deterministic v33 recovery regressions using observed poses and robot doubles.

Run with PYTHONPATH=source python -B -m unittest pointworld_dp3.test_phase9 -v.
On Windows use the in-memory fcntl import stub used by the earlier phase suites.
These tests verify decisions and commands, not simulator success rates.
"""
import ast
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pointworld_dp3 import contact_escaper as escaper, multi_object as multi, train_bystander_r6 as runner
from pointworld_dp3.common import atomic
from pointworld_dp3.test_phase3b import Pose, Geometry
from pointworld_dp3.test_phase5 import assigns, episode_tree, execute
from pointworld_dp3.test_phase7 import robot_modules
from pointworld_dp3.test_unified_v26 import Robot


@contextmanager
def trace_calls(*names):
    """Observe nested prechecks and live moves without replacing their code."""
    calls = []
    previous = sys.getprofile()

    def profile(frame, event, value):
        if (event == 'call' and frame.f_code.co_filename == escaper.__file__
                and frame.f_code.co_name in names):
            calls.append((frame.f_code.co_name, {
                k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in frame.f_locals.items()
            }))

    sys.setprofile(profile)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


class TriggerTests(unittest.TestCase):
    def test_wide_convex_pocket_never_hijacks_back_rescue(self):
        for shape in ('square', 'rectangle', 'triangle', 'pentagon', 'hexagon', 'trapezoid'):
            with self.subTest(shape=shape):
                args = dict(shape=shape, coverage=.4, macro_stall=11, unified_v31=True)
                self.assertTrue(multi.pinch_pocket_needed(**args))
                self.assertFalse(multi.pinch_pocket_needed(**args, unified_v33=True))
                self.assertFalse(multi.pinch_pocket_needed(
                    **args, unified_v33=True, parking_target=object(), swept_veto_streak=100))

    def test_earlier_concave_pocket_trigger_has_exact_boundaries(self):
        for shape in multi.PINCHABLE_SHAPES:
            for coverage, stall, veto, expected in ((.8199, 4, 2, True), (.82, 4, 2, False),
                    (.4, 3, 2, False), (.4, 4, 1, False)):
                with self.subTest(shape=shape, coverage=coverage, stall=stall, veto=veto):
                    args = dict(shape=shape, coverage=coverage, macro_stall=stall, swept_veto_streak=veto)
                    self.assertEqual(multi.pinch_pocket_needed(**args, unified_v33=True), expected)
                    self.assertFalse(multi.pinch_pocket_needed(**args, unified_v31=True))
            # All existing v31 triggers, including intentional parking, remain available.
            for extra in (dict(macro_stall=7), dict(swept_veto_streak=3), dict(reposition_streak=3),
                          dict(is_final=False, no_se2_prog=7),
                          dict(parking_target=object(), swept_veto_streak=2)):
                args = dict(shape=shape, coverage=.4, macro_stall=0) | extra
                self.assertTrue(multi.pinch_pocket_needed(**args, unified_v31=True))
                self.assertTrue(multi.pinch_pocket_needed(**args, unified_v33=True))

    def test_corner_thresholds_and_legacy_guard(self):
        base = dict(shape='rectangle', coverage=.4, macro_stall=8, steps_since_cov_gain=0,
                    is_final=False, obs_xy=[0., .125], parking_target=None, pinch_cooldown=0, pinch_count=0)
        self.assertTrue(multi.corner_reset_pull_allowed(**base, unified_v33=True))
        self.assertFalse(multi.corner_reset_pull_allowed(**base))  # v32 default
        for xy, threshold in (([0., .125], 8), ([0., .12499], 12), ([0., .095], 12),
                               ([.145, .060], 12), ([-.145, .060], 12)):
            for stall in (threshold - 1, threshold):
                self.assertEqual(multi.corner_reset_pull_allowed(
                    **(base | dict(obs_xy=xy, macro_stall=stall)), unified_v33=True), stall >= threshold)
        for change in (dict(shape='T'), dict(coverage=.91), dict(parking_target=object()),
                       dict(pinch_cooldown=1), dict(pinch_count=3), dict(obs_xy=[0., .094])):
            self.assertFalse(multi.corner_reset_pull_allowed(**(base | change), unified_v33=True))
        for enabled in (False, True):
            self.assertTrue(multi.corner_reset_pull_allowed(**(base | dict(
                macro_stall=0, is_final=True, steps_since_cov_gain=14)), unified_v33=enabled))
            self.assertFalse(multi.corner_reset_pull_allowed(**(base | dict(
                macro_stall=0, is_final=False, steps_since_cov_gain=14)), unified_v33=enabled))


class DestinationAndClearanceTests(unittest.TestCase):
    def test_goal_first_rotation_landings_and_deduplicated_fallback(self):
        goal, subgoal, observed = np.array([.08, .08]), np.array([-.06, -.08]), np.array([.02, .03])
        prefix = multi.build_lift_destinations(goal, subgoal, unified_v31=True)
        for shape in multi.PINCHABLE_SHAPES:
            result = multi.build_rot_destinations(observed, goal, subgoal, shape, unified_v33=True)
            np.testing.assert_array_equal(result[0], goal)
            np.testing.assert_array_equal(result[:len(prefix)], prefix)
            np.testing.assert_allclose(result[-2:], [[.02, .03], [.02, -.01]])
            for i, candidate in enumerate(result):
                self.assertTrue(all(np.linalg.norm(candidate - prev) >= .001 for prev in result[:i]))
        # In-place candidates already among the ranked goals must not be repeated.
        result = multi.build_rot_destinations([.08, .03], [.08, .03], [.08, -.01], 'T', True)
        self.assertEqual(len(result), len(multi.build_lift_destinations([.08, .03], [.08, -.01], True)))

    def test_rotation_legacy_clipping_is_unchanged(self):
        for xy, expected in (([.20, .15], [[.14, .055], [.14, .015]]),
                             ([-.20, -.22], [[-.14, -.15], [-.14, -.16]])):
            for shape in (*multi.PINCHABLE_SHAPES, 'square', 'rectangle'):
                np.testing.assert_allclose(multi.build_rot_destinations(xy, [0., 0.], [0., 0.], shape), expected)
                if shape not in multi.PINCHABLE_SHAPES:
                    np.testing.assert_allclose(multi.build_rot_destinations(
                        xy, [0., 0.], [0., 0.], shape, True), expected)

    def test_clearance_opt_in_and_all_legacy_cases(self):
        for shield in (None, object()):
            for streak in (0, 1, 5):
                for v25 in (False, True):
                    self.assertEqual(multi.relaxed_swept_clearance(shield, streak, v25, True),
                                     .004 if shield is None else .003)
                    self.assertEqual(multi.relaxed_swept_clearance(shield, streak, v25),
                                     .003 if v25 and (shield is not None or streak >= 1) else None)

    def test_actual_relaxed_candidates_retain_every_safety_guard(self):
        tree = episode_tree()
        assignment = next(n for n in ast.walk(tree) if assigns(n, 'relaxed_clearance'))
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'not safe_candidates and relaxed_clearance is not None')
        for enabled in (False, True):
            for shield in (None, object()):
                for veto in ('none', 'landing', 'geo', 'swept', 'workspace', 'cost'):
                    with self.subTest(enabled=enabled, shield=shield is not None, veto=veto):
                        swept = Mock(return_value=np.array([veto == 'swept']))
                        state = dict(vars(multi), unified_v33=enabled, unified_v25=True, unified_v24=True,
                            shield=shield, reposition_streak=0, safe_candidates=[], relaxed_swept=False,
                            paths=np.zeros((1, 2, 3)), obs_pose=Pose(), geom=Geometry(), sc={'bystanders': []},
                            commands=1, order=[0], landing_bad=[veto == 'landing'], geo_bad=[veto == 'geo'],
                            front_floor=-.2, rear_limit=.2, lateral=.2, final_goal=Pose(),
                            env=SimpleNamespace(path_costs=Mock(return_value=[500. if veto == 'cost' else 499.])),
                            workspace_path_safe=Mock(return_value=veto != 'workspace'),
                            swept_object_bystander_collision=swept)
                        execute([assignment, branch], state)
                        eligible = enabled or shield is not None
                        self.assertEqual(state['safe_candidates'], [0] if eligible and veto == 'none' else [])
                        self.assertEqual(state['relaxed_swept'], eligible and veto == 'none')
                        self.assertEqual(swept.call_count, int(eligible))
                        if eligible:
                            self.assertEqual(swept.call_args.kwargs['clearance'], .004 if shield is None else .003)

    def test_swept_veto_history_persists_until_observed_progress(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'unified_v33'
                      and any(assigns(x, 'swept_veto_streak') for x in ast.walk(n)))
        for enabled in (False, True):
            for executed in (0, 1):
                for relaxed in (False, True):
                    for stall in (0, 4):
                        state = dict(unified_v33=enabled, unified_v28=True, executed=executed,
                                     relaxed_swept=relaxed, macro_stall=stall, swept_veto_streak=3)
                        execute([branch], state)
                        resets = executed and not relaxed and (not enabled or stall == 0)
                        self.assertEqual(state['swept_veto_streak'], 0 if resets else 3)
        state = dict(unified_v33=True, unified_v28=True, executed=1, relaxed_swept=False,
                     macro_stall=4, swept_veto_streak=2)
        for _ in range(5):
            execute([branch], state)
            state['swept_veto_streak'] += 1
        self.assertEqual(state['swept_veto_streak'], 7)


class TiltedIKTests(unittest.TestCase):
    def pull(self, robot, **options):
        with robot_modules(), trace_calls('_move_blade', '_ik_check') as trace:
            result = escaper.execute_tilted_back_edge_pull(
                robot, Pose([.10, .15]), [.10, .03], Geometry(), wide_reach=True, **options)
        return result, trace

    def test_long_hover_midpoint_prechecked_and_executed_only_on_opt_in(self):
        for enabled in (False, True):
            robot = Robot()
            result, trace = self.pull(robot, robust_ik_seed=enabled)
            self.assertEqual(result, (6, True))
            moves = [a for name, a in trace if name == '_move_blade']
            first_move = next(i for i, (name, _) in enumerate(trace) if name == '_move_blade')
            prechecks = [a['tip_xyz'] for name, a in trace[:first_move]]
            # Back face .170 + .022 pre-approach; initial lift XY is [0., -.1].
            midpoint = np.array([.05, .046, .850])
            self.assertEqual(len(prechecks), 6 if enabled else 5)
            self.assertEqual(len(moves), 6 if enabled else 5)
            if enabled:
                np.testing.assert_allclose(prechecks[1], midpoint)
                np.testing.assert_allclose(moves[1]['target_xyz'], midpoint)
                self.assertEqual((moves[1]['dur'], moves[1]['finger']), (.22, .024))
                self.assertEqual((moves[1]['p0'], moves[1]['y0']), (moves[1]['p1'], moves[1]['y1']))
            np.testing.assert_allclose(moves[2 if enabled else 1]['target_xyz'], [.1, .192, .850])

    def test_near_hover_retains_single_transit(self):
        robot = Robot()
        robot.qpos[:2] = [.1, .1]
        robot.hand.p[:2] = [.1, .1]
        result, trace = self.pull(robot, robust_ik_seed=True)
        self.assertEqual(result, (6, True))
        self.assertEqual(sum(name == '_move_blade' for name, _ in trace), 5)

    def test_failed_initial_seed_retries_once_from_clipped_neutral(self):
        robot = Robot()
        robot.limits[3] = [-2., 4.]
        base = robot.pin.compute_inverse_kinematics

        def fail_initial(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            return q, len(robot.ik_calls) > 1, err

        robot.pin.compute_inverse_kinematics = fail_initial
        original = robot.qpos.copy()
        self.assertEqual(self.pull(robot, robust_ik_seed=True)[0], (6, True))
        first, retry = robot.ik_calls[:2]
        np.testing.assert_array_equal(first[1], original)
        np.testing.assert_array_equal(retry[1][robot.active_mask], [0., -.35, 0., -2., 0., 1.85, .785])
        np.testing.assert_array_equal(retry[1][~robot.active_mask], original[~robot.active_mask])
        np.testing.assert_array_equal(first[0].p, retry[0].p)
        np.testing.assert_array_equal(first[0].q, retry[0].q)

    def test_retry_bounded_and_non_seven_dof_keeps_original_behavior(self):
        legacy, robust = Robot('fail'), Robot('fail')
        self.assertEqual(self.pull(legacy)[0], (0, False))
        self.assertEqual(self.pull(robust, robust_ik_seed=True)[0], (0, False))
        self.assertEqual(len(robust.ik_calls), 2 * len(legacy.ik_calls))
        self.assertFalse(robust.physics)
        other = Robot('fail')
        other.active_mask[6] = False
        self.assertEqual(self.pull(other, robust_ik_seed=True)[0], (0, False))
        self.assertEqual(len(other.ik_calls), len(legacy.ik_calls))

    def test_neutral_retry_supports_missing_limits_and_checks_strict_result(self):
        for missing in (False, True):
            robot = Robot()
            if missing:
                del robot.limits
            else:
                robot.limits = None
            base = robot.pin.compute_inverse_kinematics

            def fail_first(index, target, **kwargs):
                q, ok, err = base(index, target, **kwargs)
                return q, len(robot.ik_calls) > 1, err

            robot.pin.compute_inverse_kinematics = fail_first
            self.assertEqual(self.pull(robot, robust_ik_seed=True)[0], (6, True))
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics

        def invalid_retry(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            q[6] = 5.
            return q, len(robot.ik_calls) % 2 == 0, err

        robot.pin.compute_inverse_kinematics = invalid_retry
        self.assertEqual(self.pull(robot, robust_ik_seed=True, enforce_joint_limits=True)[0], (0, False))
        self.assertFalse(robot.physics)

    def test_midpoint_veto_occurs_before_any_physics(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics

        def reject_midpoint(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            return q, ok and not (.01 < target.p[0] < .09 and np.isclose(target.p[2], .850)), err

        robot.pin.compute_inverse_kinematics = reject_midpoint
        self.assertEqual(self.pull(robot, robust_ik_seed=True)[0], (0, False))
        self.assertFalse(robot.physics)


class PinchIKTests(unittest.TestCase):
    def pinch(self, robot, yaw=2.45, dest_yaw=.4, **options):
        pose = Pose([0., -.16])
        geometry = Geometry()
        geometry.symmetry = 1
        with robot_modules(), trace_calls('_ik_ok', '_move_hand') as trace, patch.object(
                escaper, 'find_grasp_chords', return_value=[(pose.xy, yaw + np.pi / 2, .048)]):
            result = escaper.execute_top_down_pinch_pull(
                robot, pose, [.06, .04], dest_yaw, geometry, high_lift=True, **options)
        return result, trace

    def test_rotation_twin_maximizes_achievable_headroom(self):
        for yaw, dyaw in ((2.45, .4), (-2.45, -.4), (1.8, 1.25), (-1.8, -1.25)):
            result, trace = self.pinch(Robot(), yaw, dyaw,
                                      enforce_joint_limits=True, prefer_rotation_headroom=True)
            self.assertEqual(result, (6, True))
            moves = [a for name, a in trace if name == '_move_hand']
            twins = [yaw, yaw - np.pi if yaw > 0 else yaw + np.pi]
            expected = sorted(twins, key=lambda a: (
                -abs(float(np.clip(a + dyaw, -2.6, 2.6)) - a), abs(a + .5 * dyaw)))[0]
            self.assertAlmostEqual(moves[1]['yaw_end'], expected)
            self.assertAlmostEqual(moves[4]['yaw_end'] - moves[4]['yaw_start'], dyaw)

    def test_exact_eight_prechecks_match_executed_waypoints(self):
        robot = Robot()
        result, trace = self.pinch(robot, enforce_joint_limits=True, prefer_rotation_headroom=True)
        self.assertEqual(result, (6, True))
        first_move = next(i for i, (name, _) in enumerate(trace) if name == '_move_hand')
        prechecks = [a for name, a in trace[:first_move] if name == '_ik_ok']
        moves = [a for name, a in trace if name == '_move_hand']
        self.assertEqual(len(prechecks), 8)
        self.assertEqual(len(moves), 8)
        for check, move in zip(prechecks, moves):
            np.testing.assert_array_equal(check['pt_xyz'], move['target_xyz'])
            self.assertEqual(check['ang_z'], move['yaw_end'])
        self.assertEqual([a['pt_xyz'][2] for a in prechecks], [.860, .860, .748, .818, .818, .752, .860, .860])

    def test_unexecuted_destination_grasp_height_cannot_veto_v33(self):
        for enabled in (False, True):
            robot = Robot()
            base = robot.pin.compute_inverse_kinematics

            def reject_unused(index, target, **kwargs):
                q, ok, err = base(index, target, **kwargs)
                return q, ok and not np.allclose(target.p, [.06, .04, .748]), err

            robot.pin.compute_inverse_kinematics = reject_unused
            self.assertEqual(self.pinch(robot, enforce_joint_limits=True,
                prefer_rotation_headroom=enabled)[0], (6, True) if enabled else (0, False))

    def test_failed_seed_retries_once_and_limit_validates_retry(self):
        robot = Robot()
        robot.limits[3] = [-2., 4.]
        base = robot.pin.compute_inverse_kinematics

        def fail_first(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            return q, len(robot.ik_calls) > 1, err

        robot.pin.compute_inverse_kinematics = fail_first
        with patch.object(escaper, 'ik_within_limits', wraps=escaper.ik_within_limits) as check:
            self.assertEqual(self.pinch(robot, enforce_joint_limits=True, prefer_rotation_headroom=True)[0], (6, True))
        np.testing.assert_array_equal(robot.ik_calls[1][1][robot.active_mask], [0., -.35, 0., -2., 0., 1.85, .785])
        np.testing.assert_array_equal(robot.ik_calls[0][0].p, robot.ik_calls[1][0].p)
        retry_solution = robot.ik_calls[1][1].copy()
        retry_solution[:3] = robot.ik_calls[1][0].p
        self.assertFalse(check.call_args_list[0].args[1])
        np.testing.assert_array_equal(check.call_args_list[1].args[0], retry_solution)
        self.assertEqual(check.call_count, len(robot.ik_calls))
        # Retry success flags never bypass joint limits.
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics

        def invalid_retry(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            q[6] = 5.
            return q, len(robot.ik_calls) % 2 == 0, err

        robot.pin.compute_inverse_kinematics = invalid_retry
        self.assertEqual(self.pinch(robot, enforce_joint_limits=True, prefer_rotation_headroom=True)[0], (0, False))
        self.assertFalse(robot.physics)
        self.assertEqual(len(robot.ik_calls), 4)  # two twins, one retry each

    def test_successful_out_of_limits_seed_recovers_from_neutral(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        original = robot.qpos.copy()

        def invalid_first(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            if len(robot.ik_calls) == 1:
                q[6] = robot.limits[6, 1] + 1.
            return q, ok, err

        robot.pin.compute_inverse_kinematics = invalid_first
        result, trace = self.pinch(robot, enforce_joint_limits=True, prefer_rotation_headroom=True)
        self.assertEqual(result, (6, True))
        first, retry = robot.ik_calls[:2]
        np.testing.assert_array_equal(first[1], original)
        np.testing.assert_array_equal(retry[1][robot.active_mask], [0., -.35, 0., -2.2, 0., 1.85, .785])
        np.testing.assert_array_equal(retry[1][~robot.active_mask], original[~robot.active_mask])
        np.testing.assert_array_equal(first[0].p, retry[0].p)
        np.testing.assert_array_equal(first[0].q, retry[0].q)
        first_move = next(i for i, (name, _) in enumerate(trace) if name == '_move_hand')
        self.assertEqual(sum(name == '_ik_ok' for name, _ in trace[:first_move]), 8)

    def test_both_options_required_and_failed_retries_are_bounded(self):
        for strict, enabled, attempts in ((False, False, 1), (False, True, 1),
                                           (True, False, 2), (True, True, 4)):
            robot = Robot('fail')
            self.assertEqual(self.pinch(robot, enforce_joint_limits=strict,
                prefer_rotation_headroom=enabled)[0], (0, False))
            self.assertEqual(len(robot.ik_calls), attempts)
            self.assertFalse(robot.physics)

    def test_default_and_explicit_false_preserve_full_v32_commands(self):
        a, b = Robot(), Robot()
        result_a, _ = self.pinch(a, enforce_joint_limits=True)
        result_b, _ = self.pinch(b, enforce_joint_limits=True, prefer_rotation_headroom=False)
        self.assertEqual(result_a, result_b)
        self.assertEqual(len(a.ik_calls), len(b.ik_calls))
        for (ta, qa), (tb, qb) in zip(a.ik_calls, b.ik_calls):
            np.testing.assert_array_equal(ta.p, tb.p)
            np.testing.assert_array_equal(ta.q, tb.q)
            np.testing.assert_array_equal(qa, qb)
        self.assertEqual(len(a.physics), len(b.physics))
        for (sa, qa), (sb, qb) in zip(a.physics, b.physics):
            self.assertEqual(sa, sb)
            np.testing.assert_array_equal(qa, qb)


class RandomGateScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.weights = Path(tmp.name), {'policy': {'sha256': 'same'}}
        self.reports = {}
        for stage, counts in (('eval_normal', (88, 88)), ('eval_random_dev', (24, 24, 24, 24))):
            plan, results = {}, {}
            for index, count in enumerate(counts):
                tag = ('n2', 'n3', 'unrestricted', 'geo')[index]
                plan[tag] = dict(n_objects=3 if tag in ('n3', 'geo') else 2,
                                 seeds=list(range(count)), unrestricted_layout=tag == 'unrestricted',
                                 shield_4a=stage == 'eval_random_dev' and tag != 'geo')
                results[tag] = dict(episodes=count, successes=count, errors=0)
            self.reports[stage] = dict(phase='complete', stage=stage, controller=runner.CONTROLLER,
                weights=self.weights, plan=plan, results=results, seed_manifest_sha256=runner.MANIFEST_SHA256)
        self.save_reports()

    def save_reports(self):
        for stage, report in self.reports.items():
            atomic(runner.report_path(self.root, stage), report)

    def test_default_all_and_4a_only_rates(self):
        expected = runner.require_dev_gates(self.root, self.weights)
        self.assertEqual(len(expected), 2)
        self.assertEqual(runner.require_dev_gates(self.root, self.weights, random_gate_scope='all'), expected)
        random = self.reports['eval_random_dev']['results']
        for tag in ('n2', 'n3', 'unrestricted'):
            random[tag]['successes'] = 22  # >= 90% in each 4A bucket
        random['geo']['successes'] = 0
        self.save_reports()
        for kwargs in ({}, dict(random_gate_scope='all')):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, '90%'):
                runner.require_dev_gates(self.root, self.weights, **kwargs)
        self.assertEqual(len(runner.require_dev_gates(self.root, self.weights, random_gate_scope='4a')), 2)

    def test_4a_buckets_fail_closed_below_threshold_or_without_true_shield(self):
        report = self.reports['eval_random_dev']
        for tag in ('n2', 'n3', 'unrestricted'):
            for change in ('low_rate', False, None, 1, 'true', 'missing'):
                with self.subTest(bucket=tag, change=change):
                    case = report['plan'][tag]
                    if change == 'low_rate':
                        report['results'][tag]['successes'] = 21
                    elif change == 'missing':
                        del case['shield_4a']
                    else:
                        case['shield_4a'] = change
                    self.save_reports()
                    with self.assertRaisesRegex(ValueError, '90%'):
                        runner.require_dev_gates(self.root, self.weights, random_gate_scope='4a')
                    case['shield_4a'] = True
                    report['results'][tag]['successes'] = 24

    def test_4a_preserves_global_integrity_and_normal_rates(self):
        for stage, report in self.reports.items():
            mutations = [(report, key, value) for key, value in (
                ('phase', 'running'), ('controller', 'wrong'), ('stage', 'wrong'), ('weights', {}))]
            for tag, result in report['results'].items():
                mutations.extend([(result, 'errors', 1), (result, 'episodes', result['episodes'] - 1)])
                if stage == 'eval_normal':
                    mutations.append((result, 'successes', 79))
            if stage == 'eval_random_dev':
                mutations.append((report, 'seed_manifest_sha256', 'wrong'))
            for target, key, value in mutations:
                with self.subTest(stage=stage, key=key, value=value):
                    original = target[key]
                    target[key] = value
                    self.save_reports()
                    with self.assertRaises(ValueError):
                        runner.require_dev_gates(self.root, self.weights, random_gate_scope='4a')
                    target[key] = original
            # Matching plan/result counts still cannot bypass the exact suite total.
            case, result = report['plan']['n2'], report['results']['n2']
            seed = case['seeds'].pop()
            result['episodes'] -= 1
            self.save_reports()
            with self.assertRaisesRegex(ValueError, 'counts'):
                runner.require_dev_gates(self.root, self.weights, random_gate_scope='4a')
            case['seeds'].append(seed)
            result['episodes'] += 1

    def test_cli_scope_and_blind_report_wiring(self):
        base = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'out']
        self.assertEqual(runner.parse_args(base).random_gate_scope, 'all')
        self.assertEqual(runner.parse_args(base + ['--random-gate-scope', '4a']).random_gate_scope, '4a')
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            runner.parse_args(base + ['--random-gate-scope', 'geo'])
        q = SimpleNamespace(root=self.root, config=dict(checkpoint_4a='shield', delta_4a='delta'),
                            require=Mock())
        for scope in ('all', '4a'):
            kwargs = {} if scope == 'all' else dict(random_gate_scope=scope)
            with patch.object(runner, 'checkpoint_metadata', return_value=self.weights), \
                    patch.object(runner, 'require_dev_gates', return_value={'gate': 'hash'}) as gate, \
                    patch.object(runner, 'make_blind_plan', return_value={}), \
                    patch.object(runner, 'prepare'), patch.object(runner, 'audit_datasets', return_value=[]), \
                    patch.object(runner, 'replay_datasets', return_value=[]), \
                    patch.object(runner, 'file_sha256', return_value='sha'):
                runner.evaluate(q, self.root, self.root, self.root, 'eval_final_blind',
                                runner.archived_manifest(), runner.MANIFEST_SHA256, **kwargs)
            gate.assert_called_once_with(self.root, self.weights, runner.CONTROLLER, random_gate_scope=scope)
            report = json.loads(runner.report_path(self.root, 'eval_final_blind').read_text())
            self.assertEqual(report['random_gate_scope'], scope)
            self.assertEqual(report['dev_gate_sha256'], {'gate': 'hash'})


class WiringTests(unittest.TestCase):
    def test_cli_presets_implication_chain_and_controller_labels(self):
        names = {f'unified_v{i}' for i in range(24, 34)}
        main = next(n for n in ast.parse(Path(multi.__file__).read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'main')
        main_flags = [n for n in main.body if any(assigns(n, name) for name in names)]
        tree = episode_tree()
        episode_flags = [n for n in tree.body if any(assigns(n, name) for name in names)]
        label = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'unified_v32')
        for version in range(24, 34):
            args = multi.parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                                     '--seeds', '1', '--controller-preset', f'unified_v{version}'])
            self.assertTrue(args.use_subgoal and args.rear_micro_pull and args.resilient_recovery)
            expected = [i <= version for i in range(24, 34)]
            state = execute(main_flags, dict(a=args))
            self.assertEqual([state[f'unified_v{i}'] for i in range(24, 34)], expected)
            state = execute(episode_flags, {name: name == f'unified_v{version}' for name in names})
            self.assertEqual([state[f'unified_v{i}'] for i in range(24, 34)], expected)
            self.assertEqual(execute([label], state)['controller'], f'unified_v{version}')
        call = next(n for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == 'run_multi_object_episode')
        self.assertIn(('unified_v33', 'unified_v33'), [(k.arg, ast.unparse(k.value)) for k in call.keywords])
        base = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'out']
        self.assertEqual(runner.parse_args(base).controller, 'unified_v28')
        for version in range(28, 34):
            name = f'unified_v{version}'
            self.assertEqual(runner.parse_args(base + ['--controller', name]).controller, name)

    def test_back_rescue_forwards_opt_ins_and_never_reuses_partial_motion(self):
        for enabled in (False, True):
            for shape in (*multi.PINCHABLE_SHAPES, 'square', 'rectangle'):
                for commands in (0, 2):
                    calls = Mock()
                    calls.pinch.return_value = calls.tilted.return_value = (commands, False)
                    with patch.object(multi, 'execute_top_down_pinch_pull', calls.pinch), \
                            patch.object(multi, 'execute_tilted_back_edge_pull', calls.tilted):
                        result = multi.execute_back_rescue_v30(object(), Pose(), [0., 0.], 0.,
                            SimpleNamespace(shape=shape), [], unified_v33=enabled)
                    order = ['pinch', 'tilted'] if shape in multi.PINCHABLE_SHAPES else ['tilted', 'pinch']
                    self.assertEqual([c[0] for c in calls.mock_calls], order if commands == 0 else order[:1])
                    self.assertEqual(result, (commands, False))
                    if calls.pinch.called:
                        for flag in ('enforce_joint_limits', 'exact_dest_clearance', 'prefer_rotation_headroom'):
                            self.assertEqual(calls.pinch.call_args.kwargs[flag], enabled)
                    if calls.tilted.called:
                        self.assertEqual(calls.tilted.call_args.kwargs['robust_ik_seed'], enabled)

    def test_episode_opt_ins_reach_corner_back_and_rotation_recovery(self):
        tree = episode_tree()
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        for name, flag in (('corner_reset_pull_allowed', 'unified_v33'),
                           ('pinch_pocket_needed', 'unified_v33'),
                           ('build_rot_destinations', 'unified_v33'),
                           ('execute_back_rescue_v30', 'unified_v33')):
            call = next(n for n in calls if n.func.id == name)
            self.assertIn((flag, 'unified_v33 or unified_v34' if name == 'build_rot_destinations' else 'unified_v33'), [(k.arg, ast.unparse(k.value)) for k in call.keywords])
        corner = next(n for n in calls if n.func.id == 'execute_tilted_back_edge_pull'
                      and any(k.arg == 'corner_angle_fallback' and ast.unparse(k.value) == 'True' for k in n.keywords))
        self.assertIn(('robust_ik_seed', 'unified_v33 or unified_v34'), [(k.arg, ast.unparse(k.value)) for k in corner.keywords])
        pinch = next(n for n in calls if n.func.id == 'execute_top_down_pinch_pull'
                     and any(k.arg == 'exact_dest_clearance' for k in n.keywords))
        self.assertIn(('prefer_rotation_headroom', 'unified_v33 or unified_v34'), [(k.arg, ast.unparse(k.value)) for k in pinch.keywords])

    def test_new_helper_flags_default_false_and_are_keyword_only(self):
        for function, flag in ((escaper.execute_tilted_back_edge_pull, 'robust_ik_seed'),
                               (escaper.execute_top_down_pinch_pull, 'prefer_rotation_headroom')):
            param = inspect.signature(function).parameters[flag]
            self.assertIs(param.default, False)
            self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(inspect.signature(multi.run_multi_object_episode).parameters['unified_v33'].default, False)


if __name__ == '__main__':
    unittest.main()
