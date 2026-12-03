"""Offline v32 limit, motion, recovery and dev-gate regressions; no simulator GT.

Run with PYTHONPATH=source python -B -m unittest pointworld_dp3.test_phase8 -v.
On Windows use the in-memory fcntl import stub used by the earlier phase suites.
Robot doubles verify commands and guards, not real-physics success rates.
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
from pointworld_dp3.common import atomic, file_sha256
from pointworld_dp3.test_phase3b import Pose, Geometry
from pointworld_dp3.test_phase5 import assigns, episode_tree, execute
from pointworld_dp3.test_phase7 import robot_modules
from pointworld_dp3.test_unified_v26 import Robot


@contextmanager
def motion_trace():
    """Record actual nested motion calls without replacing their implementation."""
    calls = []
    previous = sys.getprofile()
    def profile(frame, event, value):
        if (event == 'call' and frame.f_code.co_filename == escaper.__file__
                and frame.f_code.co_name in ('_move_hand', '_drive_fingers')):
            calls.append((frame.f_code.co_name, {
                k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in frame.f_locals.items()
                if k in ('target_xyz', 'yaw_start', 'yaw_end', 'finger_target', 'duration', 'steps')
            }))
    sys.setprofile(profile)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


class WristRobot(Robot):
    """IK reports success even for wrist angles outside the permitted interval."""
    def __init__(self):
        super().__init__()
        self.limits[6] = [-.10, 3.]

    def ik(self, index, target, **kwargs):
        q, ok, err = super().ik(index, target, **kwargs)
        q[6] = 2 * np.arctan2(target.q[2], target.q[1])
        return q, ok, err


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([True, False, True])
        self.limits = np.array([[-1., 1.], [0., .04], [-2., 2.]])

    def valid(self, q, ok=True, **kwargs):
        result = escaper.ik_within_limits(np.array(q), ok, self.mask, self.limits, **kwargs)
        self.assertIsInstance(result, bool)
        return result

    def test_strict_active_limits_and_success_flag(self):
        self.assertTrue(self.valid([0., 100., 0.]))  # inactive finite joints do not use arm limits
        self.assertFalse(self.valid([0., 0., 0.], ok=False))
        for q in ([1.01, 0., 0.], [-1.01, 0., 0.], [0., 0., 2.01], [0., 0., -2.01]):
            with self.subTest(q=q):
                self.assertFalse(self.valid(q))

    def test_margin_is_inclusive_and_configurable(self):
        self.assertTrue(self.valid([.999, 0., -1.999]))
        for value in (1., .9991, -1., -.9991):
            self.assertFalse(self.valid([value, 0., 0.]))
        self.assertTrue(self.valid([1., 0., -2.], margin=0.))
        self.assertFalse(self.valid([.95, 0., 0.], margin=.1))

    def test_nan_and_inf_in_any_joint_are_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            for index in range(3):
                q = np.zeros(3)
                q[index] = value
                with self.subTest(value=value, index=index):
                    self.assertFalse(self.valid(q))


class PinchTests(unittest.TestCase):
    def pinch(self, robot=None, yaw=-np.deg2rad(61.4), dest_yaw=0., strict=True):
        robot = robot or WristRobot()
        pose = Pose([0., -.16])
        options = {} if strict is None else dict(enforce_joint_limits=strict)
        with robot_modules(), motion_trace() as trace, patch.object(
                escaper, 'find_grasp_chords', return_value=[(pose.xy, yaw + np.pi / 2, .048)]):
            result = escaper.execute_top_down_pinch_pull(
                robot, pose, [.06, .04], dest_yaw, Geometry(), high_lift=True, **options)
        return result, robot, trace

    def test_out_of_limit_success_selects_pi_twin_and_checks_every_ik(self):
        with patch.object(escaper, 'ik_within_limits', wraps=escaper.ik_within_limits) as check:
            result, robot, trace = self.pinch()
        self.assertEqual(result, (6, True))
        self.assertEqual(check.call_count, len(robot.ik_calls))
        yaws = [2 * np.arctan2(t.q[2], t.q[1]) for t, _ in robot.ik_calls]
        self.assertTrue(any(np.isclose(y, -np.deg2rad(61.4)) for y in yaws))
        moves = [args for name, args in trace if name == '_move_hand']
        self.assertAlmostEqual(moves[1]['yaw_end'], np.deg2rad(118.6))
        for _, q in robot.physics:
            self.assertTrue(escaper.ik_within_limits(q, True, robot.active_mask, robot.limits))
        # The original six checks remain, with setup/place/reset also pre-checked.
        twin = np.deg2rad(118.6)
        for xy, z in (([0., -.16], .860), ([0., -.16], .748), ([0., -.16], .818),
                      ([.06, .04], .818), ([.06, .04], .748), ([.06, .04], .860)):
            self.assertTrue(any(np.allclose(t.p, [*xy, z]) and np.isclose(y, twin)
                                for (t, _), y in zip(robot.ik_calls[:11], yaws[:11])))

    def test_reliable_motion_timing_and_open_release_clearance(self):
        result, robot, trace = self.pinch()
        self.assertEqual(result, (6, True))
        moves = [args for name, args in trace if name == '_move_hand']
        fingers = [args for name, args in trace if name == '_drive_fingers']
        self.assertEqual([m['duration'] for m in moves], [.22, .45, .28, .28, .50, .22, .24, .24])
        self.assertEqual([m['target_xyz'][2] for m in moves], [.860, .860, .748, .818, .818, .752, .860, .860])
        self.assertEqual([(f['finger_target'], f['steps']) for f in fingers],
                         [(.04, 55), (0., 75), (.04, 45), (0., 35)])
        self.assertEqual(moves[6]['finger_target'], .04)
        self.assertEqual(moves[7]['finger_target'], 0.)
        release = next(i for i, (steps, q) in enumerate(robot.physics) if steps == 45)
        close = next(i for i in range(release + 1, len(robot.physics))
                     if np.allclose(robot.physics[i][1][7:], 0.))
        clearing = robot.physics[release + 1:close]
        self.assertTrue(clearing)
        self.assertTrue(all(np.allclose(q[7:], .04) for _, q in clearing))
        self.assertAlmostEqual(clearing[-1][1][2], .860)
        np.testing.assert_array_equal(robot.qpos[7:], 0.)

    def test_expanded_yaw_and_clipped_destination_yaw(self):
        result, _, trace = self.pinch(yaw=2.45, dest_yaw=.4)
        self.assertEqual(result, (6, True))
        moves = [a for name, a in trace if name == '_move_hand']
        self.assertAlmostEqual(moves[1]['yaw_end'], 2.45)
        self.assertAlmostEqual(moves[4]['yaw_end'], 2.6)
        self.assertEqual(self.pinch(yaw=2.45, strict=False)[0], (6, True))
        # Legacy instead accepts the negative, shorter twin.
        _, _, trace = self.pinch(yaw=2.45, strict=False)
        self.assertLess([a for name, a in trace if name == '_move_hand'][1]['yaw_end'], 0.)

    def test_each_prechecked_waypoint_can_veto_before_physics(self):
        waypoints = [([0., -.1], .860), ([0., -.16], .860), ([0., -.16], .748),
                     ([0., -.16], .818), ([.06, .04], .818), ([.06, .04], .748),
                     ([.06, .04], .752), ([.06, .04], .860)]
        for xy, z in waypoints:
            with self.subTest(xy=xy, z=z):
                robot = Robot()
                base = robot.pin.compute_inverse_kinematics
                def invalid(index, target, **kwargs):
                    q, ok, err = base(index, target, **kwargs)
                    if np.allclose(target.p, [*xy, z]):
                        q[6] = robot.limits[6, 1] + 1.
                    return q, ok, err
                robot.pin.compute_inverse_kinematics = invalid
                result, _, _ = self.pinch(robot, yaw=0.)
                self.assertEqual(result, (0, False))
                self.assertFalse(robot.physics)

    def test_live_interpolated_limit_violation_is_never_commanded(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        def invalid(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            if robot.physics and .748 < target.p[2] < .818 and np.isclose(target.p[1], -.16):
                q[6] = 5.
            return q, ok, err
        robot.pin.compute_inverse_kinematics = invalid
        result, robot, _ = self.pinch(robot, yaw=0.)
        self.assertEqual(result, (6, False))
        self.assertTrue(robot.physics)
        self.assertTrue(all(escaper.ik_within_limits(q, True, robot.active_mask, robot.limits)
                            for _, q in robot.physics))

    def test_default_preserves_legacy_trajectory_and_timing(self):
        default, a, ta = self.pinch(strict=None)
        explicit, b, tb = self.pinch(strict=False)
        self.assertEqual(default, explicit)
        self.assertEqual(len(a.physics), len(b.physics))
        for (sa, qa), (sb, qb) in zip(a.physics, b.physics):
            self.assertEqual(sa, sb)
            np.testing.assert_array_equal(qa, qb)
        moves = [args for name, args in ta if name == '_move_hand']
        self.assertAlmostEqual(moves[1]['yaw_end'], -np.deg2rad(61.4))
        self.assertEqual([m['duration'] for m in moves], [.22, .35, .25, .14, .45, .14, .20, .22])
        self.assertEqual([m['target_xyz'][2] for m in moves], [.860, .860, .752, .818, .818, .752, .860, .860])
        self.assertEqual([a['steps'] for name, a in tb if name == '_drive_fingers'], [28, 60, 35, 35])

    def test_minimal_mocks_without_limits_still_run(self):
        for limits in ('missing', None):
            robot = Robot()
            if limits == 'missing':
                del robot.limits
            else:
                robot.limits = None
            self.assertEqual(self.pinch(robot)[0], (6, True))


class TiltedTests(unittest.TestCase):
    def pull(self, robot, **options):
        with robot_modules():
            return escaper.execute_tilted_back_edge_pull(
                robot, Pose([.10, .15]), [.10, .03], Geometry(), wide_reach=True, **options)

    def test_out_of_limit_ik_success_is_rejected_before_physics(self):
        for strict in (False, True):
            robot = Robot()
            robot.limits[2, 1] = .5  # all hand-height IK solutions violate this limit
            with patch.object(escaper, 'ik_within_limits', wraps=escaper.ik_within_limits) as check:
                result = self.pull(robot, enforce_joint_limits=strict)
            self.assertEqual(result, (0, False) if strict else (6, True))
            self.assertEqual(bool(robot.physics), not strict)
            self.assertEqual(check.call_count, len(robot.ik_calls) if strict else 0)

    def test_invalid_first_pitch_is_skipped_for_valid_alternative(self):
        robot = Robot()
        base = robot.pin.compute_inverse_kinematics
        def invalid(index, target, **kwargs):
            q, ok, err = base(index, target, **kwargs)
            # In the blade quaternion, sin/cos of pitch/2 can be recovered from w/x.
            pitch = 2 * np.arctan2(-target.q[0], target.q[1])
            if np.isclose(pitch, np.deg2rad(38.)):
                q[6] = 5.
            return q, ok, err
        robot.pin.compute_inverse_kinematics = invalid
        with patch.object(escaper, 'ik_within_limits', wraps=escaper.ik_within_limits) as check:
            self.assertEqual(self.pull(robot, enforce_joint_limits=True), (6, True))
        self.assertEqual(check.call_count, len(robot.ik_calls))
        pitches = [2 * np.arctan2(-t.q[0], t.q[1]) for t, _ in robot.ik_calls]
        self.assertAlmostEqual(pitches[0], np.deg2rad(38.))
        # Exhaust the approach-Y alternatives at 38 degrees before trying 32.
        first_valid = next(p for p in pitches if not np.isclose(p, np.deg2rad(38.)))
        self.assertAlmostEqual(first_valid, np.deg2rad(32.))
        self.assertTrue(all(abs(q[6]) < 4. for _, q in robot.physics))

    def test_limits_absent_and_legacy_default(self):
        for missing in (True, False):
            robot = Robot()
            if missing:
                del robot.limits
            else:
                robot.limits = None
            self.assertEqual(self.pull(robot, enforce_joint_limits=True), (6, True))
        a, b = Robot(), Robot()
        self.assertEqual(self.pull(a), self.pull(b, enforce_joint_limits=False))
        for (sa, qa), (sb, qb) in zip(a.physics, b.physics):
            self.assertEqual(sa, sb)
            np.testing.assert_array_equal(qa, qb)


class RecoveryTests(unittest.TestCase):
    def test_park_progress_threshold_and_explicit_parking(self):
        goal, observed = np.zeros(2), np.array([.1, 0.])
        for park, expected in (([.35, 0.], False), ([.1, 0.], False), ([.085, 0.], False),
                               ([.0851, 0.], False), ([.0849, 0.], True), ([0., 0.], True)):
            for back in (False, True):
                for parking in (None, object()):
                    with self.subTest(park=park, back=back, parking=parking is not None):
                        self.assertEqual(multi.should_append_park_dest(park, observed, goal, back, parking, True),
                                         expected or back or parking is not None)
                        self.assertTrue(multi.should_append_park_dest(park, observed, goal, back, parking))

    def test_actual_park_append_uses_progress_guard(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'unified_v27 and (lift_over_bystanders or need_p_back)')
        for strict, back, parking, xy, expected in ((True, False, None, [.35, 0.], 0),
                (True, False, None, [.05, 0.], 1), (False, False, None, [.35, 0.], 1),
                (True, True, None, [.35, 0.], 1), (True, False, Pose(), [.35, 0.], 1)):
            state = dict(vars(multi), unified_v32=strict, unified_v27=True, unified_v28=True,
                         lift_over_bystanders=True, need_p_back=back, parking_target=parking,
                         obs_pose=Pose([.1, 0.]), rescue_goal=Pose(), cand_dests=[], idx=0,
                         observed_poses=[], geometries=[], targets=[],
                         find_temporary_parking_pose=Mock(return_value=Pose(xy)))
            execute([branch], state)
            self.assertEqual(len(state['cand_dests']), expected)

    def test_recovery_call_sites_enforce_limits_only_for_pinch(self):
        tree = ast.parse(Path(multi.__file__).read_text(encoding='utf-8'))
        count = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (
                    'execute_top_down_pinch_pull', 'execute_tilted_back_edge_pull', 'execute_back_rescue_v30'):
                if any(k.arg == 'tamp_pick_place' and isinstance(k.value, ast.Constant)
                       and k.value.value is True for k in node.keywords):
                    # Explicit v35 TAMP opt-in implies strict limits; audited by Phase 11.
                    continue
                if node.func.id == 'execute_tilted_back_edge_pull':
                    self.assertNotIn('enforce_joint_limits', [k.arg for k in node.keywords])
                    self.assertIs(inspect.signature(multi.execute_tilted_back_edge_pull)
                                  .parameters['enforce_joint_limits'].default, False)
                else:
                    flag = 'unified_v32' if node.func.id == 'execute_back_rescue_v30' else 'enforce_joint_limits'
                    self.assertIn((flag, 'unified_v32'), [(k.arg, ast.unparse(k.value)) for k in node.keywords])
                inspect.signature(getattr(multi, node.func.id)).bind(
                    *([None] * len(node.args)), **{k.arg: None for k in node.keywords})
                count += 1
        self.assertEqual(count, 11)

    def test_back_rescue_shape_order_and_limit_forwarding(self):
        for strict in (False, True):
            for shape in (*multi.PINCHABLE_SHAPES, 'square', 'pentagon', 'hexagon'):
                calls = Mock()
                calls.pinch.return_value = calls.tilted.return_value = (0, False)
                with patch.object(multi, 'execute_top_down_pinch_pull', calls.pinch), \
                        patch.object(multi, 'execute_tilted_back_edge_pull', calls.tilted):
                    multi.execute_back_rescue_v30(object(), Pose(), [0., 0.], 0.,
                                                 SimpleNamespace(shape=shape), [], unified_v32=strict)
                self.assertEqual([c[0] for c in calls.mock_calls],
                                 ['pinch', 'tilted'] if shape in multi.PINCHABLE_SHAPES else ['tilted', 'pinch'])
                self.assertEqual(calls.pinch.call_args.kwargs['enforce_joint_limits'], strict)
                self.assertNotIn('enforce_joint_limits', calls.tilted.call_args.kwargs)
                self.assertEqual(calls.pinch.call_args.kwargs['exact_dest_clearance'], strict)
                self.assertEqual(calls.tilted.call_args.kwargs['corner_angle_fallback'], strict)

    def test_actual_post_pinch_progress_reset_only_on_v32_success(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'p_ok' and any(assigns(x, 'obj_stalled') for x in n.body))
        # Run the branch in a loop so its real break remains valid.
        loop = ast.fix_missing_locations(ast.While(test=ast.Constant(True), body=[branch, ast.Break()], orelse=[]))
        counters = ('macro_stall', 'steps_since_cov_gain', 'anchor_stall', 'reposition_streak')
        for strict in (False, True):
            for success in (False, True):
                pose = Pose()
                state = dict(vars(multi), **{k: 19 for k in counters}, unified_v32=strict,
                             unified_v25=False, unified_v28=False, unified_v29=False, unified_v30=False,
                             p_ok=success, idx=0, pinch_counts=[0], row={'pinch_rescues': 0},
                             memory=SimpleNamespace(stagnant=9), finish_recheck_objects=set(),
                             observe_all=Mock(return_value=([{'bystanders': []}], None, None)),
                             compute_active_subgoal=Mock(return_value=(pose, None, None)),
                             find_safe_approach_xy=Mock(return_value=np.zeros(2)),
                             safe_transit_and_descend=Mock(return_value=1), env=object(),
                             observed_poses=[pose], final_goal=pose, geom=Geometry(), p_cmds=6)
                execute([loop], state)
                self.assertEqual([state[k] for k in counters], [0 if strict and success else 19] * 4)
                self.assertEqual(state['pinch_counts'], [int(success)])


class PresetAndGateTests(unittest.TestCase):
    def test_cli_full_implication_chain_and_controller_version(self):
        names = {f'unified_v{i}' for i in range(24, 33)}
        main = next(n for n in ast.parse(Path(multi.__file__).read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'main')
        flags = [n for n in main.body if any(assigns(n, name) for name in names)]
        for version in range(24, 33):
            args = multi.parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                                     '--seeds', '1', '--controller-preset', f'unified_v{version}'])
            self.assertTrue(args.use_subgoal and args.rear_micro_pull and args.resilient_recovery)
            state = execute(flags, dict(a=args))
            self.assertEqual([state[f'unified_v{i}'] for i in range(24, 33)],
                             [i <= version for i in range(24, 33)])
        tree = episode_tree()
        flags = [n for n in tree.body if any(assigns(n, name) for name in names)]
        for version in range(24, 33):
            state = execute(flags, {name: name == f'unified_v{version}' for name in names})
            self.assertEqual([state[f'unified_v{i}'] for i in range(24, 33)],
                             [i <= version for i in range(24, 33)])
            branch = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'unified_v32')
            self.assertEqual(execute([branch], state)['controller'], f'unified_v{version}')
        call = next(n for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == 'run_multi_object_episode')
        self.assertIn(('unified_v32', 'unified_v32'), [(k.arg, ast.unparse(k.value)) for k in call.keywords])

    def test_runner_cli_and_report_isolation(self):
        args = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'out']
        self.assertEqual(runner.parse_args(args).controller, 'unified_v28')
        for version in range(28, 33):
            controller = f'unified_v{version}'
            self.assertEqual(runner.parse_args(args + ['--controller', controller]).controller, controller)
        for stage in runner.STAGES:
            paths = [runner.report_path(Path('out'), stage, f'unified_v{i}') for i in range(28, 33)]
            self.assertEqual(len(set(paths)), 5)
            self.assertEqual(paths[-1].name, f'phase4-unified_v32-{stage}.json')

    def write_gates(self, root, weights):
        for stage in runner.EVAL_COHORTS:
            cases = [('n2', 2, 88, 80), ('n3', 3, 88, 80)] if stage == 'eval_normal' else [
                ('n2', 2, 24, 22), ('unrestricted', 2, 24, 22),
                ('n3-geo', 3, 24, 24), ('n3-4a', 3, 24, 20)]
            atomic(runner.report_path(root, stage, 'unified_v32'), dict(
                phase='complete', stage=stage, controller='unified_v32', weights=weights,
                plan={tag: dict(n_objects=n, seeds=list(range(count)), unrestricted_layout=tag == 'unrestricted')
                      for tag, n, count, success in cases},
                results={tag: dict(episodes=count, successes=success, errors=0)
                         for tag, n, count, success in cases}, seed_manifest_sha256=runner.MANIFEST_SHA256))

    def test_strict_dev_thresholds_counts_identity_and_sealed_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, weights = Path(tmp), {'policy': {'sha256': 'fixture'}}
            self.write_gates(root, weights)
            self.assertEqual(runner.require_dev_gates(root, weights, 'unified_v32'), {
                stage: file_sha256(runner.report_path(root, stage, 'unified_v32')) for stage in runner.EVAL_COHORTS})
            with self.assertRaises(FileNotFoundError):
                runner.require_dev_gates(root, weights, 'unified_v31')
            for stage, tag, successes in (('eval_normal', 'n2', 79), ('eval_normal', 'n3', 79),
                    ('eval_random_dev', 'n2', 21), ('eval_random_dev', 'unrestricted', 21),
                    ('eval_random_dev', 'n3-4a', 19)):
                path = runner.report_path(root, stage, 'unified_v32')
                report = json.loads(path.read_text())
                report['results'][tag]['successes'] = successes
                atomic(path, report)
                with self.assertRaisesRegex(ValueError, 'below 90%'):
                    runner.require_dev_gates(root, weights, 'unified_v32')
                self.write_gates(root, weights)
            for mutation, message in (
                    (lambda r: r.update(seed_manifest_sha256='wrong'), 'below 90%'),
                    (lambda r: r.update(controller='unified_v31'), 'identity mismatch'),
                    (lambda r: r.update(weights={}), 'identity mismatch'),
                    (lambda r: r.update(phase='running'), 'identity mismatch'),
                    (lambda r: r['results']['n2'].update(errors=1), 'counts'),
                    (lambda r: r['results']['n2'].update(episodes=23), 'counts'),
                    (lambda r: r['plan'].pop('n2'), 'counts')):
                path = runner.report_path(root, 'eval_random_dev', 'unified_v32')
                report = json.loads(path.read_text())
                mutation(report)
                atomic(path, report)
                with self.assertRaisesRegex(ValueError, message):
                    runner.require_dev_gates(root, weights, 'unified_v32')
                self.write_gates(root, weights)


if __name__ == '__main__':
    unittest.main()
