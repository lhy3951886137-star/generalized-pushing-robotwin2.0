"""Offline v31 geometry, IK, recovery and dev-gate regressions; no simulator or layouts.

On Windows use the in-memory fcntl import stub documented by test_phase5.
"""
import ast
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from pointworld_dp3 import contact_escaper as escaper, multi_object as multi, train_bystander_r6 as runner
from pointworld_dp3.common import atomic
from pointworld_dp3.features import rotation
from pointworld_dp3.test_phase3b import Pose, Geometry
from pointworld_dp3.test_phase5 import assigns, episode_tree, execute
from pointworld_dp3.test_unified_v26 import Pose as RobotPose, Robot


def union_geometry(shape):
    """Exact signed distance to unions of rectangles, including concave corners."""
    boxes = {
        'L': [(-.05, -.05, .05, -.02), (-.05, -.05, -.02, .05)],
        'T': [(-.05, .02, .05, .05), (-.014, -.05, .014, .05)],
        'cross': [(-.06, -.014, .06, .014), (-.014, -.06, .014, .06)],
    }[shape]
    polygon = np.concatenate([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                              for x0, y0, x1, y1 in boxes])
    def distance(xy):
        distances = []
        for x0, y0, x1, y1 in boxes:
            d = np.abs(xy - [(x0 + x1) / 2, (y0 + y1) / 2]) - [(x1 - x0) / 2, (y1 - y0) / 2]
            distances.append(np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0))
        return np.min(distances, axis=0)
    return SimpleNamespace(shape=shape, symmetry=1, polygon=polygon, distance=distance)


def robot_modules():
    return patch.dict(sys.modules, {
        'sapien': SimpleNamespace(Pose=RobotPose),
        'pointworld_robotwin_v2': ModuleType('pointworld_robotwin_v2'),
        'pointworld_robotwin_v2.geometry': SimpleNamespace(
            Pose=Pose, rotation=rotation, wrap=lambda a: (a + np.pi) % (2 * np.pi) - np.pi),
    })


class LandingTests(unittest.TestCase):
    def test_concave_goals_twelve_mm_clear_despite_circumradius_veto(self):
        cases = [('L', [-.008, .02], [0., -.035]),
                 ('T', [.026, -.02], [0., .04]),
                 ('cross', [.026, .04], [0., -.04])]
        for shape, bys, grasp in cases:
            geom = union_geometry(shape)
            self.assertAlmostEqual(float(geom.distance(np.array([bys]))[0]), .012)
            self.assertLess(np.linalg.norm(bys), np.linalg.norm(geom.polygon, axis=1).max() + .014)
            for yaw in (0., .73, -2.1):
                pose = Pose([.02, -.03], yaw)
                self.assertTrue(escaper.pinch_landing_clear(
                    pose.xy, yaw, pose.world(grasp), yaw, geom, pose.world([bys])))

    def test_polygon_and_open_pad_rejections_independently(self):
        geom = Geometry()
        for point in ([0., 0.], [.029999, 0.]):
            self.assertFalse(escaper.pinch_landing_clear([0., 0.], 0., [0., .1], 0., geom, [point]))
        self.assertTrue(escaper.pinch_landing_clear([0., 0.], 0., [0., .1], 0., geom, [[.030001, 0.]]))
        for yaw in (0., .6, -1.8):
            point = np.array([[.035, 0.]]) @ rotation(yaw).T
            # Polygon clearance exceeds 10 mm, but a release pad contains the point.
            self.assertGreater(float(geom.distance(point @ rotation(yaw))[0]), .010)
            self.assertFalse(escaper.pinch_landing_clear([0., 0.], yaw, [0., 0.], yaw, geom, point))
        # Pad margins are configurable independently of the polygon margin.
        point = [[.035, .023]]
        self.assertFalse(escaper.pinch_landing_clear([0., 0.], 0., [0., 0.], 0., geom, point))
        self.assertTrue(escaper.pinch_landing_clear([0., 0.], 0., [0., 0.], 0., geom, point, pad_margin=.008))

    def test_empty_observations_and_margin_parameters(self):
        for bys in (None, [], np.empty((0, 2))):
            self.assertTrue(escaper.pinch_landing_clear([0., 0.], 0., [0., 0.], 0., Geometry(), bys))
        args = ([0., 0.], 0., [0., .1], 0., Geometry(), [[.032, 0.]])
        self.assertTrue(escaper.pinch_landing_clear(*args))
        self.assertFalse(escaper.pinch_landing_clear(*args, poly_margin=.013))

    def pinch(self, exact=True, high=True, dest=(0., .04), bystanders=(), chord_offset=(0., 0.), ik='ok'):
        robot, pose = Robot(ik), Pose([0., -.16])
        geom = Geometry()
        with robot_modules(), patch.object(escaper, 'find_grasp_chords',
                return_value=[(pose.xy + chord_offset, 0., .04)]):
            result = escaper.execute_top_down_pinch_pull(
                robot, pose, dest, 0., geom, list(bystanders), high_lift=high, exact_dest_clearance=exact)
        return result, robot

    def test_exact_landing_is_used_in_chord_loop_without_circle_veto(self):
        # The old circle rejects this point; the polygon and both sets of pads clear it.
        bys = [np.array([[.0, .072, .77]])]
        self.assertEqual(self.pinch(bystanders=bys)[0], (6, True))
        self.assertEqual(self.pinch(exact=False, bystanders=bys)[0], (0, False))
        for point in ([0., .069], [.035, .04]):
            result, robot = self.pinch(bystanders=[np.array([[*point, .77]])])
            self.assertEqual(result, (0, False))
            self.assertFalse(robot.physics)
        # Original 12 mm grasp-descent pad gate remains in force.
        self.assertEqual(self.pinch(bystanders=[np.array([[.035, -.16, .77]])])[0], (0, False))

    def test_actual_rotated_landing_and_grasp_offset_are_checked_per_candidate(self):
        robot, pose, geom = Robot(), Pose([0., -.16], .2), Geometry()
        grasp = pose.xy + [.01, .005]
        with robot_modules(), patch.object(escaper, 'find_grasp_chords', return_value=[(grasp, .6, .04)]), \
                patch.object(escaper, 'pinch_landing_clear', return_value=True) as landing:
            result = escaper.execute_top_down_pinch_pull(
                robot, pose, [.1, .04], .7, geom, high_lift=True, exact_dest_clearance=True)
        self.assertEqual(result, (6, True))
        args = landing.call_args.args
        self.assertAlmostEqual(args[1], .7)
        np.testing.assert_allclose(args[2], [.1, .04] + rotation(.5) @ (grasp - pose.xy))
        self.assertAlmostEqual(args[3], 1.1)

    def test_clip_expansion_is_opt_in_and_ik_still_required(self):
        for exact, high, expected in ((True, True, [.190, .135]), (False, True, [.175, .095]),
                                      (True, False, [.175, .095])):
            result, robot = self.pinch(exact, high, dest=(.3, .3))
            self.assertEqual(result, (6, True))
            np.testing.assert_allclose(robot.ik_calls[3][0].p[:2], expected)
        _, robot = self.pinch(dest=(-.3, -.3))
        np.testing.assert_allclose(robot.ik_calls[3][0].p[:2], [-.190, -.215])
        result, robot = self.pinch(ik='fail')
        self.assertEqual(result, (0, False))
        self.assertFalse(robot.physics)


def blade_yaw(quat):
    # qx(pi + pitch) * qz(yaw) has w/x = cos/sin(a)*cos(b), y/z = -sin/cos(a)*sin(b).
    return 2 * np.arctan2(-quat[2], quat[1])


class AngledRobot(Robot):
    def ik(self, index, target, **kwargs):
        q, ok, err = super().ik(index, target, **kwargs)
        if target.p[2] < .8 and np.isclose(blade_yaw(target.q), np.pi / 2):
            ok = False
        return q, ok, err


class AngledPullTests(unittest.TestCase):
    def test_actual_quaternion_and_hand_position_for_arbitrary_yaw(self):
        tree = ast.parse(inspect.getsource(escaper.execute_tilted_back_edge_pull))
        nodes = [n for n in tree.body[0].body if isinstance(n, ast.FunctionDef)
                 and n.name in ('_quat_mul', '_quat_tilt_blade', '_hand_pos')]
        state = dict(np=np, env=SimpleNamespace(finger_length=.104))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), escaper.__file__, 'exec'), state)
        tip = np.array([.18, .19, .755])
        for pitch in (0., -.3, .56, .66, .84):
            for yaw in np.linspace(-np.pi, np.pi, 17):
                quat = state['_quat_tilt_blade'](pitch, yaw)
                axis = Rotation.from_quat(np.roll(quat, -1)).apply([0., 0., 1.])
                np.testing.assert_allclose(axis, [0., np.sin(pitch), -np.cos(pitch)], atol=1e-15)
                np.testing.assert_allclose(state['_hand_pos'](tip, pitch) + .104 * axis, tip, atol=1e-15)

    def pull(self, sign=1, x=.18, y=.15, robot=None, bystanders=None, **kwargs):
        robot = robot or AngledRobot()
        geom = SimpleNamespace(polygon=np.array([[-.02, -.02], [.02, -.02], [.02, .02], [-.02, .02]]))
        with robot_modules():
            result = escaper.execute_tilted_back_edge_pull(
                robot, Pose([sign * x, y]), [sign * .12, .03], geom, bystanders,
            **(dict(wide_reach=True, corner_angle_fallback=True) | kwargs))
        return result, robot

    def test_angled_yaw_after_all_straight_candidates_fail_both_sides(self):
        for sign in (-1, 1):
            result, robot = self.pull(sign)
            self.assertEqual(result, (6, True))
            angled = np.pi / 2 - .42 * sign
            yaws = [blade_yaw(t.q) for t, _ in robot.ik_calls]
            first = next(i for i, yaw in enumerate(yaws) if np.isclose(yaw, angled))
            self.assertGreater(first, 1)
            self.assertTrue(all(np.isclose(yaw, np.pi / 2) for yaw in yaws[:first]))
            # Five IK pre-checks, then all live movement targets: approach, descent, pull, lift.
            live = robot.ik_calls[first + 5:]
            self.assertTrue(any(np.isclose(blade_yaw(t.q), angled) and t.p[2] < .8 for t, _ in live))
            self.assertAlmostEqual(blade_yaw(live[-1][0].q), 0.)

    def test_fallback_disabled_at_interior_short_stroke_and_legacy(self):
        for options in (dict(x=.14), dict(short_stroke=True), dict(corner_angle_fallback=False),
                        dict(wide_reach=False)):
            # Merge defaults before calling to permit explicit opt-out flags.
            x = options.pop('x', .18)
            robot = AngledRobot()
            geom = Geometry()
            with robot_modules():
                result = escaper.execute_tilted_back_edge_pull(
                    robot, Pose([x, .15]), [x, .13 if options.get('short_stroke') else .03], geom,
                    **(dict(wide_reach=True, corner_angle_fallback=True) | options))
            self.assertEqual(result, (0, False))
            self.assertFalse(robot.physics)
            self.assertTrue(all(np.isclose(blade_yaw(t.q), np.pi / 2) for t, _ in robot.ik_calls))

    def test_straight_success_does_not_try_angled_candidates(self):
        result, robot = self.pull(robot=Robot())
        self.assertEqual(result, (6, True))
        for t, _ in robot.ik_calls[:4]:
            self.assertAlmostEqual(blade_yaw(t.q), np.pi / 2)

    def test_angled_segment_checks_observed_bystanders(self):
        # Just outside the straight blade's 18 mm clearance, inside the angled blade's.
        # Behind the object, so the existing swept-object corridor gate also clears.
        for sign in (-1, 1):
            bys = [np.array([[sign * .155, .212, .77]])]
            straight_gap = .212 - .192
            axis = np.array([np.sin(np.pi / 2 - .42 * sign), -np.cos(np.pi / 2 - .42 * sign)])
            relative = bys[0][0, :2] - [sign * .18, .192]
            angled_gap = np.linalg.norm(relative - np.clip(relative @ axis, -.028, .028) * axis)
            self.assertGreater(straight_gap, .018)
            self.assertLess(angled_gap, .018)
            result, robot = self.pull(sign, bystanders=bys)
            self.assertEqual(result, (0, False))
            self.assertFalse(robot.physics)
            self.assertFalse(any(not np.isclose(blade_yaw(t.q), np.pi / 2) for t, _ in robot.ik_calls))

    def test_angled_segment_can_clear_a_straight_blade_obstruction(self):
        for sign in (-1, 1):
            point = np.array([sign * .220, .203])
            straight_gap = np.hypot(.012, .011)
            axis = np.array([np.sin(np.pi / 2 - .42 * sign), -np.cos(np.pi / 2 - .42 * sign)])
            relative = point - [sign * .18, .192]
            angled_gap = np.linalg.norm(relative - np.clip(relative @ axis, -.028, .028) * axis)
            self.assertLess(straight_gap, .018)
            self.assertGreater(angled_gap, .018)
            result, robot = self.pull(sign, bystanders=[np.array([[*point, .77]])])
            self.assertEqual(result, (6, True))
            self.assertAlmostEqual(blade_yaw(robot.ik_calls[0][0].q), np.pi / 2 - .42 * sign)


class ControllerTests(unittest.TestCase):
    def test_destination_order_clips_dedup_and_legacy(self):
        goal, sub = np.array([.3, .2]), np.array([-.3, -.3])
        for v31, first, low, high in ((False, [-.17, -.19], [-.17, -.19], [.17, .09]),
                                       (True, [.190, .135], [-.190, -.215], [.190, .135])):
            dests = multi.build_lift_destinations(goal, sub, v31)
            np.testing.assert_array_equal(dests[0], first)
            self.assertTrue((np.array(dests) >= low).all() and (np.array(dests) <= high).all())
            self.assertTrue(all(np.linalg.norm(a - b) >= .001 for i, a in enumerate(dests) for b in dests[i + 1:]))
        goal, sub = np.array([.1, .04]), np.array([0., -.1])
        np.testing.assert_array_equal(multi.build_lift_destinations(goal, sub, True)[0], goal)
        np.testing.assert_array_equal(multi.build_lift_destinations(goal, sub)[0], sub)
        np.testing.assert_array_equal(goal, [.1, .04])

    def test_pocket_thresholds_and_nonpinchable_gates(self):
        for shape in multi.PINCHABLE_SHAPES:
            base = dict(shape=shape, coverage=.81, macro_stall=0, unified_v31=True)
            for trigger in (dict(macro_stall=7), dict(swept_veto_streak=3), dict(reposition_streak=3),
                            dict(is_final=False, no_se2_prog=7)):
                self.assertTrue(multi.pinch_pocket_needed(**(base | trigger)))
                self.assertFalse(multi.pinch_pocket_needed(**(base | trigger | dict(coverage=.82))))
            self.assertFalse(multi.pinch_pocket_needed(**(base | dict(macro_stall=6, swept_veto_streak=2,
                                    reposition_streak=2, is_final=False, no_se2_prog=6))))
            self.assertFalse(multi.pinch_pocket_needed(**(base | dict(no_se2_prog=10))))
            parked = base | dict(parking_target=object(), coverage=.99)
            for trigger in (dict(macro_stall=5), dict(swept_veto_streak=2), dict(reposition_streak=2)):
                self.assertTrue(multi.pinch_pocket_needed(**(parked | trigger)))
            self.assertFalse(multi.pinch_pocket_needed(**(parked | dict(macro_stall=4, swept_veto_streak=1,
                                                                        reposition_streak=1))))
        for shape in ('square', 'pentagon', 'hexagon', 'triangle'):
            base = dict(shape=shape, coverage=.71, macro_stall=10, swept_veto_streak=20,
                        reposition_streak=20, no_se2_prog=20, is_final=False, unified_v31=True)
            self.assertFalse(multi.pinch_pocket_needed(**base))
            self.assertTrue(multi.pinch_pocket_needed(**(base | dict(macro_stall=11))))
            self.assertFalse(multi.pinch_pocket_needed(**(base | dict(macro_stall=11, coverage=.72))))
            self.assertFalse(multi.pinch_pocket_needed(**(base | dict(macro_stall=100, parking_target=object()))))

    def test_corner_counter_multiple_destinations_and_cooldown_actual_branch(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name)
                              and x.func.id == 'corner_reset_pull_allowed' for x in ast.walk(n.test)))
        for v31, results, attempts, count, cooldown in (
                (True, [(0, False), (0, False)], 2, 0, 4),
                (True, [(0, False), (6, True)], 2, 1, 5),
                (True, [(3, False)], 1, 1, 5),
                (True, [(6, True)], 1, 1, 5),
                (True, [(0, True)], 1, 0, 4),
                (False, [(0, False)], 1, 1, 5)):
            pull, restore = Mock(side_effect=results), Mock(return_value=(2, True))
            state = dict(vars(multi), unified_v31=v31, unified_v30=True, unified_v27=True, unified_v28=True,
                         unified_v29=True, geom=SimpleNamespace(shape='pentagon'), info={'coverage': .26},
                         macro_stall=12, steps_since_cov_gain=0, is_final=False, obs_pose=Pose([.18, .12]),
                         obs_y=.12, parking_target=None, pinch_cooldown=0, pinch_counts=[0], idx=0,
                         env=SimpleNamespace(poses=lambda: np.zeros((2, 3))), sc={'bystanders': []},
                         row={'wrist_restores': 0, 'wrist_restore_failures': 0}, edge_stages={},
                         deadlock_queue=[1], pinch_done=False, execute_tilted_back_edge_pull=pull,
                         restore_pusher_wrist=restore)
            execute([branch], state)
            self.assertEqual(pull.call_count, attempts)
            self.assertEqual(state['pinch_counts'], [count])
            self.assertEqual(state['pinch_cooldown'], cooldown)
            self.assertEqual(restore.call_count, int(count > 0))
            self.assertEqual(state['pinch_done'], count > 0)
            if v31:
                np.testing.assert_allclose(pull.call_args_list[0].args[2], [.1296, .055])
                if attempts == 2:
                    np.testing.assert_allclose(pull.call_args_list[1].args[2], [.099, .030])
                self.assertTrue(all(c.kwargs['corner_angle_fallback'] for c in pull.call_args_list))

    def test_actual_layer_budget_parking_and_helper_wiring(self):
        tree = episode_tree()
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                      and any(assigns(x, 'need_p_back') for x in n.body))
        state = dict(vars(multi), unified_v31=True, unified_v30=True, unified_v29=True, unified_v28=True,
                     unified_v27=True, unified_v26=True, unified_v24=True, pinch_done=False,
                     use_subgoal=True, full_random=False, parking_target=Pose([.1, .02]), deadlock_queue=[],
                     pinch_counts=[3], pinch_cooldown=0, idx=0, geom=SimpleNamespace(shape='T', symmetry=1),
                     active_goal=Pose([.1, .02]), final_goal=Pose(), obs_pose=Pose([0., -.1]),
                     no_y_escape=0, obs_y=-.1, goal_y=.02, macro_stall=5, obj_stalled=0, no_se2_prog=0,
                     swept_veto_streak=0, reposition_streak=0, info={'coverage': .99}, is_final=False)
        guard = compile(ast.Expression(branch.test), multi.__file__, 'eval')
        self.assertTrue(eval(guard, state))
        self.assertFalse(eval(guard, state | dict(unified_v31=False)))
        self.assertFalse(eval(guard, state | dict(geom=SimpleNamespace(shape='pentagon'))))
        stop = next(i for i, n in enumerate(branch.body) if assigns(n, 'lift_over_bystanders'))
        execute(branch.body[:stop + 1], state)
        self.assertTrue(state['need_p_pocket'] and state['lift_over_bystanders'])
        self.assertFalse(state['need_p_front'] or state['need_p_rot'])
        for v31 in (False, True):
            for shape in ('T', 'pentagon'):
                with patch.object(multi, 'execute_top_down_pinch_pull', return_value=(0, False)) as pinch, \
                        patch.object(multi, 'execute_tilted_back_edge_pull', return_value=(0, False)) as tilted:
                    multi.execute_back_rescue_v30(object(), Pose(), np.zeros(2), 0.,
                        SimpleNamespace(shape=shape), [], unified_v31=v31)
                self.assertEqual(pinch.call_args.kwargs['exact_dest_clearance'], v31)
                self.assertEqual(tilted.call_args.kwargs['corner_angle_fallback'], v31)
        lift_call = next(n for n in ast.walk(branch) if isinstance(n, ast.If)
                         and ast.unparse(n.test) == 'need_p_back and (not lift_over_bystanders)')
        pinch = Mock(return_value=(0, False))
        execute(lift_call.orelse, state | dict(env=object(), d_xy=np.zeros(2), rescue_goal=Pose(),
                                            sc={'bystanders': []}, execute_top_down_pinch_pull=pinch))
        self.assertTrue(pinch.call_args.kwargs['exact_dest_clearance'])


class PresetRunnerTests(unittest.TestCase):
    def test_cli_inheritance_version_and_call(self):
        args = multi.parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                                 '--seeds', '1', '--controller-preset', 'unified_v31'])
        self.assertTrue(args.use_subgoal and args.rear_micro_pull and args.resilient_recovery)
        names = {f'unified_v{i}' for i in range(24, 32)}
        tree = episode_tree()
        nodes = [n for n in tree.body if any(assigns(n, name) for name in names)]
        state = execute(nodes, {name: name == 'unified_v31' for name in names})
        self.assertTrue(all(state[name] for name in names))
        version = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == 'unified_v31')
        self.assertEqual(execute([version], state)['controller'], 'unified_v31')
        main = next(n for n in ast.parse(Path(multi.__file__).read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'main')
        nodes = [n for n in main.body if any(assigns(n, name) for name in names)]
        for version in range(24, 32):
            args.controller_preset = f'unified_v{version}'
            state = execute(nodes, dict(a=args))
            for i in range(24, 32):
                self.assertEqual(state[f'unified_v{i}'], i <= version)
        call = next(n for n in ast.walk(main) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == 'run_multi_object_episode')
        self.assertIn(('unified_v31', 'unified_v31'), [(k.arg, ast.unparse(k.value)) for k in call.keywords])

    def test_runner_cli_reports_and_strict_dev_gates(self):
        args = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'out']
        self.assertEqual(runner.parse_args(args).controller, 'unified_v28')
        self.assertEqual(runner.parse_args(args + ['--controller', 'unified_v31']).controller, 'unified_v31')
        for stage in runner.STAGES:
            paths = [runner.report_path(Path('out'), stage, f'unified_v{i}') for i in range(28, 32)]
            self.assertEqual(len(set(paths)), 4)
            self.assertEqual(paths[-1].name, f'phase4-unified_v31-{stage}.json')
        with tempfile.TemporaryDirectory() as tmp:
            root, weights = Path(tmp), {'policy': {'sha256': 'fixture'}}
            for stage in ('eval_normal', 'eval_random_dev'):
                cases = [('n2', 2, 88, 80), ('n3', 3, 88, 80)] if stage == 'eval_normal' else [
                    ('n2', 2, 24, 22), ('unrestricted', 2, 24, 22), ('n3', 3, 48, 44)]
                plan = {tag: dict(n_objects=n, seeds=list(range(count)), unrestricted_layout=tag == 'unrestricted')
                        for tag, n, count, success in cases}
                results = {tag: dict(episodes=count, successes=success, errors=0) for tag, n, count, success in cases}
                atomic(runner.report_path(root, stage, 'unified_v31'), dict(
                    phase='complete', stage=stage, controller='unified_v31', weights=weights, plan=plan,
                    results=results, seed_manifest_sha256=runner.MANIFEST_SHA256))
            self.assertEqual(len(runner.require_dev_gates(root, weights, 'unified_v31')), 2)
            with self.assertRaises(FileNotFoundError):
                runner.require_dev_gates(root, weights, 'unified_v30')
            for stage, tag, successes in (('eval_normal', 'n2', 79), ('eval_normal', 'n3', 79),
                    ('eval_random_dev', 'n2', 21), ('eval_random_dev', 'unrestricted', 21),
                    ('eval_random_dev', 'n3', 43)):
                path = runner.report_path(root, stage, 'unified_v31')
                original = json.loads(path.read_text())
                modified = json.loads(json.dumps(original))
                modified['results'][tag]['successes'] = successes
                atomic(path, modified)
                with self.assertRaisesRegex(ValueError, 'below 90%'):
                    runner.require_dev_gates(root, weights, 'unified_v31')
                atomic(path, original)
            path = runner.report_path(root, 'eval_random_dev', 'unified_v31')
            report = json.loads(path.read_text())
            report['seed_manifest_sha256'] = 'wrong'
            atomic(path, report)
            with self.assertRaisesRegex(ValueError, 'below 90%'):
                runner.require_dev_gates(root, weights, 'unified_v31')


if __name__ == '__main__':
    unittest.main()
