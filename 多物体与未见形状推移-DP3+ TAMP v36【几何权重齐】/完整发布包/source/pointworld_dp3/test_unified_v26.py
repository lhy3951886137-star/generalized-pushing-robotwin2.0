"""CPU-only Phase 3a regression checks; no simulator, checkpoints, or seed manifests.

Run with PYTHONPATH=source python -B -m unittest pointworld_dp3.test_unified_v26 -v.
Robot doubles exercise command generation and safety gates, not physical success rates.
"""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation  # Import native extensions before scoped module doubles.

from pointworld_dp3 import contact_escaper as escaper
from pointworld_dp3 import multi_object as multi
from pointworld_dp3 import train_multi_edge_r4 as training
from pointworld_dp3.common import file_sha256
from pointworld_dp3.features import rotation


class Pose:
    def __init__(self, p=(0., 0., 0.), q=(0., 1., 0., 0.)):
        self.p, self.q = np.asarray(p, float), np.asarray(q, float)

    def inv(self):
        return self

    def __mul__(self, other):
        return other

    def to_transformation_matrix(self):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(np.roll(self.q, -1)).as_matrix()
        matrix[:3, 3] = self.p
        return matrix


class ObservedPose:
    def __init__(self, xy, yaw=0.):
        self.xy, self.yaw = np.array(xy, float), yaw

    def world(self, points):
        return np.asarray(points) @ rotation(self.yaw).T + self.xy


class Joint:
    def __init__(self, name, target):
        self.name, self.target = name, target

    def set_drive_target(self, target):
        self.target = target


class Robot:
    """Record IK and joint commands without any object/simulator ground truth API."""
    def __init__(self, ik_mode='ok'):
        self.active_mask = np.array([True] * 7 + [False] * 2)
        self.limits = np.tile([-4., 4.], (9, 1))
        self.fixed_hand_q = np.array([0., 1., 0., 0.])
        self.finger_length, self.hand_index = 0., 0
        self.qpos = np.array([0., -.1, .84, 0., 0., 0., 0., .04, .04])
        self.joints = [Joint(f'arm{i}' if i < 7 else f'finger{i}', v) for i, v in enumerate(self.qpos)]
        self.hand = Pose(self.qpos[:3])
        self.articulation = SimpleNamespace(
            get_active_joints=lambda: self.joints, get_qpos=lambda: self.qpos.copy(),
            get_root_pose=lambda: Pose(),
            get_links=lambda: [SimpleNamespace(get_entity_pose=lambda: self.hand)],
        )
        self.pin = SimpleNamespace(compute_inverse_kinematics=self.ik)
        self.scene = SimpleNamespace(get_timestep=lambda: .05)
        self.ik_mode, self.ik_calls, self.physics = ik_mode, [], []

    def ik(self, index, target, *, initial_qpos, max_iterations, **kwargs):
        self.ik_calls.append((target, initial_qpos.copy()))
        result = initial_qpos.copy()
        result[:3] = target.p
        ok = self.ik_mode == 'ok' or (self.ik_mode == 'hover' and max_iterations == 120)
        if self.ik_mode == 'invalid':
            result[0] = np.nan
        return result, ok, 0.

    def tip_position(self):
        return self.qpos[:3].copy()

    def _physics(self, steps):
        self.qpos = np.array([joint.target for joint in self.joints])
        self.hand = Pose(self.qpos[:3])
        self.physics.append((steps, self.qpos.copy()))

    def settle(self):
        pass


class ControllerChecks(unittest.TestCase):
    def test_cli_presets_and_legacy_flags(self):
        args = ['--root', '.', '--robotwin', '.', '--policy', 'general', '--output', '.', '--seeds', '1']
        for preset in ('unified_v24', 'unified_v25', 'unified_v26'):
            parsed = multi.parse_args(args + ['--controller-preset', preset, '--edge-policy', 'edge'])
            self.assertEqual((parsed.controller_preset, parsed.edge_policy), (preset, 'edge'))
            self.assertTrue(parsed.rear_micro_pull and parsed.resilient_recovery and parsed.use_subgoal)
        legacy = ['--full-random', '--use-subgoal', '--phase-a-transfer', '--stall-recovery',
                  '--blocker-recovery', '--finish-recovery', '--terminal-alignment', '--compact-terminal',
                  '--resilient-recovery', '--rear-goal-recovery', '--guarded-finish']
        self.assertTrue(multi.parse_args(args + legacy).guarded_finish)  # v20
        parsed = multi.parse_args(args + legacy + ['--unrestricted-layout', '--adaptive-layout', '--rear-micro-pull'])
        self.assertTrue(parsed.rear_micro_pull)  # v23
        for controller in ('unified_v25', 'unified_v26'):
            for mode in ('edge', 'baseline', 'routed'):
                parsed = training.parse_args(['--base', 'base', '--output', 'output', '--controller', controller,
                                              '--policy-mode', mode])
                self.assertEqual((parsed.controller, parsed.policy_mode), (controller, mode))
        self.assertEqual(training.parse_args(['--base', 'base', '--output', 'output']).controller, 'unified_v26')

    def test_spatial_routing(self):
        general, triangle, edge = object(), object(), object()
        interior, wall = ObservedPose([0., -.1]), ObservedPose([.23, .18])
        def route(shape, pose=interior, goal=interior, random=False, tri=triangle, ed=edge):
            return multi.select_active_student(general, tri, ed, SimpleNamespace(shape=shape), pose, goal, random)
        self.assertIs(route('triangle', wall, wall, True), triangle)
        self.assertIs(route('square'), general)
        self.assertIs(route('square', wall), edge)
        self.assertIs(route('square', goal=wall), edge)
        self.assertIs(route('square', random=True), edge)
        self.assertIs(route('triangle', wall, tri=None), edge)
        self.assertIs(route('square', wall, ed=None), general)

    def test_rolling_progress_ignores_occlusion_jitter(self):
        state = multi.update_observed_progress(.70, np.zeros(2), None, None, 0, 0)
        for step in range(1, 21):
            state = multi.update_observed_progress(.70 + (step % 2) * .01,
                                                   np.full(2, .004 * (-1) ** step), *state)
            self.assertEqual(state[2:], (step, step))
        self.assertEqual(state[0], .71)  # best observed coverage is retained
        state = multi.update_observed_progress(.73, np.array([.012, 0.]), *state)
        self.assertEqual(state[2:], (0, 0))
        self.assertTrue(np.array_equal(state[1], [.012, 0.]))

    def test_confirmation_thresholds(self):
        for shape in ('rectangle', 'cross', 'T', 'L', 'square', 'triangle', 'pentagon', 'hexagon'):
            self.assertEqual(multi.confirmation_threshold(shape, True), .925 if shape in ('rectangle', 'cross') else .918)
            self.assertEqual(multi.confirmation_threshold(shape), .942 if shape in ('rectangle', 'cross') else .935)


class RescueChecks(unittest.TestCase):
    def setUp(self):
        modules = {'sapien': SimpleNamespace(Pose=Pose),
                   'pointworld_robotwin_v2': ModuleType('pointworld_robotwin_v2'),
                   'pointworld_robotwin_v2.geometry': SimpleNamespace(rotation=rotation, wrap=lambda a: (a + np.pi) % (2*np.pi) - np.pi)}
        self.module_patch = patch.dict(sys.modules, modules)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.geometry = SimpleNamespace(polygon=np.array([[-.02, -.02], [.02, -.02], [.02, .02], [-.02, .02]]), symmetry=1)

    def pinch(self, bystanders, high_lift, pose=None):
        robot = Robot()
        pose = pose or ObservedPose([0., -.16])
        with patch.object(escaper, 'find_grasp_chords', return_value=[(pose.xy, 0., .04)]) as chords:
            outcome = escaper.execute_top_down_pinch_pull(robot, pose, [.0, .04], 0., self.geometry,
                                                         bystanders, high_lift=high_lift)
        return outcome, robot, chords

    def test_high_lift_crosses_bystander_but_legacy_rejects(self):
        bystanders = [np.array([[0., -.06, .77]])]
        outcome, robot, chords = self.pinch(bystanders, True)
        self.assertEqual(outcome, (6, True))
        self.assertEqual(chords.call_args.kwargs['max_width'], .079)
        heights = [call[0].p[2] for call in robot.ik_calls]
        self.assertIn(.818, heights)
        self.assertIn(.860, heights)
        self.assertEqual(self.pinch(bystanders, False)[0], (0, False))
        self.assertTrue(all(joint.target == 0. for joint in robot.joints[7:]))

    def test_high_lift_rejects_unsafe_drop_and_open_pad_descent(self):
        radius = np.linalg.norm(self.geometry.polygon, axis=1).max()
        for point in ([0., .04], [radius + .013, .04], [.036, -.16]):
            outcome, robot, _ = self.pinch([np.array([[*point, .77]])], True)
            self.assertEqual(outcome, (0, False))
            self.assertEqual(robot.physics, [])
        self.assertEqual(self.pinch([np.array([[radius + .015, .04, .77]])], True)[0], (6, True))
        cloud = np.tile([.24, -.28, .77], (600, 1))
        cloud[1] = [0., .04, .77]  # A sparse landing hazard must survive any cloud-size heuristic.
        self.assertEqual(self.pinch([cloud], True)[0], (0, False))

    def test_high_lift_expands_grasp_bounds_without_changing_legacy(self):
        pose = ObservedPose([0., .20])
        self.assertEqual(self.pinch([], True, pose)[0], (6, True))
        self.assertEqual(self.pinch([], False, pose)[0], (0, False))
        outcome, robot, chords = self.pinch([], False)
        self.assertEqual(outcome, (6, True))
        self.assertEqual(chords.call_args.kwargs['max_width'], .076)
        self.assertIn(.768, [call[0].p[2] for call in robot.ik_calls])

    def test_corner_reach_and_legacy_bounds(self):
        pose = ObservedPose([.20, .18])
        for short_stroke in (True, False):
            self.assertEqual(escaper.execute_tilted_back_edge_pull(Robot(), pose, [.18, .16], self.geometry,
                                                                  short_stroke=short_stroke, wide_reach=True), (6, True))
        self.assertEqual(escaper.execute_tilted_back_edge_pull(Robot(), pose, [.18, .16], self.geometry,
                                                              short_stroke=True), (0, False))
        robot = Robot()
        self.assertEqual(escaper.execute_tilted_back_edge_pull(robot, pose, [.18, .16], self.geometry,
                                                              [np.array([[.235, .222, .77]])], wide_reach=True), (0, False))
        self.assertEqual(robot.physics, [])

    def test_joint_unfreeze_is_opt_in_and_interpolates_24_steps(self):
        robot = Robot('hover')
        start = robot.qpos.copy()
        self.assertEqual(escaper.restore_pusher_wrist(robot, force_transit=True, allow_joint_fallback=True), (24, True))
        self.assertEqual(len(robot.physics), 24)
        self.assertTrue(all(steps == 1 for steps, _ in robot.physics))
        target = robot.physics[-1][1]
        for i, (_, qpos) in enumerate(robot.physics, 1):
            np.testing.assert_allclose(qpos[:7], start[:7] + i/24 * (target[:7] - start[:7]))
            np.testing.assert_array_equal(qpos[7:], 0.)
        robot = Robot('hover')
        self.assertEqual(escaper.restore_pusher_wrist(robot, force_transit=True), (0, False))
        self.assertEqual(robot.physics, [])

    def test_joint_fallback_rejects_invalid_targets(self):
        robot = Robot('invalid')
        robot.limits[:] = [-.1, .1]  # also excludes the known neutral Franka configuration
        self.assertEqual(escaper.restore_pusher_wrist(robot, force_transit=True, allow_joint_fallback=True), (0, False))
        self.assertEqual(robot.physics, [])

    def test_known_neutral_unfreezes_when_all_ik_fails(self):
        robot = Robot('fail')
        commands, _ = escaper.restore_pusher_wrist(robot, force_transit=True, allow_joint_fallback=True)
        self.assertEqual(commands, 24)
        np.testing.assert_allclose(robot.qpos[:7], [0., -.4, 0., -2.2, 0., 1.8, .785])
        np.testing.assert_array_equal(robot.qpos[7:], 0.)


class EvaluationChecks(unittest.TestCase):
    def test_routed_commands_and_sha_audit_with_legacy_modes(self):
        # Execute the real evaluation function against local checkpoint files and a
        # queue double. No jobs, real layouts, or validation seed manifests are used.
        general = ('general',)
        triangle = ('triangle',)
        with tempfile.TemporaryDirectory() as tmp:
            base, output = Path(tmp) / 'base', Path(tmp) / 'output'
            output.mkdir()
            for name in set((*general, *triangle, *training.EDGE_GENERAL, *training.EDGE_TRIANGLE)):
                root = output if name in training.MODELS else base
                path = root / 'policies' / name / 'best.pt'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            shield = base / 'shield.pt'
            shield.write_bytes(b'shield')
            q = SimpleNamespace(root=output, config={'seed_block': 0, 'checkpoint_4a': str(shield), 'delta_4a': str(shield)})
            commands, corrupt_edge = [], False
            def jobs(queue, tag, case, shard):
                folder = output / tag
                commands.append(['--policy', 'placeholder'])
                return [folder], [dict(command=commands[-1], folder=folder, case=case)]
            def require(jobs, label):
                for job in jobs:
                    command = job['command']
                    def sha(flag):
                        return '+'.join(file_sha256(Path(p)) for p in command[command.index(flag)+1].split(','))
                    row = dict(controller_version=command[command.index('--controller-preset')+1],
                               policy_sha256=sha('--policy'), triangle_policy_sha256=sha('--triangle-policy'))
                    if '--edge-policy' in command:
                        row['edge_policy_sha256'] = 'wrong' if corrupt_edge else sha('--edge-policy')
                    trial = job['folder'] / 'multi2-42' / 'trial.json'
                    trial.parent.mkdir(parents=True, exist_ok=True)
                    trial.write_text(json.dumps(row))
            q.require = require
            fake_phase1 = SimpleNamespace(UNRESTRICTED_DISTRIBUTION='unused',
                                         make_phase1_plan=lambda *args: {'case': dict(n_objects=2, seeds=[42])})
            fake_suite = SimpleNamespace(GENERAL=general, TRIANGLE=triangle, multi_jobs=jobs,
                                         collect=lambda *args: dict(successes=1, episodes=1, rate=1., errors=0, mean_replans=1.))
            with patch.dict(sys.modules, {'pointworld_dp3.eval_multi_phase1': fake_phase1,
                                          'pointworld_dp3.evaluate_push_t_suite': fake_suite}), \
                    patch.object(training, 'prepare'), patch.object(training, 'audit_dataset_seeds', return_value=['mock-data']):
                for controller in ('unified_v25', 'unified_v26'):
                    for mode in ('edge', 'baseline', 'routed'):
                        training.evaluate(q, base, 'eval_normal', mode, None, None, controller=controller)
                        command = commands[-1]
                        expected = training.EDGE_GENERAL if mode == 'edge' else general
                        self.assertEqual(command[command.index('--policy')+1], ','.join(map(str, training.resolve_policy_paths(base, output, expected))))
                        self.assertEqual('--edge-policy' in command, mode == 'routed')
                        expected_tri = triangle if mode == 'baseline' else training.EDGE_TRIANGLE
                        self.assertEqual(command[command.index('--triangle-policy')+1], ','.join(map(str, training.resolve_policy_paths(base, output, expected_tri))))
                corrupt_edge = True
                with self.assertRaisesRegex(ValueError, 'Mismatched edge checkpoint'):
                    training.evaluate(q, base, 'eval_normal', 'routed', None, None)


if __name__ == '__main__':
    unittest.main()
