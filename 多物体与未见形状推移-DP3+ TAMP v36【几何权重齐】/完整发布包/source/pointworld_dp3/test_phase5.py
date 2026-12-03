"""Offline v29 regressions: observed geometry and robot doubles, no simulator or seeds.

On Windows run unittest with an in-memory fcntl stub, as for test_phase4.
"""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pointworld_dp3 import contact_escaper as escaper, multi_object as multi
from pointworld_dp3 import subgoal_planner as planner, train_bystander_r6 as runner
from pointworld_dp3.common import ORDER, atomic, file_sha256
from pointworld_dp3.test_phase3b import Pose
from pointworld_dp3.test_phase4 import geometry_doubles
from pointworld_dp3.test_unified_v26 import ObservedPose, Pose as RobotPose, Robot


def episode_tree():
    tree = ast.parse(Path(multi.__file__).read_text(encoding='utf-8'))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'run_multi_object_episode')


def assigns(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)


def execute(nodes, state):
    """Exercise the actual episode branches without importing the simulator."""
    # Extracted branches bypass the episode signature's optional preset defaults.
    state.setdefault('unified_v32', False)
    state.setdefault('unified_v33', False)
    state.setdefault('unified_v34', False)
    state.setdefault('unified_v35', False)
    state.setdefault('all_back_first', False)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), multi.__file__, 'exec'), state)
    return state


class PlannerTests(unittest.TestCase):
    def route(self, wall_top, **kwargs):
        wall = [np.column_stack([np.zeros(100), np.linspace(-.31, wall_top, 100)])]
        calls = []
        def profile(frame, event, value):
            if frame.f_code.co_name == 'astar' and frame.f_code.co_filename == planner.__file__:
                if event == 'call':
                    calls.append([frame.f_locals['hard_mask'].copy(), None, frame.f_locals['soft_cost'].copy()])
                elif event == 'return':
                    calls[-1][1] = value
        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            path = planner.plan_obstacle_free_waypoints([-.18, .03], [.18, .03], .035, wall,
                                                       avoid_back_edge=True, **kwargs)
        finally:
            sys.setprofile(previous)
        return path, calls

    def test_relaxed_pass_keeps_cap_and_stops_before_emergency(self):
        path, calls = self.route(.09, keep_back_cap_relaxed=True)
        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[0][1])
        self.assertIsNotNone(calls[1][1])
        self.assertTrue(calls[1][0][:, planner.GRID_Y > .136].all())
        self.assertGreater(len(path), 1)
        self.assertLessEqual(max(p[1] for p in path), .136)
        np.testing.assert_array_equal(path[-1], [.18, .03])

    def test_emergency_only_after_capped_pass_is_blocked(self):
        path, calls = self.route(.10, keep_back_cap_relaxed=True)
        self.assertEqual(len(calls), 3)
        self.assertIsNone(calls[0][1])
        self.assertIsNone(calls[1][1])
        self.assertIsNotNone(calls[2][1])
        self.assertTrue(calls[1][0][:, planner.GRID_Y > .136].all())
        self.assertFalse(calls[2][0][:, planner.GRID_Y > .136].any())
        self.assertGreater(max(p[1] for p in path), .136)
        # Even the emergency search retains the v28 6.5 soft back-edge cost.
        self.assertAlmostEqual(calls[2][2][-1, -1], 6.5 * ((planner.GRID_Y[-1] - .100) / .05) ** 2)

    def test_legacy_default_and_flag_forwarding(self):
        default, calls = self.route(.10)
        explicit, _ = self.route(.10, keep_back_cap_relaxed=False)
        np.testing.assert_array_equal(default, explicit)
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[1][0][:, planner.GRID_Y > .136].any())
        geometry = SimpleNamespace(polygon=np.array([[-.02, -.02], [.02, .02]]), symmetry=4)
        with geometry_doubles(), patch.object(planner, 'plan_obstacle_free_waypoints',
                                              return_value=[np.array([.03, 0.])]) as plan:
            planner.compute_active_subgoal(Pose([0., 0.]), Pose([.03, 0.]), geometry, [],
                                           avoid_back_edge=True, keep_back_cap_relaxed=True)
        self.assertTrue(plan.call_args.kwargs['keep_back_cap_relaxed'])


class CornerRobot(Robot):
    def ik(self, index, target, **kwargs):
        result, ok, error = super().ik(index, target, **kwargs)
        # Only the outer corner descent is unreachable; inward contact is feasible.
        if abs(target.p[0]) > .17 and target.p[1] > .15 and target.p[2] < .80:
            ok = False
        return result, ok, error


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules, {'sapien': SimpleNamespace(Pose=RobotPose)})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def pull(self, sign=1, half_width=.04, **kwargs):
        robot = CornerRobot()
        geometry = SimpleNamespace(polygon=np.array([[-half_width, -.02], [half_width, -.02],
                                                      [half_width, .02], [-half_width, .02]]))
        result = escaper.execute_tilted_back_edge_pull(robot, ObservedPose([sign * .18, .15]),
                                                      [sign * .15, .03], geometry, **kwargs)
        return result, robot

    def test_inward_contact_after_outer_ik_failure_both_corners(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                result, robot = self.pull(sign, wide_reach=True, corner_inward_offset=True)
                self.assertEqual(result, (6, True))
                contacts = [t.p[0] for t, _ in robot.ik_calls if t.p[1] > .15 and t.p[2] < .80]
                self.assertAlmostEqual(contacts[0], sign * .18)
                self.assertTrue(any(np.isclose(x, sign * .156) for x in contacts))
                # The real transit/descent commands must use the selected contact.
                self.assertTrue(any(np.isclose(q[0], sign * .156) and np.isclose(q[2], .755)
                                    for _, q in robot.physics))

    def test_no_shift_outside_observed_polygon_or_without_opt_in(self):
        for options in (dict(wide_reach=True), dict(wide_reach=True, corner_inward_offset=False),
                        dict(wide_reach=True, corner_inward_offset=True, short_stroke=True),
                        dict(wide_reach=False, corner_inward_offset=True)):
            with self.subTest(options=options):
                result, robot = self.pull(**options)
                self.assertEqual(result, (0, False))
                self.assertFalse(robot.physics)
        result, robot = self.pull(half_width=.01, wide_reach=True, corner_inward_offset=True)
        self.assertEqual(result, (0, False))
        self.assertFalse(any(np.isclose(t.p[0], .156) for t, _ in robot.ik_calls))

    def test_shifted_blade_still_checks_observed_bystanders(self):
        result, robot = self.pull(wide_reach=True, corner_inward_offset=True,
                                  bystanders=[np.array([[.130, .192, .77]])])
        self.assertEqual(result, (0, False))
        self.assertFalse(robot.physics)
        self.assertFalse(any(np.isclose(t.p[0], .156) for t, _ in robot.ik_calls))


class SchedulerTests(unittest.TestCase):
    def choose(self, metrics, *, moved=(), v29=True):
        """Geometry protocol doubles independently control each topology criterion.

        Two pending objects plus two completed bystanders permit 0..2 blocked
        corridors. No numeric clearance/distance tie can override a priority.
        """
        class Footprint:
            def __init__(self, idx, goal):
                self.idx, self.goal = idx, goal

            def distance(self, other):
                if self.goal and not other.goal:
                    return .0 if metrics[self.idx]['goal'] and other.idx == 3 else .5
                if not self.goal and other.goal:
                    return .5
                return .5

            def intersects(self, corridor):
                if self.goal:
                    return bool(metrics[self.idx]['trap'])
                return False

        class Corridor:
            def __init__(self, points):
                self.idx = int(points[0][0])

            def buffer(self, radius):
                return self

            def intersects(self, footprint):
                return footprint.idx in (2, 3)[:metrics[self.idx]['corridor']]

        poses = [Pose([i, 0.]) for i in range(4)]
        targets = [('square', Pose([i, 2. if i == 0 else 1.])) for i in range(4)]
        with geometry_doubles(), \
                patch('shapely.geometry.LineString', Corridor), \
                patch('pointworld_robotwin_train.shapes.footprint',
                      side_effect=lambda shape, xy, yaw: Footprint(int(xy[0]), bool(xy[1]))):
            return multi.choose_next_object(poses, [SimpleNamespace(shape='square')] * 4, targets,
                                            [False, False, True, True], unified_v28=True,
                                            unified_v29=v29, moved_blockers=moved)

    def test_lexicographic_priority_regressions(self):
        clear = dict(goal=0, corridor=0, trap=0)
        cases = [
            # Moved blockers last, even if every other criterion favors them.
            ([clear, dict(goal=1, corridor=2, trap=1)], (0,), 1),
            # v28 sums goal blockage + goal trapping and chooses blocked object 1.
            ([dict(goal=0, corridor=0, trap=1), dict(goal=1, corridor=0, trap=0)], (), 0),
            # Corridor blockage must precede goal trapping (v28 chooses 1).
            ([dict(goal=0, corridor=0, trap=1), dict(goal=0, corridor=2, trap=0)], (), 0),
            ([dict(goal=0, corridor=0, trap=1), clear], (), 1),
        ]
        for metrics, moved, expected in cases:
            with self.subTest(metrics=metrics, moved=moved):
                self.assertEqual(self.choose(metrics, moved=moved), expected)
        for metrics, _, _ in cases[1:3]:
            self.assertEqual(self.choose(metrics, v29=False), 1)

    def test_completed_blocker_gets_park_budget_and_cannot_be_parked_twice(self):
        loop = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.For)
                    and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name)
                    and n.iter.func.id == 'rank_override_blockers')
        for v29, moved, expect in ((True, set(), True), (False, set(), False), (True, {1}, False)):
            state = dict(unified_v29=v29, unified_v25=True, unified_v28=True, completed=[False, True],
                         a=0, moved_blockers=moved, attempts=[5, 38], budgets=[38, 38],
                         geometries=[SimpleNamespace(shape='square')] * 2,
                         observed_poses=[Pose([0., 0.]), Pose([.04, 0.])],
                         targets=[('square', Pose([.15, 0.]))] * 2,
                         rank_override_blockers=multi.rank_override_blockers, yielded_objects=set(),
                         macro_stall=8, anchor_stall=0, swept_veto_streak=0,
                         override_park=None, row={'blocker_parks': 0},
                         footprint=lambda *a: SimpleNamespace(distance=lambda *a: 0.),
                         active_poly=SimpleNamespace(distance=lambda *a: 0.),
                         find_temporary_parking_pose=lambda *a, **k: Pose([-.15, -.15]),
                         corridor=None, goal_poly=None)
            with geometry_doubles():
                execute([loop], state)
            self.assertEqual(state['override_park'] is not None, expect)
            if expect:
                self.assertEqual(state['budgets'][1], 50)
                self.assertEqual(state['park_deadline'], 50)
                self.assertEqual(state['resume_after_park'], 0)
                self.assertEqual(state['moved_blockers'], {1})

    def test_yield_skips_parked_blocker_only_in_v29(self):
        loop = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == 'j'
                    and isinstance(n.iter, ast.Name) and n.iter.id == 'unfinished')
        for v29 in (False, True):
            state = dict(unified_v29=v29, unfinished=[0, 1, 2], moved_blockers={1}, current_idx=0,
                         attempts=[0] * 3, budgets=[38] * 3, yielded_objects=set(), blockers=[],
                         geometries=[SimpleNamespace(shape='square')] * 3,
                         observed_poses=[Pose([0., 0.])] * 3,
                         footprint=lambda *a: None, active_poly=SimpleNamespace(distance=lambda *a: .01))
            execute([loop], state)
            self.assertEqual([j for _, j in state['blockers']], [2] if v29 else [1, 2])


class ControllerTests(unittest.TestCase):
    def test_confirmation_and_short_rear_guard_unchanged(self):
        for shape in ORDER:
            expected = .925 if shape in ('rectangle', 'cross') else .918
            for plenty in (False, True):
                self.assertEqual(multi.confirmation_threshold(shape, unified_v29=True, unified_v28=True,
                                                              plenty_budget=plenty), expected)
        self.assertFalse(multi.short_rear_pull_allowed(.042, .107, .02, .8, 20, 20))

    def test_corner_reset_shape_split_and_original_trigger_boundaries(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and any(isinstance(x, ast.Name) and x.id == 'unified_v27' for x in ast.walk(n.test))
                      and any(assigns(x, 'recovery_mode') and isinstance(x.value, ast.Constant)
                              and x.value.value == 'corner_reset_pull' for x in ast.walk(n)))
        code = compile(ast.Expression(branch.test), multi.__file__, 'eval')
        state = dict(unified_v30=False, unified_v27=True, unified_v28=True, unified_v29=True, is_final=True,
                     parking_target=None, pinch_cooldown=0, info={'coverage': .80}, macro_stall=12,
                     steps_since_cov_gain=0, obs_y=.095, obs_pose=Pose([0., .095]),
                     pinch_counts=[0], idx=0, PINCHABLE_SHAPES=multi.PINCHABLE_SHAPES)
        self.assertEqual(multi.PINCHABLE_SHAPES, ('T', 'L', 'cross', 'asymmetric'))
        for shape in (*multi.PINCHABLE_SHAPES, 'pentagon', 'square'):
            state['geom'] = SimpleNamespace(shape=shape)
            self.assertEqual(eval(code, state), shape not in multi.PINCHABLE_SHAPES)
            self.assertTrue(eval(code, dict(state, unified_v29=False)))
        state['geom'] = SimpleNamespace(shape='square')
        for change in (dict(is_final=False), dict(parking_target=object()), dict(pinch_cooldown=1),
                       dict(info={'coverage': .69}), dict(info={'coverage': .91}),
                       dict(macro_stall=11, steps_since_cov_gain=13), dict(pinch_counts=[3]), dict(obs_y=.094)):
            self.assertFalse(eval(code, dict(state, **change)), change)
        self.assertTrue(eval(code, dict(state, obs_y=.060, obs_pose=Pose([.145, .060]))))
        self.assertTrue(eval(code, dict(state, macro_stall=0, steps_since_cov_gain=14)))

    def test_pocket_and_back_escape_thresholds_in_actual_episode(self):
        branch = next(n for n in ast.walk(episode_tree()) if isinstance(n, ast.If)
                      and any(assigns(x, 'need_p_back') for x in n.body))
        stop = next(i for i, n in enumerate(branch.body) if assigns(n, 'lift_over_bystanders'))
        nodes = branch.body[2:stop]  # rescue_goal/yaw_rem precede the recovery predicates.
        for shape in (*multi.PINCHABLE_SHAPES, 'pentagon', 'square'):
            for stall, coverage in ((8, .70), (9, .79), (9, .80), (10, .71), (11, .71), (11, .72)):
                state = dict(unified_v26=True, unified_v27=True, unified_v28=True, unified_v29=True,
                             unified_v31=False, pinch_pocket_needed=multi.pinch_pocket_needed,
                             swept_veto_streak=0, reposition_streak=0, is_final=True,
                             geom=SimpleNamespace(shape=shape), PINCHABLE_SHAPES=multi.PINCHABLE_SHAPES,
                             macro_stall=stall, info={'coverage': coverage}, obs_y=.095, goal_y=.03,
                             no_y_escape=2, obj_stalled=0, no_se2_prog=0, yaw_rem=0., parking_target=None)
                execute(nodes, state)
                self.assertTrue(state['need_p_back'])
                expected = (stall >= 9 and coverage < .80) if shape in multi.PINCHABLE_SHAPES else (
                    stall >= 11 and coverage < .72)
                self.assertEqual(state['need_p_pocket'], expected)
                legacy = execute(nodes, dict(state, unified_v29=False))
                self.assertFalse(legacy['need_p_back'])
                self.assertEqual(legacy['need_p_pocket'], stall >= 11 and coverage < .72)
                parked = execute(nodes, dict(state, parking_target=object()))
                self.assertTrue(parked['need_p_back'])
                self.assertFalse(parked['need_p_pocket'])
        for y, goal, stall, count, expect in ((.095, .03, 0, 2, True), (.095, .03, 20, 1, False),
                                            (.110, .09, 5, 0, True), (.109, .08, 5, 0, False),
                                            (.110, .10, 5, 0, False), (.110, .08, 4, 0, False)):
            actual = execute(nodes, dict(state, obs_y=y, goal_y=goal, macro_stall=stall, no_y_escape=count))
            self.assertEqual(actual['need_p_back'], expect)

    def test_budget_matrix_and_preset_implications(self):
        tree = episode_tree()
        names = {'budgets', 'base_scene_limit', 'max_total_replans'}
        nodes = [n for n in ast.walk(tree) if (isinstance(n, ast.Assign) and any(assigns(n, name) for name in names))
                 or (isinstance(n, ast.If) and ast.unparse(n.test) == 'unified_v29 and full_random and (n_objects >= 3)')]
        nodes.sort(key=lambda n: n.lineno)
        # Nested assignments are already executed by the containing v29 If.
        nodes = [n for n in nodes if not any(n is child for parent in nodes if isinstance(parent, ast.If)
                                             for child in parent.body)]
        for v29 in (False, True):
            for random in (False, True):
                for n in (2, 3, 4):
                    per_obj = 42 if random else 38
                    state = execute(nodes, dict(unified_v29=v29, unified_v24=True, full_random=random,
                                                n_objects=n, max_replans_per_obj=per_obj, guarded_finish=True))
                    if v29 and random and n >= 3:
                        self.assertEqual((state['max_replans_per_obj'], state['base_scene_limit'],
                                          state['max_total_replans']), (50, 50 * n, 50 * n + 36))
                        self.assertEqual(state['budgets'], [50] * n)
                    else:
                        base = n * per_obj + (18 if n >= 3 else 12)
                        self.assertEqual((state['base_scene_limit'], state['max_total_replans']), (base, base + 12))
                        self.assertEqual(state['budgets'], [per_obj] * n)
        args = multi.parse_args(['--root', '.', '--robotwin', '.', '--policy', 'p', '--output', '.',
                                 '--seeds', '1', '--controller-preset', 'unified_v29'])
        self.assertTrue(args.rear_micro_pull and args.use_subgoal and args.adaptive_layout)
        main = next(n for n in ast.parse(Path(multi.__file__).read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'main')
        flags = [n for n in main.body if isinstance(n, ast.Assign)
                 and any(assigns(n, f'unified_v{i}') for i in range(24, 30))]
        state = execute(flags, dict(a=args))
        self.assertTrue(all(state[f'unified_v{i}'] for i in range(24, 30)))

    def test_all_subgoal_and_rescue_calls_forward_v29_flags(self):
        calls = [n for n in ast.walk(episode_tree()) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        schedules = [n for n in calls if n.func.id == 'choose_next_object']
        self.assertEqual(len(schedules), 2)
        for call in schedules:
            keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
            self.assertEqual(keywords['unified_v29'], 'unified_v29')
            self.assertEqual(keywords['moved_blockers'], 'moved_blockers if unified_v29 else ()')
        confirmations = [n for n in calls if n.func.id == 'confirmation_threshold']
        self.assertEqual(len(confirmations), 2)
        for call in confirmations:
            self.assertIn(('unified_v29', 'unified_v29'),
                          [(kw.arg, ast.unparse(kw.value)) for kw in call.keywords])
        plans = [n for n in calls if n.func.id == 'compute_active_subgoal']
        self.assertEqual(len(plans), 3)
        for call in plans:
            self.assertIn(('keep_back_cap_relaxed', 'unified_v29'),
                          [(kw.arg, ast.unparse(kw.value)) for kw in call.keywords])
        pulls = [n for n in calls if n.func.id == 'execute_tilted_back_edge_pull'
                 and not any(kw.arg == 'short_stroke' and isinstance(kw.value, ast.Constant)
                             and kw.value.value is True for kw in n.keywords)]
        # The v31 corner call is separately exercised by test_phase7.
        pulls = [n for n in pulls if not any(kw.arg == 'corner_angle_fallback'
                 and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in n.keywords)]
        self.assertEqual(len(pulls), 2)
        for call in pulls:
            self.assertIn(('corner_inward_offset', 'unified_v29'),
                          [(kw.arg, ast.unparse(kw.value)) for kw in call.keywords])


class RunnerTests(unittest.TestCase):
    def test_controller_cli_and_report_paths(self):
        args = ['--base', 'base', '--phase2', 'p2', '--phase3b', 'p3', '--output', 'output']
        self.assertEqual(runner.parse_args(args).controller, 'unified_v28')
        self.assertEqual(runner.parse_args(args + ['--controller', 'unified_v29']).controller, 'unified_v29')
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            runner.parse_args(args + ['--controller', 'unified_v37'])
        for stage in runner.EVAL_COHORTS.keys() | {'eval_final_blind', 'eval_single_regression'}:
            self.assertEqual(runner.report_path(Path('x'), stage).name, f'phase4-{stage}.json')
            self.assertEqual(runner.report_path(Path('x'), stage, 'unified_v29').name,
                             f'phase4-unified_v29-{stage}.json')

    def write_gates(self, root, controller, weights):
        for stage, counts in (('eval_normal', (88, 88)), ('eval_random_dev', (24, 48, 24))):
            plan, results = {}, {}
            for i, count in enumerate(counts):
                plan[str(i)] = dict(n_objects=2 if i != 1 else 3, unrestricted_layout=i == 2,
                                    seeds=list(range(count)))
                results[str(i)] = dict(episodes=count, successes=count, errors=0)
            atomic(runner.report_path(root, stage, controller), dict(phase='complete', stage=stage,
                   controller=controller, weights=weights, plan=plan, results=results,
                   seed_manifest_sha256=runner.MANIFEST_SHA256))

    def test_dev_gates_use_matching_controller_and_retain_all_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, weights = Path(tmp), {'policy': {'sha256': 'same'}}
            self.write_gates(root, 'unified_v28', weights)
            with self.assertRaises(FileNotFoundError):
                runner.require_dev_gates(root, weights, 'unified_v29')
            self.write_gates(root, 'unified_v29', weights)
            hashes = runner.require_dev_gates(root, weights, 'unified_v29')
            self.assertEqual(hashes, {stage: file_sha256(runner.report_path(root, stage, 'unified_v29'))
                                      for stage in runner.EVAL_COHORTS})
            path = runner.report_path(root, 'eval_random_dev', 'unified_v29')
            original = json.loads(path.read_text())
            for field, value, error in (('controller', 'unified_v28', 'identity'),
                                        ('weights', {}, 'identity'), ('seed_manifest_sha256', 'wrong', '90%')):
                atomic(path, dict(original, **{field: value}))
                with self.assertRaisesRegex(ValueError, error):
                    runner.require_dev_gates(root, weights, 'unified_v29')
            for field, value in (('successes', 21), ('errors', 1), ('episodes', 23)):
                report = json.loads(json.dumps(original))
                report['results']['0'][field] = value
                atomic(path, report)
                with self.assertRaises(ValueError):
                    runner.require_dev_gates(root, weights, 'unified_v29')
            self.assertEqual(len(runner.require_dev_gates(root, weights)), 2)

    def test_evaluation_routes_and_final_blind_checks_selected_controller_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, p2, p3, output = [Path(tmp) / name for name in ('base', 'p2', 'p3', 'out')]
            for names in runner.SPECS.values():
                for name, path in zip(names, runner.resolve_policy_paths(base, p2, p3, output, names)):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(name.encode())
            shield = Path(tmp) / 'shield.pt'
            shield.write_bytes(b'shield')
            commands = []
            q = SimpleNamespace(root=output, config={'seed_block': 0, 'checkpoint_4a': str(shield),
                                                     'delta_4a': str(shield)})
            def jobs(queue, tag, case, shard):
                folder = output / tag
                command = ['--policy', 'placeholder']
                commands.append(command)
                return [folder], [dict(command=command, folder=folder, case=case)]
            def require(jobs, label):
                for job in jobs:
                    command = job['command']
                    row = dict(controller_version=command[command.index('--controller-preset') + 1])
                    for key in runner.SPECS:
                        paths = command[command.index('--' + key.replace('_', '-')) + 1].split(',')
                        row[key + '_sha256'] = '+'.join(file_sha256(Path(p)) for p in paths)
                    path = job['folder'] / 'multi2-42' / 'trial.json'
                    atomic(path, row)
            q.require = require
            # Synthetic cohort only; never read or render sealed layouts.
            drawn = dict(development=[42], validation=[100_000_000])
            plan = lambda *a: {'case': dict(n_objects=2, seeds=[42])}
            fake_phase1 = SimpleNamespace(UNRESTRICTED_DISTRIBUTION='unrestricted-table-v1', make_phase1_plan=plan)
            fake_suite = SimpleNamespace(multi_jobs=jobs, collect=lambda *a: dict(episodes=1, successes=1))
            with patch.dict(sys.modules, {'pointworld_dp3.eval_multi_phase1': fake_phase1,
                                          'pointworld_dp3.evaluate_push_t_suite': fake_suite}), \
                    patch.object(runner, 'archived_manifest', return_value=drawn), \
                    patch.object(runner, 'prepare'), patch.object(runner, 'audit_datasets', return_value=['audit']), \
                    patch.object(runner, 'replay_datasets', return_value=[]):
                for stage in ('eval_normal', 'eval_random_dev'):
                    runner.evaluate(q, base, p2, p3, stage, drawn, runner.MANIFEST_SHA256, controller='unified_v29')
                    report = json.loads(runner.report_path(output, stage, 'unified_v29').read_text())
                    self.assertEqual(report['controller'], 'unified_v29')
                    self.assertEqual(report['plan']['case']['controller'], 'unified_v29')
                    self.assertFalse(runner.report_path(output, stage).exists())
                    self.assertEqual(commands[-1][commands[-1].index('--controller-preset') + 1], 'unified_v29')
                with patch.object(runner, 'require_dev_gates', side_effect=ValueError('below 90%')) as gates, \
                        patch.object(runner, 'make_blind_plan') as blind:
                    before = len(commands)
                    with self.assertRaisesRegex(ValueError, '90%'):
                        runner.evaluate(q, base, p2, p3, 'eval_final_blind', drawn,
                                        runner.MANIFEST_SHA256, controller='unified_v29')
                    self.assertEqual(gates.call_args.args[2], 'unified_v29')
                    blind.assert_not_called()
                    self.assertEqual(len(commands), before)
                with patch.object(runner, 'require_dev_gates', return_value={'normal': 'hash'}) as gates, \
                        patch.object(runner, 'make_blind_plan', side_effect=plan):
                    runner.evaluate(q, base, p2, p3, 'eval_final_blind', drawn,
                                    runner.MANIFEST_SHA256, controller='unified_v29')
                    report = json.loads(runner.report_path(output, 'eval_final_blind', 'unified_v29').read_text())
                    self.assertEqual(report['dev_gate_sha256'], {'normal': 'hash'})


if __name__ == '__main__':
    unittest.main()
