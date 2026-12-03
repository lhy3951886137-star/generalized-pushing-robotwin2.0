"""Validate isolated rotation-cost correction using recorded physical rollouts."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    root = p.parse_args().root
    previous = root.parent/'control-phase1-v4'
    spec = importlib.util.spec_from_file_location('frozen_v4_mppi', previous/'source/pointworld_robotwin_v2/mppi.py')
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    geometry = Geometry('T')
    cloud = np.column_stack([geometry.samples[::9], np.full(len(geometry.samples[::9]), .77)])
    class Static:
        def predict(self, paths, current):
            return np.broadcast_to(cloud, (len(paths), 21, *cloud.shape)).copy()
    for profile in ('legacy', 'expanded-v1', 'adaptive-v2', 'adaptive-v4'):
        for goal in ([0., .12], [0., .012]):
            kw = dict(samples=24, iterations=2, horizon=20, precision=True, geometry=geometry, control_profile=profile)
            a = old.MPPI(Static(), Pose(np.array(goal), 0.), 71, lambda q: np.zeros(len(q)), **kw)
            b = MPPI(Static(), Pose(np.array(goal), 0.), 71, lambda q: np.zeros(len(q)), **kw)
            pa, _, ia = a.plan(np.array([0., -.108, .755]), cloud, Pose(np.zeros(2), 0.))
            pb, _, ib = b.plan(np.array([0., -.108, .755]), cloud, Pose(np.zeros(2), 0.))
            np.testing.assert_array_equal(pa, pb); assert ia['selected_cost'] == ib['selected_cost']
    recorded = [json.loads(s) for s in (previous/'failure-probe/68000750-candidates.jsonl').read_text().splitlines()][-1]
    iteration = recorded['iterations'][-1]
    paths = np.asarray(iteration['paths']); poses = np.asarray(iteration['actual_physics_poses'])
    observed = Pose(np.array(recorded['observed_pose']['xy']), recorded['observed_pose']['yaw'])
    goal = Pose(np.array(recorded['goal']['xy']), recorded['goal']['yaw'])
    predictions = np.broadcast_to(cloud, (len(paths), 21, *cloud.shape))
    values = {}
    for profile in ('adaptive-v4', 'adaptive-v5','adaptive-v6'):
        planner = MPPI(Static(), goal, 1, lambda q: np.zeros(len(q)), samples=24, iterations=1,
                       horizon=20, precision=True, geometry=geometry, control_profile=profile)
        planner.execution_commands = 6
        planner.rotation_phase = profile == 'adaptive-v5'
        costs, _ = planner.costs(predictions, paths, np.diff(paths, axis=1), cloud, observed,
                                 np.asarray(iteration['reachability']), pose_rollouts=poses)
        torque_ids = [i for i, row in enumerate(iteration['records']) if row.get('torque_candidate')]
        values[profile] = {'hold': float(costs[1]), 'best_torque': float(costs[torque_ids].min())}
    assert values['adaptive-v4']['best_torque'] > values['adaptive-v4']['hold']
    assert values['adaptive-v5','adaptive-v6']['best_torque'] < values['adaptive-v5','adaptive-v6']['hold']
    planner = MPPI(Static(), Pose(np.zeros(2), 0.), 2, lambda q: np.zeros(len(q)), samples=24,
                   iterations=1, horizon=20, precision=True, geometry=geometry, control_profile='adaptive-v5','adaptive-v6')
    phases = []
    for yaw in (1.2, .8, .4):
        planner.plan(np.array([0., -.14, .755]), cloud, Pose(np.zeros(2), yaw))
        phases.append(planner.rotation_phase)
    assert phases == [True, True, False]
    result = dict(passed=True, unchanged_profile_exact_cases=8,
                  observed_rotation_hysteresis=phases, recorded_physical_counterfactual_costs=values,
                  no_new_physics_predictions_used_in_rescore=True)
    (root/'preflight.json').write_text(json.dumps(result, indent=2)); print(json.dumps(result))


if __name__ == '__main__':
    main()
