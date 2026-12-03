"""Goal ranking from predicted point clouds, independent of fitted object pose.

Planar goal geometry uses XY Chamfer distance; predicted3D height/rigidity remain
verification terms. Only a known target cloud and model predictions are read.
"""
import numpy as np
from scipy.spatial import cKDTree
from pointworld_robotwin_v2.geometry import rigid_fit


class PointGoalCosts:
    def __init__(self, planner, goal_points):
        self.planner = planner
        self.goal = np.asarray(goal_points)[:, :2]
        self.goal_tree = cKDTree(self.goal)

    def distance(self, cloud):
        xy = np.asarray(cloud)[:, :2]
        a = self.goal_tree.query(xy)[0].mean()
        b = cKDTree(xy).query(self.goal)[0].mean()
        return .5*float(a+b)

    def __call__(self, predicted, paths, controls, observed, pose, reachability, pose_rollouts=None):
        if pose_rollouts is not None:
            raise ValueError('Learned-policy candidate scoring must not receive simulator pose rollouts')
        values, records = [], []
        planner = self.planner
        for future, path, control, reach in zip(predicted, paths, controls, reachability):
            if reach >= 500:
                values.append(float(reach)); records.append({'reachable': False}); continue
            terminal = self.distance(future[-1])
            prefix = self.distance(future[planner.execution_commands])
            middle = [self.distance(future[t]) for t in range(10, planner.horizon, 10)]
            horizon = terminal + (.2*float(np.mean(middle)) if middle else 0.)
            task = 20*(.6*prefix+.4*horizon)
            _, _, residual = rigid_fit(observed, future[-1])
            height = float(np.abs(future[-1, :, 2]-observed[:, 2]).mean())
            _, _, prefix_residual = rigid_fit(observed, future[planner.execution_commands])
            prefix_height = float(np.abs(future[planner.execution_commands, :, 2]-observed[:, 2]).mean())
            energy = float(np.linalg.norm(control, axis=-1).mean())/planner.max_delta
            smooth = float(np.linalg.norm(np.diff(control, axis=0), axis=-1).mean())/planner.max_delta
            value = task+4*residual+3*height+.0002*energy+.0005*smooth+float(reach)
            values.append(value)
            records.append(dict(reachable=True, point_goal_chamfer_m=terminal,
                                execution_prefix_point_goal_chamfer_m=prefix,
                                task_cost_without_terminal=task, point_rigidity_error_m=residual,
                                z_drift_m=height, discounted_terminal_cost=0.,
                                execution_prefix_rigidity_error_m=prefix_residual,
                                execution_prefix_z_drift_m=prefix_height,
                                scoring='predicted_XY_point_goal_geometry_plus_3D_verification',
                                uses_fitted_object_pose_for_task=False, uses_simulator_ground_truth=False))
        return np.asarray(values), records


def prefer_policy_candidates(values, records, iteration, previous_policy_candidate):
    """Rank feasible Flow samples first; analytic hold cannot veto navigation.

    Slot provenance follows the frozen24x2 planner:12 policy routes in2..13,
    shifted by3 in its second iteration, plus the previous scored winner in23.
    Analytic candidates remain the fallback when no policy sample is safe.
    """
    values=np.asarray(values).copy()
    if len(values)!=24 or iteration not in (0,1):
        raise ValueError('Policy provenance requires the frozen24x2 planner')
    policy=np.zeros(24,bool)
    policy[2:14 if iteration==0 else 11]=True
    if iteration==1 and previous_policy_candidate:policy[23]=True
    safe=np.array([r.get('reachable',False)
                   and r.get('execution_prefix_z_drift_m',float('inf'))<=.020
                   and r.get('execution_prefix_rigidity_error_m',float('inf'))<=.020 for r in records])
    eligible=policy&safe&np.isfinite(values)&(values<50.)
    used=bool(eligible.any())
    for index,record in enumerate(records):
        record['flow_policy_candidate']=bool(policy[index])
        record['flow_policy_feasible']=bool(eligible[index])
        record['verifier_cost_before_policy_priority']=float(values[index])
    if used:
        # Constant priority preserves the verifier's ordering within learned
        # modes and keeps a valid learned approach ahead of a zero-motion hold.
        values[eligible]-=100.
    return values,records,used
