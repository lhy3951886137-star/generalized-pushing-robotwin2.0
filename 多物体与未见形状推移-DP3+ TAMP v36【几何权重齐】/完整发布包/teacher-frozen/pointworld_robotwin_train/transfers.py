"""Plan the airborne portion of a pre-push in joint space with mplib."""
import time

import numpy as np


class LiftTransfer:
    def __init__(self,env,robotwin):
        import mplib
        self.mplib = mplib
        self.env = env
        self.joints = env.articulation.get_active_joints()
        asset = robotwin/'assets/embodiments/franka-panda'
        self.planner = mplib.Planner(
            urdf=str(asset/'panda.urdf'),srdf=str(asset/'panda.srdf'),move_group='panda_hand',
            user_link_names=[link.name for link in env.articulation.get_links()],
            user_joint_names=[joint.name for joint in self.joints],use_convex=False,
        )
        base = env.articulation.get_root_pose()
        self.planner.set_base_pose(mplib.Pose(base.p,base.q))
        self.indices = np.asarray(self.planner.move_group_joint_indices,dtype=int)
        self.last_seconds = 0.
        self.last_status = 'not_run'

    def run(self,target,object_points):
        """Run a checked transfer. Return false before execution if no path exists."""
        started = time.monotonic()
        self.last_seconds = 0.
        self.planner.update_point_cloud(np.ascontiguousarray(object_points,dtype=np.float64),resolution=.007)
        hand_target = np.asarray(target)+[0,0,self.env.finger_length]
        goal = self.mplib.Pose(hand_target,self.env.fixed_hand_q)
        current = self.env.articulation.get_qpos().astype(np.float64)
        dt = self.env.scene.get_timestep()
        result = self.planner.plan_screw(goal,current,time_step=dt)
        if result['status']!='Success':
            result = self.planner.plan_pose(goal,current,time_step=dt,planning_time=.2)
        self.last_seconds = time.monotonic()-started
        self.last_status = str(result['status'])
        if result['status']!='Success':
            return False
        if len(result['position'])>750:
            self.last_status = f'path_too_long:{len(result["position"])}'
            return False
        for qpos in result['position']:
            for i,q in zip(self.indices,qpos):
                self.joints[i].set_drive_target(float(q))
            self.env._physics(1)
        for _ in range(50):
            if np.linalg.norm(self.env.tip_position()-target)<.0035:
                break
            self.env._physics(2)
        error = float(np.linalg.norm(self.env.tip_position()-target))
        self.env.tracking_errors.append(error)
        if error>.009:
            raise RuntimeError(f'mplib transfer executed but missed its endpoint by {error:.3g} m')
        return True
