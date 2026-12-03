"""PhysX counterfactual rollouts from the live RoboTwin state."""
import numpy as np

from pointworld_robotwin_train.counterfactual import Snapshot


class PhysicsOracle:
    def __init__(self,settle_after=(),exact_pose_scores=False):
        self.settle_after=tuple(settle_after)
        self.exact_pose_scores=exact_pose_scores
        self.oracle_pose_rollouts=None
        self.oracle_height_rollouts=None
        self.oracle_tracking_rollouts=None

    def configure_prefix(self,commands,horizon):
        self.settle_after=tuple(sorted(set((int(commands),int(horizon)))))

    def observe(self, scene, robot, normals, base):
        self.points = scene['points'][scene['object_mask']]
        self.calls = 0
        self.truncated = 0
        self.restore_error = 0.

    def predict(self, paths, current):
        env = self.env
        snapshot = Snapshot(env)
        initial = env.poses()[0]
        local = (self.points-initial[:3,3])@initial[:3,:3]
        result = np.empty((*paths.shape[:2],len(local),3),dtype=np.float32)
        poses=np.empty((*paths.shape[:2],3),dtype=np.float64) if self.exact_pose_scores else None
        heights=np.empty(paths.shape[:2],dtype=float) if poses is not None else None
        tracking=np.ones(paths.shape[:2],dtype=bool) if poses is not None else None
        errors, steps = len(env.tracking_errors),len(env.servo_steps)
        failures, frames = env.ik_failures,env.physics_frames
        try:
            for candidate,(path, trajectory) in enumerate(zip(paths,result)):
                snapshot.restore()
                trajectory[0] = self.points
                if poses is not None:poses[candidate,0]=[initial[0,3],initial[1,3],np.arctan2(initial[1,0],initial[0,0])]
                if heights is not None:heights[candidate,0]=initial[2,3]
                self.calls += 1
                for index, waypoint in enumerate(path[1:],1):
                    tracked = env.move_tip(waypoint,.1)
                    if index in self.settle_after:
                        env.settle()
                    pose = env.poses()[0]
                    if poses is not None:poses[candidate,index]=[pose[0,3],pose[1,3],np.arctan2(pose[1,0],pose[0,0])]
                    if heights is not None:heights[candidate,index]=pose[2,3]
                    if tracking is not None:tracking[candidate,index]=tracked
                    trajectory[index] = local@pose[:3,:3].T+pose[:3,3]
                    if not tracked:
                        if heights is not None:heights[candidate,index+1:]=heights[candidate,index]
                        if tracking is not None:tracking[candidate,index:]=False
                        self.truncated += 1
                        trajectory[index+1:] = trajectory[index]
                        if poses is not None:poses[candidate,index+1:]=poses[candidate,index]
                        break
        finally:
            snapshot.restore()
            del env.tracking_errors[errors:]
            del env.servo_steps[steps:]
            env.ik_failures,env.physics_frames = failures,frames
            self.restore_error = max(self.restore_error,snapshot.error)
        self.oracle_pose_rollouts=poses
        self.oracle_height_rollouts=heights
        self.oracle_tracking_rollouts=tracking
        return result
