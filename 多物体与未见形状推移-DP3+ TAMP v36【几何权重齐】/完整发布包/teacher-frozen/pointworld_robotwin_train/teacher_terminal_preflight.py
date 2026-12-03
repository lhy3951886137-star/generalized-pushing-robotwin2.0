"""Synthetic contract checks for teacher prefix completion and contact descent."""
import argparse,json
from pathlib import Path
import numpy as np
from pointworld_robotwin_train.aligned_torque_teacher import AlignedTeacher
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import landing_collision


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    geometry=Geometry('T')
    class Env:
        layout=[('T',np.zeros(2),0.)]
        def poses(self):
            matrix=np.eye(4);matrix[2,3]=.755;return matrix[None]
        def path_costs(self,paths):return np.zeros(len(paths))
    class Cache:exact_pose_scores=True
    teacher=AlignedTeacher(Env(),Pose(np.array([0.,.04]),0.),74814000,geometry,'adaptive-v6')
    teacher.execution_commands=3;teacher.teacher_recent=[Pose(np.zeros(2),0.)]
    cache=Cache();cache.oracle_pose_rollouts=np.zeros((2,31,3))
    cache.oracle_pose_rollouts[0,3,:2]=[0.,.04]
    cache.oracle_pose_rollouts[0,-1,:2]=[.15,0.]
    cache.oracle_height_rollouts=np.full((2,31),.755)
    cache.oracle_tracking_rollouts=np.ones((2,31),bool)
    teacher.dynamics=cache
    cloud=np.column_stack([geometry.samples[::9],np.full(len(geometry.samples[::9]),.771)])
    predicted=np.broadcast_to(cloud,(2,31,*cloud.shape)).copy()
    paths=np.broadcast_to(np.array([0.,-.14,.755]),(2,31,3)).copy()
    controls=np.diff(paths,axis=1)
    costs,records=teacher.costs(predicted,paths,controls,cloud,Pose(np.zeros(2),0.),np.zeros(2),cache.oracle_pose_rollouts)
    assert costs[0]<-1.5 and costs[0]<costs[1] and records[0]['teacher_prefix_is_terminal']
    cache.oracle_tracking_rollouts[0,3]=False
    bad,records=teacher.costs(predicted,paths,controls,cloud,Pose(np.zeros(2),0.),np.zeros(2),cache.oracle_pose_rollouts)
    assert not records[0]['teacher_prefix_is_terminal'] and bad[0]>0
    cache.oracle_tracking_rollouts[0,3]=True;cache.oracle_height_rollouts[0,3]=.80
    bad_height,records=teacher.costs(predicted,paths,controls,cloud,Pose(np.zeros(2),0.),np.zeros(2),cache.oracle_pose_rollouts)
    assert not records[0]['teacher_prefix_is_terminal'] and bad_height[0]>0
    low=np.array([[[0.,-.106,.763],[0.,-.106,.755]]])
    high=low.copy();high[0,0,2]=.805
    assert not landing_collision(low,Pose(np.zeros(2),0.),geometry.distance)[0]
    assert landing_collision(high,Pose(np.zeros(2),0.),geometry.distance)[0]
    result=dict(passed=True,scope='synthetic_CPU_contract_only_no_task_score',
                prefix_success_not_vetoed_by_unexecuted_remainder=True,
                tracking_failure_not_rewarded=True,height_failure_not_rewarded=True,
                low_contact_correction_allowed=True,descent_from_free_space_guarded=True)
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
