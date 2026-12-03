"""CPU wiring checks with static dynamics, never a teacher success-rate test."""
import argparse,json
from pathlib import Path
import numpy as np
from pointworld_robotwin_train.aligned_torque_teacher import AlignedTeacher
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    geometry=Geometry('T');cloud=np.column_stack([geometry.samples[::9],np.full(len(geometry.samples[::9]),.771)])
    all_paths=[]
    class Env:
        layout=[('T',np.zeros(2),0.)]
        def poses(self):
            matrix=np.eye(4);matrix[2,3]=.755;return matrix[None]
        def path_costs(self,paths):all_paths.append(paths.copy());return np.zeros(len(paths))
    class Static:
        def predict(self,paths,current):return np.broadcast_to(cloud,(len(paths),31,*cloud.shape)).copy()
    prefixes=[]
    for y in (.004,.08):
        planner=AlignedTeacher(Env(),Pose(np.array([0.,y]),0.),74810000,geometry,'adaptive-v6')
        assert planner.samples==48 and planner.horizon==30 and planner.dynamics.exact_pose_scores
        planner.dynamics=Static()
        path,_,info=planner.plan(np.array([0.,-.14,.755]),cloud,Pose(np.zeros(2),0.))
        assert path.shape==(31,3)
        assert info['execution_commands']==(3 if info['observed_coverage']>=.82 else 6)
        prefixes.append(info['execution_commands'])
        for paths in all_paths:
            assert np.linalg.norm(np.diff(paths,axis=1),axis=-1).max()<=.020001
        all_paths.clear()
    assert prefixes==[3,6]
    planner=AlignedTeacher(Env(),Pose(np.array([0.,.004]),0.),74812000,geometry,'adaptive-v6')
    planner.dynamics=Static()
    _,_,info=planner.plan(np.array([0.,-.14,.755]),cloud,Pose(np.array([0.,.03]),0.))
    assert info['execution_commands']==6 and info['observed_coverage']<.82
    assert info['teacher_planning_uses_current_GT'] and info['execution_phase_uses_student_RGBD']
    assert info['selected_max_tip_z_m']<=.805001

    result=dict(passed=True,scope='CPU_static_dynamics_interface_only_no_physics_or_task_score',
                samples=48,iterations=2,horizon=30,prefixes=prefixes,coarse_cap_passed=True,
                teacher_privilege_explicit=True)
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
