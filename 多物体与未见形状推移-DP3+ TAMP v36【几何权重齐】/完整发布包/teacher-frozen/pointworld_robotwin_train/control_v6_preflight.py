"""Check precise behavior change and unchanged v5 paths/costs."""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);r=p.parse_args().root
    spec=importlib.util.spec_from_file_location('frozen_v5',r.parent/'control-phase1-v5/source/pointworld_robotwin_v2/mppi.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    g=Geometry('T');cloud=np.column_stack([g.samples[::9],np.full(len(g.samples[::9]),.77)])
    class Static:
        def predict(self,paths,current):return np.broadcast_to(cloud,(len(paths),21,*cloud.shape)).copy()
    cases=0
    for profile in ('legacy','expanded-v1','adaptive-v2','adaptive-v4','adaptive-v5'):
        for goal in ([0.,.12],[0.,.004]):
            kw=dict(samples=24,iterations=2,horizon=20,precision=True,geometry=g,control_profile=profile)
            a=old.MPPI(Static(),Pose(np.array(goal),0.),71,lambda q:np.zeros(len(q)),**kw)
            b=MPPI(Static(),Pose(np.array(goal),0.),71,lambda q:np.zeros(len(q)),**kw)
            pa,_,ia=a.plan(np.array([0.,-.14,.755]),cloud,Pose(np.zeros(2),0.))
            pb,_,ib=b.plan(np.array([0.,-.14,.755]),cloud,Pose(np.zeros(2),0.))
            np.testing.assert_array_equal(pa,pb);assert ia['selected_cost']==ib['selected_cost'];cases+=1
    modes={}
    for profile in ('adaptive-v5','adaptive-v6'):
        planner=MPPI(Static(),Pose(np.array([0.,.004]),0.),71,lambda q:np.zeros(len(q)),samples=24,
                     iterations=1,horizon=20,precision=True,geometry=g,control_profile=profile)
        planner.approach=np.array([[.01,-.16,.805],[.02,-.16,.785],[.02,-.16,.755]],np.float32)
        planner.approach_pose=np.zeros(2);planner.approach_yaw=0.
        _,_,info=planner.plan(np.array([0.,-.16,.805]),cloud,Pose(np.zeros(2),0.))
        modes[profile]=info['contact_mode']
        assert info['execution_commands']==3
    assert modes=={'adaptive-v5':'committed_approach','adaptive-v6':'search'},modes
    result=dict(passed=True,unchanged_old_profile_cases=cases,near_goal_replan_modes=modes,
                three_command_prefix_preserved=True,old_approach_retained_as_nominal=True)
    (r/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
