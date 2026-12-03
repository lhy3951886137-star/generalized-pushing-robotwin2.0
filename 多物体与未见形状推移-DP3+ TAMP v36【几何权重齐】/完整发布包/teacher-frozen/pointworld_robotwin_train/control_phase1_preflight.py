"""Meaningful compatibility and action-bound checks before physical Phase1."""
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI
from pointworld_robotwin_v2.control_contract import contract
from pointworld_robotwin_v2.servo_candidates import servo_paths
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.teacher_retime_assay import bounded_waypoint


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root
    spec=importlib.util.spec_from_file_location('phase1_legacy_mppi',root/'code-before/mppi.py')
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    geometry=Geometry('T');pose=Pose(np.zeros(2),0.)
    observed=np.column_stack([geometry.samples[::7],np.full(len(geometry.samples[::7]),.77)])
    class Static:
        def predict(self,paths,current):return np.broadcast_to(observed,(len(paths),21,*observed.shape)).copy()
    comparisons=[]
    for goal_xy in ([0.,.12],[0.,.012],[.002,.004]):
        goal=Pose(np.array(goal_xy),0.);tip=np.array([0.,-.108,.755])
        kwargs=dict(samples=10,iterations=2,horizon=20,contact_weight=.65,precision=True,geometry=geometry)
        old=legacy.MPPI(Static(),goal,53,lambda x:np.zeros(len(x)),**kwargs)
        new=MPPI(Static(),goal,53,lambda x:np.zeros(len(x)),**kwargs)
        for _ in range(2):
            a,_,ia=old.plan(tip,observed,pose);b,_,ib=new.plan(tip,observed,pose)
            np.testing.assert_array_equal(a,b)
            assert ia['selected_cost']==ib['selected_cost']
            old.advance(4);new.advance(4)
        comparisons.append(True)
    checked=[]
    def feasible(paths):checked.append(paths.copy());return np.zeros(len(paths))
    new=MPPI(Static(),Pose(np.array([0.,.012]),0.),17,feasible,samples=24,iterations=2,
             horizon=20,precision=True,geometry=geometry,control_profile='expanded-v1')
    path,_,info=new.plan(np.array([0.,-.108,.755]),observed,pose)
    assert np.isfinite(path).all() and info['precision_phase']
    assert max(x['servo_candidates'] for x in info['refinements'])>0
    for paths in checked:
        delta=np.linalg.norm(np.diff(paths,axis=1),axis=-1)
        assert delta.max()<=.020001
        near=(np.minimum(paths[:,:-1,2],paths[:,1:,2])<.775)&(np.minimum(geometry.distance(pose.local(paths[:,:-1,:2])),geometry.distance(pose.local(paths[:,1:,:2])))<.025)
        assert delta[near].max()<=new.fine_step+1e-6
    assert contract('expanded-v1').fine_limit(.87)==.010
    assert contract('expanded-v1').fine_limit(.89)==.006
    assert contract().fine_limit(.95)==.004
    for cap in (.004,.010,.006):
        current=np.array([0.,-.108,.755]);target=current+np.array([0.,.030,0.])
        end,reached,bound=bounded_waypoint(current,target,pose,geometry,True,cap)
        assert not reached and bound==cap
        np.testing.assert_allclose(np.linalg.norm(end-current),cap,atol=1e-9)
    json.dumps(info)
    result=dict(passed=True,legacy_planner_cases=len(comparisons),legacy_paths_and_costs_identical=True,
                expanded_command_bounds=True,adaptive_fine_limits=True,servo_candidates_scored=True,
                replay_command_limits=True,control_contract=contract('expanded-v1').json())
    (root/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
