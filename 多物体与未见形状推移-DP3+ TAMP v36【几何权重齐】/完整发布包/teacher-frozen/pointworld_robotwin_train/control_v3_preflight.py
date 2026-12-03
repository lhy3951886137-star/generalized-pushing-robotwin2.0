import argparse,importlib.util,json
from pathlib import Path
import numpy as np
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.control_contract import contract
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI
from pointworld_robotwin_v2.servo_candidates import stalled_contact_paths


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    spec=importlib.util.spec_from_file_location('active_v2_baseline',r/'code-before/mppi.py')
    before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
    geometry=Geometry('T');pose=Pose(np.zeros(2),0.)
    cloud=np.column_stack([geometry.samples[::7],np.full(len(geometry.samples[::7]),.77)])
    class Static:
        def predict(self,paths,current):return np.broadcast_to(cloud,(len(paths),21,*cloud.shape)).copy()
    for profile in ('legacy','expanded-v1','adaptive-v2'):
        for target in ([0.,.12],[0.,.012]):
            kw=dict(samples=24,iterations=2,horizon=20,precision=True,geometry=geometry,control_profile=profile)
            x=before.MPPI(Static(),Pose(np.array(target),0.),71,lambda p:np.zeros(len(p)),**kw)
            y=MPPI(Static(),Pose(np.array(target),0.),71,lambda p:np.zeros(len(p)),**kw)
            pa,_,ia=x.plan(np.array([0.,-.108,.755]),cloud,pose);pb,_,ib=y.plan(np.array([0.,-.108,.755]),cloud,pose)
            np.testing.assert_array_equal(pa,pb);assert ia['selected_cost']==ib['selected_cost']
    planner=MPPI(Static(),pose,71,lambda p:np.zeros(len(p)),samples=24,iterations=2,horizon=20,
                 precision=True,geometry=geometry,control_profile='adaptive-v3')
    # Same rigid flow with a biased observed pose: GT endpoint scoring must
    # recover exact physical coverage rather than inherit that initial bias.
    planner.fine=True;planner.execution_commands=3
    paths=np.repeat(np.array([[[0.,-.108,.755]]]),21,axis=1)
    predicted=np.broadcast_to(cloud,(1,21,*cloud.shape)).copy()
    exact=np.zeros((1,21,3));controls=np.diff(paths,axis=1)
    biased=Pose(np.array([.012,0.]),0.)
    _,approx=planner.costs(predicted,paths,controls,cloud,biased,np.zeros(1))
    _,true=planner.costs(predicted,paths,controls,cloud,biased,np.zeros(1),pose_rollouts=exact)
    assert true[0]['predicted_coverage']==1. and approx[0]['predicted_coverage']<.95
    planner.goal=Pose(np.array([0.,.012]),0.);planner.stagnant=2
    planner.fine_step=.010
    jogs=stalled_contact_paths(planner,np.array([0.,-.108,.755]),pose)
    assert 2<=len(jogs)<=4
    assert all(np.linalg.norm(np.diff(path,axis=0),axis=-1).max()<=.010001 for path in jogs)
    planner.stagnant=0;assert not stalled_contact_paths(planner,np.array([0.,-.108,.755]),pose)
    result={'passed':True,'active_v2_and_legacy_exact_cases':6,'exact_gt_pose_score_removes_initial_fit_bias':True,
            'stalled_contact_trigger_and_bounds':True,'isolated_source':True,'contract':contract('adaptive-v3').json()}
    (r/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
