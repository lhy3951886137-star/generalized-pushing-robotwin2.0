"""Adaptive-prefix, torque-sign, shared-prior slot and compatibility checks."""
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.oracle import PhysicsOracle
from pointworld_robotwin_v2.control_contract import contract
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI
from pointworld_robotwin_v2.servo_candidates import torque_proposals


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    spec=importlib.util.spec_from_file_location('before_adaptive_mppi',root/'code-before/mppi.py')
    before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
    geometry=Geometry('T');pose=Pose(np.zeros(2),0.)
    cloud=np.column_stack([geometry.samples[::7],np.full(len(geometry.samples[::7]),.77)])
    class Static:
        def predict(self,paths,current):return np.broadcast_to(cloud,(len(paths),21,*cloud.shape)).copy()
    for profile in ('legacy','expanded-v1'):
        for target in ([0.,.12],[0.,.012],[.002,.004]):
            kwargs=dict(samples=24,iterations=2,horizon=20,contact_weight=.65,precision=True,geometry=geometry,control_profile=profile)
            old=before.MPPI(Static(),Pose(np.array(target),0.),29,lambda x:np.zeros(len(x)),**kwargs)
            new=MPPI(Static(),Pose(np.array(target),0.),29,lambda x:np.zeros(len(x)),**kwargs)
            tip=np.array([0.,-.108,.755])
            a_path,_,ai=old.plan(tip,cloud,pose);b_path,_,bi=new.plan(tip,cloud,pose)
            np.testing.assert_array_equal(a_path,b_path);assert ai['selected_cost']==bi['selected_cost']
    c=contract('adaptive-v2')
    assert c.execution_commands(.819,True)==6 and c.execution_commands(.82,False)==3
    assert c.fine_limit(.87)==.010 and c.fine_limit(.88)==.006
    class PrefixStatic(Static):
        def configure_prefix(self,n,h):self.prefix=n;self.horizon=h
    predictor=PrefixStatic();checked=[]
    def feasible(paths):checked.append(paths.copy());return np.zeros(len(paths))
    def prior(routes,tip,pose,goal):
        return [(path,path,np.full((20,2),.005)) for path in routes[:3]]
    planner=MPPI(predictor,Pose(np.array([0.,.012]),0.),31,feasible,samples=24,iterations=2,horizon=20,
                 precision=True,geometry=geometry,control_profile='adaptive-v2',gaussian_prior=prior)
    path,_,info=planner.plan(np.array([0.,-.108,.755]),cloud,pose)
    assert info['observed_coverage']>=.82 and info['execution_commands']==3 and predictor.prefix==3
    assert any(x['prior_candidates']==3 for x in info['refinements'])
    assert any(x['servo_candidates']>0 for x in info['refinements'])
    for paths in checked:
        assert paths.shape==(24,21,3)
        assert np.linalg.norm(np.diff(paths,axis=1),axis=-1).max()<=.020001
        near=(np.minimum(paths[:,:-1,2],paths[:,1:,2])<.775)&(np.minimum(geometry.distance(pose.local(paths[:,:-1,:2])),geometry.distance(pose.local(paths[:,1:,:2])))<.025)
        assert np.linalg.norm(np.diff(paths,axis=1),axis=-1)[near].max()<=planner.fine_step+1e-6
    moments={}
    for yaw in (2.4,-2.4):
        planner.goal=Pose(np.zeros(2),yaw);planner.fine=False;planner.execution_commands=6
        proposals=torque_proposals(planner,np.array([0.,-.13,.755]),pose)
        assert 2<=len(proposals)<=4
        assert all(np.sign(yaw)*x['moment']>.025 for x in proposals)
        assert len({(x['edge'],x['fraction']) for x in proposals})==len(proposals)
        moments[str(yaw)]=[x['moment'] for x in proposals]
    oracle=PhysicsOracle();oracle.configure_prefix(3,20);assert oracle.settle_after==(3,20)
    oracle.configure_prefix(6,20);assert oracle.settle_after==(6,20)
    json.dumps(info)
    result={'passed':True,'old_profiles_exact_path_and_cost_cases':6,'prefix_scoring_and_execution_aligned':True,
            'dynamic_commands':{'below82percent':6,'atleast82percent':3},'shared_prior_and_servo_slots_preserved':True,
            'torque_sign_and_diversity':moments,'command_caps_passed':True,'contract':c.json()}
    (root/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
