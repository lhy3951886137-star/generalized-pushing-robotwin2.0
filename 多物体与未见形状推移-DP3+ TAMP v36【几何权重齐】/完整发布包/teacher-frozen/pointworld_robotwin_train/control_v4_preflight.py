import argparse,importlib.util,json
from pathlib import Path
import numpy as np
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.control_contract import contract
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    spec=importlib.util.spec_from_file_location('before_control_v4',r/'code-before/mppi.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    geometry=Geometry('T');pose=Pose(np.zeros(2),0.)
    cloud=np.column_stack([geometry.samples[::7],np.full(len(geometry.samples[::7]),.77)])
    class Static:
        def predict(self,paths,current):return np.broadcast_to(cloud,(len(paths),21,*cloud.shape)).copy()
    for profile in ('legacy','expanded-v1','adaptive-v2'):
        for target in ([0.,.12],[0.,.012]):
            kw=dict(samples=24,iterations=2,horizon=20,precision=True,geometry=geometry,control_profile=profile)
            x=old.MPPI(Static(),Pose(np.array(target),0.),71,lambda p:np.zeros(len(p)),**kw)
            y=MPPI(Static(),Pose(np.array(target),0.),71,lambda p:np.zeros(len(p)),**kw)
            pa,_,ia=x.plan(np.array([0.,-.108,.755]),cloud,pose);pb,_,ib=y.plan(np.array([0.,-.108,.755]),cloud,pose)
            np.testing.assert_array_equal(pa,pb);assert ia['selected_cost']==ib['selected_cost']
    checked=[]
    def feasible(paths):checked.append(paths.copy());return np.zeros(len(paths))
    class FixedRoute(MPPI):
        def contact_routes(self,current,pose):
            route=self.route(current,[[0.,-.135,.755],[0.,-.107,.755],[0.,-.085,.755]])
            self.expected=route[-1].copy();return [route]
    planner=FixedRoute(Static(),Pose(np.array([0.,.004]),0.),71,feasible,samples=24,iterations=1,horizon=20,
                      precision=True,geometry=geometry,control_profile='adaptive-v4','adaptive-v5','adaptive-v6')
    planner.plan(np.array([0.,-.145,.755]),cloud,pose)
    np.testing.assert_allclose(checked[-1][2,-1],planner.expected,atol=1e-7)
    for paths in checked:
        delta=np.linalg.norm(np.diff(paths,axis=1),axis=-1)
        assert delta.max()<=.020001
        mask=(np.minimum(paths[:,:-1,2],paths[:,1:,2])<.775)&(np.minimum(geometry.distance(pose.local(paths[:,:-1,:2])),geometry.distance(pose.local(paths[:,1:,:2])))<.025)
        assert delta[mask].max()<=planner.fine_step+1e-6
    planner.execution_commands=3;planner.fine=True
    paths=np.repeat(np.array([[[0.,-.108,.755]]]),21,axis=1);pred=np.broadcast_to(cloud,(1,21,*cloud.shape)).copy()
    _,records=planner.costs(pred,paths,np.diff(paths,axis=1),cloud,Pose(np.array([.012,0]),0.),np.zeros(1),pose_rollouts=np.broadcast_to(np.array([0.,.004,0.]),(1,21,3)))
    assert records[0]['predicted_coverage']==1.
    result={'passed':True,'old_profiles_exact_cases':6,'spatial_endpoint_preserved_within_horizon':True,
            'lost_endpoint_before_mm':8.,'lost_endpoint_after_mm':1000*float(np.linalg.norm(checked[-1][2,-1]-planner.expected)),
            'command_caps_passed':True,'exact_pose_scoring_passed':True,'contract':contract('adaptive-v4','adaptive-v5','adaptive-v6').json()}
    (r/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
