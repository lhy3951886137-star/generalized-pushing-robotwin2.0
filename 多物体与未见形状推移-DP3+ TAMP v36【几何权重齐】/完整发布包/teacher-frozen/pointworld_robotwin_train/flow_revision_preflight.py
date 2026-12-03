"""CPU checks for weighted training and matched policy-only vs ranked inference."""
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from pointworld_robotwin_train.pointcloud_flow import PointCloudFlow,FlowConfig
from pointworld_robotwin_train.flow_selection import modal_medoid
from pointworld_robotwin_train.flow_guidance import FlowRanker
from pointworld_robotwin_train.train_pointcloud_flow import ResidentEpisodes,validate,action_diagnostics
from pointworld_robotwin_v2.mppi import MPPI
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.flow_paired_evaluation import summarize
from pointworld_robotwin_train.aligned_pilot_gate import require_pilot


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(7)
    model=PointCloudFlow(FlowConfig(width=32,layers=1,heads=4,integration_steps=16))
    points=torch.randn(2,8,3);goals=torch.randn(2,8,3);tip=torch.zeros(2,3)
    masks=torch.ones(2,8,dtype=torch.bool);targets=torch.randn(2,6,3)
    valid=torch.tensor([[True]*6,[True]*3+[False]*3]);noise=torch.randn_like(targets);times=torch.tensor([.2,.7])
    inputs=dict(points=points,point_mask=masks,goal_points=goals,goal_mask=masks,tip=tip,targets=targets,action_mask=valid)
    each=[]
    for i in range(2):
        each.append(model.loss(**{k:v[i:i+1] for k,v in inputs.items()},noise=noise[i:i+1],time=times[i:i+1]))
    weighted=model.loss(**inputs,noise=noise,time=times,sample_weight=torch.tensor([1.,2.]))
    torch.testing.assert_close(weighted,(each[0]+2*each[1])/3)
    changed=targets.clone();changed[~valid]=10000
    torch.testing.assert_close(weighted,model.loss(**dict(inputs,targets=changed),noise=noise,time=times,sample_weight=torch.tensor([1.,2.])))
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'episode.npz'
        np.savez(path,points=np.ones((10,8,3),np.float32),point_mask=np.ones((10,8),bool),
            tips=np.zeros((10,3),np.float32),commands=np.zeros((9,3),np.float32),goal_points=np.ones((8,3),np.float32),
            prefix_end=np.array([False]*5+[True]+[False]*2+[True]),prefix_observed_coverage=np.array([.2,.84]))
        resident=ResidentEpisodes([path])
        assert resident.episodes[0]['decision_indices'].tolist()==[0,6]
        assert resident.precision==[(0,6)] and resident.coarse==[(0,0)]
        assert resident.batch(2,np.random.default_rng(1),'cpu',phase='precision')['sample_weight'].tolist()==[2.,2.]
        assert resident.batch(2,np.random.default_rng(1),'cpu',phase='coarse')['sample_weight'].tolist()==[1.,1.]
        metrics=validate(model,resident,'cpu');diagnostics=action_diagnostics(model,resident,'cpu')
        assert all(np.isfinite(v) for v in metrics.values())
        assert diagnostics['precision']['integration_steps']==16
    modes=np.zeros((24,3,3));modes[:16,:,0]=-.012;modes[16:,:,0]=.012
    selected=modal_medoid(modes,np.ones(24,bool))
    assert selected<16 and np.all(modes[selected,:,0]<0)
    geometry=Geometry('T');observed=np.column_stack([geometry.samples[::20],np.full(len(geometry.samples[::20]),.771)]).astype(np.float32)
    current=np.array([.20,.10,.76],np.float32);pose=Pose(np.zeros(2),0.)
    class Model:
        config=FlowConfig()
        def sample(self,*args,**kwargs):
            paths=np.broadcast_to(current,(24,6,3)).copy()
            paths[:16,:,0]-=np.linspace(.002,.012,6)
            paths[16:,:,0]+=np.linspace(.002,.012,6)
            return torch.tensor(paths)[None]
    class Dynamics:
        exact_pose_scores=False
        drift=0.
        def predict(self,paths,current):
            future=np.broadcast_to(observed,(len(paths),21,*observed.shape)).copy()
            future[:,:, :,2]+=self.drift
            return future
    outcomes=[]
    for mode in ('direct','ranked'):
        planner=MPPI(Dynamics(),Pose(np.array([.1,.0]),0.),0,lambda paths:np.zeros(len(paths)),
            samples=24,iterations=2,precision=True,geometry=geometry,control_profile='adaptive-v6')
        ranker=FlowRanker.__new__(FlowRanker);ranker.mode=mode;ranker.model=Model();ranker.geometry=geometry
        ranker.device=torch.device('cpu');ranker.points=observed[:8];ranker.mask=np.ones(8,bool)
        ranker.generator=torch.Generator().manual_seed(1);ranker.expected_contract=planner.control.json()
        ranker.attach(planner);path,pred,info=planner.plan(current,observed,pose)
        assert info['flow_diagnostics']['world_model_goal_sorting']==(mode=='ranked')
        assert info['flow_diagnostics']['safe_samples']==48
        assert np.all(path[7:]==path[6])
        if mode=='direct':assert path[6,0]<current[0]
        outcomes.append(info['flow_diagnostics'])
    ranker.mode='direct'
    with patch('pointworld_robotwin_train.flow_guidance.PointGoalCosts',side_effect=AssertionError('Direct must not construct a goal scorer')):
        planner.plan(current,observed,pose)
    planner.dynamics.drift=.03
    _,_,unsafe=planner.plan(current,observed,pose)
    assert unsafe['flow_diagnostics']['safe_samples']==0 and unsafe['flow_diagnostics']['safety_fallback_hold']
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        for mode,name in [('direct','evaluation-direct'),('ranked','evaluation')]:
            for i,seed in enumerate([*range(510000,510010),*range(530000,530010)]):
                trial=root/name/('first' if i<10 else 'retest')/f'T-{seed}'
                trial.mkdir(parents=True)
                (trial/'trial.json').write_text(json.dumps(dict(seed=seed,success=i<(14 if mode=='direct' else 9),status='success' if i<9 else 'budget')))
                (trial/'steps.jsonl').write_text(json.dumps(dict(plan=dict(flow_checkpoint_sha256='same-test-weight',flow_diagnostics=dict(world_model_goal_sorting=mode=='ranked'))))+'\n')
        report=summarize(root)
        assert report['passed'] and report['needs_dagger'] and not report['expansion_allowed']
        assert report['comparison_delta_direct_minus_ranked']==5
        manifest=root/'manifest.json'
        payload=dict(schema='live_command_manifest_v1',contract={},phase1_root='synthetic',teacher_validation='synthetic',
            episodes=[dict(seed=76000000+i,path=f'{76000000+i}.npz',sha256='synthetic') for i in range(2504)])
        def audited(path,contract):return dict(seed=int(path.stem),sha256='synthetic',commands=6)
        with patch('pointworld_robotwin_train.aligned_pilot_gate.require_phase1',return_value={}),patch('pointworld_robotwin_train.aligned_pilot_gate.require_teacher',return_value=({},set())),patch('pointworld_robotwin_train.aligned_pilot_gate.audit_episode',side_effect=audited):
            manifest.write_text(json.dumps(payload));split=require_pilot(manifest)
            assert len(split['validation'])==128 and len(split['train'])==2376
            assert not set(split['validation']) & set(split['train'])
            payload['episodes'].reverse();manifest.write_text(json.dumps(payload))
            assert require_pilot(manifest)['validation']==split['validation']
    result=dict(passed=True,scope='synthetic_CPU_no_formal_weights_or_success_rate',
        weighted_sample_loss_exact=True,padded_actions_do_not_affect_weighted_loss=True,
        precision_phase_from_recorded_RGBD_only=True,phase_validation_and_action_metrics=True,
        actual_medoid_never_averages_opposite_modes=True,matched48_policy_samples_per_replan=True,
        direct_uses_no_geometric_goal_sorting=True,unsafe_world_prediction_vetoed=True,
        isolated128_episode_split_order_invariant=True,paired14_gate_routes_to_dagger_not_expansion=True,inference=outcomes)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
