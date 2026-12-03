"""Save on-policy observations, physical sibling outcomes and elite distributions."""
from pathlib import Path

import numpy as np
import torch

from pointworld_robotwin_train.affordance import local_features
from pointworld_robotwin_train.counterfactual import Snapshot
from pointworld_robotwin_train.shared_encoder import observation_features
from pointworld_robotwin_train.torque_teacher import TorquePlanner
from pointworld_robotwin_train.scale_expert import state_pose


class OnlineReplay:
    def __init__(self,folder,seed,geometry,goal,delta_sha):
        self.folder=Path(folder)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.seed,self.geometry,self.goal,self.delta_sha=seed,geometry,goal,delta_sha
        self.frames=[]
        self.banks=[]
        self.actual=[]
        self.reference=None
        self.drift=0.
        self.step_drift=0.

    def observation(self,model,scene,tip,env,guidance):
        matrices=env.poses()
        if self.reference is None:
            self.reference=matrices.copy()
        if len(matrices)>1:
            self.drift=max(self.drift,float(np.linalg.norm(matrices[1:,:3,3]-self.reference[1:,:3,3],axis=1).max()))
        mask=scene['object_mask']
        world=scene['points'][mask]
        order=np.lexsort((world[:,1],world[:,0]))
        indices=order[np.linspace(0,len(order)-1,160,dtype=int)]
        full_indices=np.flatnonzero(mask)[indices]
        cloud=np.column_stack([world[indices],scene['normals'][mask][indices]])
        template=self.geometry.samples[np.linspace(0,len(self.geometry.samples)-1,128,dtype=int)]
        local,goal_cloud,condition=local_features(cloud,self.goal.world(template),tip,scene['pose'],self.goal)
        features=guidance.features if guidance is not None else observation_features(model)[full_indices].cpu()
        assert features.shape==(160,256)
        self.frames.append(dict(point_features=features.clone(),local=torch.from_numpy(local),
            goal_cloud=torch.from_numpy(goal_cloud),condition=torch.from_numpy(condition),
            target_indices=torch.from_numpy(full_indices),cloud=torch.from_numpy(cloud),
            poses=torch.from_numpy(matrices),tip=torch.from_numpy(tip.copy())))

    def counterfactuals(self,env,planner,path,limit,selected_cost):
        self.execution_env=env
        # Always retain the actually selected path at index zero. Match its
        # physical execution prefix to the next recorded observation.
        proposals=np.concatenate([path[None],planner.candidate_bank])
        scores=np.r_[selected_cost,planner.candidate_scores]
        matches=np.flatnonzero(np.max(np.abs(planner.candidate_bank-path),axis=(1,2))<1e-5)
        selected_weight=float(planner.candidate_weights[matches[0]]) if len(matches) else 0.
        probabilities=np.r_[selected_weight,planner.candidate_weights]
        _,unique=np.unique(np.round(proposals[:,:limit+1],5),axis=0,return_index=True)
        keep=np.sort(unique)
        proposals,scores,probabilities=proposals[keep],scores[keep],probabilities[keep]
        if probabilities.sum()>0:
            probabilities/=probabilities.sum()
        snapshot=Snapshot(env)
        lengths=(len(env.tracking_errors),len(env.servo_steps))
        counters={key:getattr(env,key) for key in ('ik_failures','ik_rejections','physics_frames')}
        evaluator=TorquePlanner(env,self.geometry.shape,self.goal,np.random.default_rng(self.seed),8)
        evaluator.reference=self.reference
        outcomes=[]
        try:
            for candidate in proposals:
                snapshot.restore()
                outcomes.append(evaluator.evaluate(candidate[:limit+1]))
        finally:
            snapshot.restore()
            del env.tracking_errors[lengths[0]:]
            del env.servo_steps[lengths[1]:]
            for key,value in counters.items():
                setattr(env,key,value)
        costs=np.array([item['cost'] for item in outcomes])
        valid=np.array([item['valid'] for item in outcomes])
        elite=np.zeros(len(costs),np.float32)
        if valid.any():
            best=costs[valid].min()
            # Actual sibling rollouts correct optimistic world-model elites.
            eligible=valid&(costs<=best+.15)
            elite[eligible]=np.exp(-(costs[eligible]-best)/.07)
            elite/=elite.sum()
        bank=dict(paths=torch.from_numpy(proposals.copy()),
                  requested_commands=torch.full((len(outcomes),),limit),
                  commands=torch.tensor([item['executed'] for item in outcomes]),
                  body_poses=torch.from_numpy(np.stack([item['matrices'] for item in outcomes])),
                  branch_cost=torch.from_numpy(costs),branch_valid=torch.from_numpy(valid),
                  branch_overlap=torch.tensor([item['coverage'] for item in outcomes]),
                  branch_drift=torch.tensor([item['drift'] for item in outcomes]),
                  negative=torch.from_numpy(~valid|(costs>costs.min()+.035)),
                  expert_weights=torch.from_numpy(elite),
                  mppi_scores=torch.from_numpy(scores),mppi_weights=torch.from_numpy(probabilities))
        self.banks.append(bank)
        self.step_drift=0.
        return dict(branches=len(outcomes),snapshot_error=snapshot.error,
                    physical_elite_count=int((elite>0).sum()))

    def waypoint(self,env):
        matrices=env.poses()
        if len(matrices)>1:
            self.step_drift=max(self.step_drift,float(np.linalg.norm(
                matrices[1:,:3,3]-self.reference[1:,:3,3],axis=1).max()))

    def executed(self,count,env=None):
        if env is None:
            env=self.execution_env
        self.actual.append(count)
        self.waypoint(env)
        self.drift=max(self.drift,self.step_drift)
        bank=self.banks[-1]
        actual=env.poses()
        replayed=bank['body_poses'][0].numpy()
        discrepancy=float(np.max(np.abs(actual-replayed)))
        bank['selected_replay_error']=torch.full((len(bank['paths']),),discrepancy)
        bank['body_poses'][0]=torch.from_numpy(actual)
        bank['commands'][0]=count
        bank['branch_drift'][0]=self.step_drift
        pose=state_pose(actual[0])
        evaluator=TorquePlanner(env,self.geometry.shape,self.goal,np.random.default_rng(self.seed),8)
        coverage=evaluator.coverage(pose)
        valid=(count==int(bank['requested_commands'][0]) and
               abs(float(actual[0,2,3])-.755)<=.014 and self.step_drift<=.005)
        score=float(evaluator.pose_cost(pose.xy,pose.yaw))+.30*(1-coverage)+.0015*count+30*max(0.,self.step_drift-.002)
        score+=0 if valid else 3.
        if valid and coverage>=.9 and abs(float(actual[0,2,3])-.755)<.01:
            score-=2.
        bank['branch_valid'][0]=valid
        bank['branch_cost'][0]=score
        bank['branch_overlap'][0]=coverage
        costs,valids=bank['branch_cost'],bank['branch_valid']
        bank['negative']=~valids|(costs>costs.min()+.035)
        weights=torch.zeros_like(bank['expert_weights'])
        if valids.any():
            best=costs[valids].min()
            eligible=valids&(costs<=best+.15)
            weights[eligible]=torch.exp(-(costs[eligible]-best)/.07).float()
            weights/=weights.sum()
        bank['expert_weights']=weights

    def save(self,row):
        if not self.banks:
            return
        assert len(self.frames)==len(self.banks)+1
        arrays={key:torch.stack([frame[key] for frame in self.frames]) for key in self.frames[0]}
        arrays.update({key:torch.cat([bank[key] for bank in self.banks]) for key in self.banks[0]})
        offsets=np.r_[0,np.cumsum([len(bank['paths']) for bank in self.banks])]
        clutter=len(self.reference)>1
        success=bool(row['success']) and self.drift<=.005
        status='collision_failure' if row['success'] and not success else row['status']
        arrays.update(offsets=torch.from_numpy(offsets),chosen=torch.from_numpy(offsets[:-1]),
             executed=torch.tensor(self.actual),goal=torch.tensor(np.r_[self.goal.xy,self.goal.yaw]),
             seed=self.seed,shape=self.geometry.shape,success=success,status=status,
             hard=False,clutter=clutter,coverage=row.get('coverage',0.),drift_mm=1000*self.drift,
             source='on_policy_shared_mppi',encoder_delta_sha256=self.delta_sha)
        output=self.folder/f'online-{self.seed}.pt'
        pending=output.with_suffix('.pending')
        torch.save(arrays,pending)
        pending.replace(output)
