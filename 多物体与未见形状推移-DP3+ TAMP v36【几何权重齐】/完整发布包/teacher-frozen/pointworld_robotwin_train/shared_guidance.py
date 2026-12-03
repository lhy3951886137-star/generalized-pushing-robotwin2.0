"""Frozen shared observation features and persistent contact priors for MPPI."""
import hashlib

import numpy as np
import torch

from pointworld_robotwin_train.affordance import PolicyGuidance, local_features
from pointworld_robotwin_train.shared_encoder import observation_features
from pointworld_robotwin_train.shared_heads import SharedHeads
from pointworld_robotwin_v2.geometry import rotation, wrap


class SharedGuidance(PolicyGuidance):
    def __init__(self,checkpoint,geometry,dynamics,delta,sticky=True,value_scale=.75,uncertainty=.5,goal_anchor=False):
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        contract = saved['contract']
        self.encoder_delta_sha=contract['encoder_delta_sha256']
        digest = hashlib.sha256()
        with delta.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):
                digest.update(block)
        if digest.hexdigest()!=contract['encoder_delta_sha256']:
            raise ValueError('Shared head was trained with a different 4A encoder')
        self.model = SharedHeads(contract['feature_dim'],contract['critics']).eval()
        self.model.load_state_dict(saved['model'])
        self.model.requires_grad_(False)
        self.geometry,self.dynamics = geometry,dynamics
        self.dynamics.model.requires_grad_(False)
        self.sticky,self.value_scale,self.uncertainty = sticky,value_scale,uncertainty
        self.goal_anchor=goal_anchor
        self.cloud=self.robot=self.observed_pose=None
        self.stationary=True
        self.samples=geometry.samples[np.linspace(0,len(geometry.samples)-1,128,dtype=int)]
        self.anchor=None
        self.stalled=0
        self.last_progress=None

    def observe(self,cloud,robot,pose):
        super().observe(cloud,robot,pose)
        order=np.lexsort((cloud[:,1],cloud[:,0]))
        self.relative_indices=order[np.linspace(0,len(order)-1,160,dtype=int)]
        all_indices=np.flatnonzero(self.dynamics.object_mask.cpu().numpy())
        if len(all_indices)!=len(cloud):
            raise ValueError('Shared features lost observed point correspondence')
        self.features=observation_features(self.dynamics)[all_indices[self.relative_indices]].cpu()
        if not np.allclose(cloud[self.relative_indices,:3],self.cloud[:,:3]):
            raise ValueError('Shared policy feature-to-surface correspondence differs')

    @torch.inference_mode()
    def estimate(self,cloud,tip,pose,goal):
        fields=local_features(cloud,goal.world(self.samples),tip,pose,goal)
        action,values=self.model(self.features[None],*(torch.from_numpy(item[None]) for item in fields))
        cost=values.mean(-1)+self.uncertainty*values.std(-1,unbiased=False)
        return action[0].numpy(),float(cost[0])

    @torch.inference_mode()
    def terminal_value(self,cloud,tip,pose,goal):
        selected=np.asarray(cloud)[self.relative_indices]
        normals=self.cloud[:,3:].copy()
        normals[:,:2]=normals[:,:2]@rotation(float(wrap(pose.yaw-self.observed_pose.yaw))).T
        surface=np.column_stack([selected,normals])
        _,value=self.estimate(surface,tip,pose,goal)
        if self.goal_anchor:
            coverage=float(self.geometry.contains(pose.local(goal.world(self.samples))).mean())
            if coverage>=.9 and float(np.abs(selected[:,2]-self.cloud[:,2]).mean())<.01:
                return 0.
            reference=surface.copy()
            reference[:,:2]=goal.world(pose.local(reference[:,:2]))
            reference[:,3:5]=reference[:,3:5]@rotation(float(wrap(goal.yaw-pose.yaw))).T
            _,at_goal=self.estimate(reference,tip,goal,goal)
            value=max(0.,value-at_goal)
        return self.value_scale*value

    def surface_routes(self,output,tip,pose):
        candidates=super().surface_routes(output,tip,pose)
        if not self.sticky or self.anchor is None or self.stalled>=2 or not candidates:
            return candidates
        local=pose.local(self.cloud[:,:2])
        same=[item for item in candidates if np.linalg.norm(local[item[1]]-self.anchor)<.025]
        if not same:
            # Recover a currently observed anchor if the top-five logits changed.
            match=int(np.linalg.norm(local-self.anchor,axis=1).argmin())
            if np.linalg.norm(local[match]-self.anchor)<.025:
                biased=output.copy()
                biased[match,0]=output[:,0].max()+1.
                expanded=super().surface_routes(biased,tip,pose)
                same=[item for item in expanded if np.linalg.norm(local[item[1]]-self.anchor)<.025]
        if not same:
            return candidates
        goal=self.current_goal
        reference=min(self.terminal_value(self.dynamics.object_world.cpu().numpy(),item[0][-1],pose,goal)
                      for item in same)
        # Compare pre-push end-effector positioning at the same observed object
        # state. PointWorld still scores actual object motion in MPPI itself.
        better=[item for item in candidates if self.terminal_value(
            self.dynamics.object_world.cpu().numpy(),item[0][-1],pose,goal)<reference-.15]
        return (better+same) if better else same

    def gaussian_routes(self,routes,tip,pose,goal):
        coverage=float(self.geometry.contains(pose.local(goal.world(self.samples))).mean())
        progress=5*np.linalg.norm(pose.xy-goal.xy)+.28*abs(float(wrap(pose.yaw-goal.yaw)))+.7*(1-coverage)
        if self.last_progress is not None:
            self.stalled=self.stalled+1 if self.last_progress-progress<.005 else 0
        self.last_progress=float(progress)
        self.current_goal=goal
        return super().gaussian_routes(routes,tip,pose,goal)

    def selected(self,path,pose,info):
        movements=np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)
        local=pose.local(path[1:,:2])
        contact=np.flatnonzero((path[1:,2]<.775)&(movements>.001)&
                                (np.abs(self.geometry.distance(local))<.020))
        if len(contact):
            self.anchor=local[contact[0]].copy()
        info.update(sticky_anchor=None if self.anchor is None else self.anchor.tolist(),
                    sticky_stall_count=self.stalled,shared_feature_dim=self.features.shape[-1],
                    shared_value_scale=self.value_scale,shared_uncertainty_weight=self.uncertainty)
