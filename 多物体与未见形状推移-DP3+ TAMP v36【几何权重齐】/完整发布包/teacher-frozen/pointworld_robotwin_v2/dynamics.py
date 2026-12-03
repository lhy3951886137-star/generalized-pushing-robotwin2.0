"""Two-view PointWorld with corresponding-point, autoregressive 10-step chunks."""
import time
import numpy as np
import torch
from pointworld_robotwin.dynamics import PointWorldDynamics,derivatives


def swept_contact(source,previous,initial_xy,initial_yaw,top_height,robot_world,p0,p1,tip):
    """Observed rigid CAD + sampled gripper surfaces; no simulator collision API."""
    a=source[:,:2].mean(0)
    d=previous[:,:,:2].mean(1)
    u,_,vh=torch.linalg.svd((source[:,:2]-a)[None].transpose(1,2)@(previous[:,:,:2]-d[:,None]))
    r=vh.transpose(1,2)@u.transpose(1,2)
    bad=torch.linalg.det(r)<0
    if bad.any():
        vh[bad,-1]*=-1
        r=vh.transpose(1,2)@u.transpose(1,2)
    center=((initial_xy-a)[None,None]@r.transpose(1,2))[:,0]+d
    angle=initial_yaw+torch.atan2(r[:,1,0],r[:,0,0])
    c,s=angle.cos(),angle.sin()
    rot=torch.stack([c,-s,s,c],dim=-1).reshape(-1,2,2)
    samples=torch.stack([p0,(p0+p1)/2,p1],dim=1)
    gripper=robot_world[None,None]+samples[:,:,None]-tip[None,None,None]
    local_xy=(gripper[:,:,:,:2]-center[:,None,None])@rot[:,None]
    local_z=gripper[:,:,:,2]-(top_height-.015)
    distances=[]
    for half,offset in [((.09,.025,.015),(0.,.04)),((.025,.055,.015),(0.,-.04))]:
        local=torch.cat([local_xy-local_xy.new_tensor(offset),local_z[:,:,:,None]],dim=-1)
        q=local.abs()-local.new_tensor(half)
        sdf=q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0)
        distances.append(sdf.flatten(1).amin(1))
    return torch.minimum(*distances)<.006


class Dynamics(PointWorldDynamics):
    def __init__(self,*args,domain='auto',**kwargs):
        super().__init__(*args,**kwargs)
        selected=('behavior' if 'behavior' in self.model._domains else 'droid') if domain=='auto' else domain
        if selected not in self.model._domains:
            raise ValueError(f'Normalization domain {selected} is absent from this checkpoint')
        self.domain=selected
        self.info['normalization_domain']=selected

    def motion_contact(self,world,p0,p1,tip):
        return swept_contact(self.object_world,world,self.object_xy,self.object_yaw,
                             self.top_height,self.robot_world,p0,p1,tip)

    @torch.inference_mode()
    def observe(self,scene,robot_points,robot_normals,base_matrix):
        self.base_rotation=self.tensor(base_matrix[:3,:3])
        self.base_translation=self.tensor(base_matrix[:3,3])
        points=(self.tensor(scene['points'])-self.base_translation)@self.base_rotation
        self.robot0=(self.tensor(robot_points)-self.base_translation)@self.base_rotation
        self.robot_normals=self.tensor(robot_normals)@self.base_rotation
        self.shift=torch.cat([points,self.robot0]).mean(0)
        self.scene0=points-self.shift
        self.robot0-=self.shift
        self.scene_colors=self.tensor(scene['colors'])
        self.scene_normals=self.tensor(scene['normals'])@self.base_rotation
        self.object_mask=self.tensor(scene['object_mask'],torch.bool)
        self.top_height=float(np.median(scene['top_points'][:,2]))
        self.object_world=self.tensor(scene['points'])[self.object_mask]
        self.object_xy=self.tensor(scene['pose'].xy)
        self.object_yaw=float(scene['pose'].yaw)
        self.robot_world=self.tensor(robot_points)
        model_to_world=self.tensor(np.eye(4))
        model_to_world[:3,:3]=self.base_rotation
        model_to_world[:3,3]=self.base_translation+self.base_rotation@self.shift
        cameras={}
        for i,camera in enumerate(scene['cameras']):
            cameras[f'cam{i}']=dict(rgb=self.tensor(camera['rgb'],torch.uint8)[None],depth=self.tensor(camera['depth'])[None],
                                   intrinsic=self.tensor(camera['intrinsic'])[None],extrinsic=(self.tensor(camera['extrinsic'])@model_to_world)[None])
        self.model._current_domain_indices=torch.tensor([self.model._domain_to_index[self.domain]],device=self.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            self.backbone_features=self.model.scene_feature_encoder.scene_encoder(
                self.scene0[None],torch.ones((1,len(points)),device=self.device,dtype=torch.bool),cameras).float()
        self.info['observation_views']=len(cameras)
        self.info['rollout']='10-step autoregressive chunks; original image features follow point identities'

    def _chunk(self,scene0,robot,normal):
        b,t,r=robot.shape[:3]
        n=scene0.shape[1]
        distances=torch.cdist(scene0[:,None].expand(-1,t,-1,-1),robot).amin(-1).transpose(1,2)
        opens=torch.zeros((b,t,self.gripper_dims),device=self.device)
        raw=torch.cat([scene0,self.scene_colors[None].expand(b,-1,-1),normal,
                       opens.reshape(b,1,-1).expand(-1,n,-1),distances],-1)
        velocity,acceleration=derivatives(robot)
        features=torch.cat([robot,robot.new_tensor([1.,0.,1.]).view(1,1,1,3).expand(b,t,r,3),
                            self.robot_normals[None,None].expand(b,t,-1,-1),
                            opens[:,:,None].expand(-1,-1,r,-1),velocity,acceleration],-1)
        data=dict(scene_flows=scene0[:,None],scene_features=raw[:,None],
                  scene_exists=torch.ones((b,1,n),device=self.device,dtype=torch.bool),robot_flows=robot,
                  robot_features=features,robot_exists=torch.ones((b,t,r),device=self.device,dtype=torch.bool),
                  __domain__=[self.domain]*b)
        self.model._current_domain_indices=torch.full((b,),self.model._domain_to_index[self.domain],device=self.device,dtype=torch.long)
        encoder=self.model.scene_feature_encoder
        encoded=encoder.scene_proj(torch.cat([encoder.scene_encoder_norm(self.backbone_features.expand(b,-1,-1)),
                    encoder.scene_raw_norm(encoder.scene_raw_feat_proj(self.model.normalize_scene_features(raw)))],-1))
        output=self.model(data,training=False,encoded_scene_feat0=encoded)
        self.forward_calls+=1
        return output['scene_flows'].float()

    @torch.inference_mode()
    def predict(self,tip_paths,tip_now):
        started=time.monotonic()
        paths=self.tensor(tip_paths)
        tip=self.tensor(tip_now)
        if (paths.shape[1]-1)%10:
            raise ValueError('PointWorld rollout horizon must be a multiple of 10')
        predictions=[]
        for index in range(0,len(paths),self.batch_size):
            path=paths[index:index+self.batch_size]
            b=len(path)
            scene0=self.scene0[None].expand(b,-1,-1).clone()
            normal=self.scene_normals[None].expand(b,-1,-1).clone()
            pieces=[]
            for start in range(0,path.shape[1]-1,10):
                delta=(path[:,start:start+11]-tip)@self.base_rotation
                robot=self.robot0[None,None]+delta[:,:,None]
                future=self._chunk(scene0,robot,normal)
                future=future.clone()
                future[:,0]=scene0
                # A rigid block cannot start moving when the closed fingers
                # pass above it or remain far away. Prevent MPC from exploiting
                # the pretrained model's out-of-contact motion hallucinations.
                # Only observed points, robot commands and known finger size
                # enter this constraint; simulator object states are absent.
                for t in range(1,11):
                    previous=future[:,t-1,self.object_mask]
                    world=(previous+self.shift)@self.base_rotation.T+self.base_translation
                    p0,p1=path[:,start+t-1],path[:,start+t]
                    contact=self.motion_contact(world,p0,p1,tip)
                    proposed=future[:,t,self.object_mask]
                    future[:,t,self.object_mask]=torch.where(contact[:,None,None],proposed,previous)
                pieces.append(future if start==0 else future[:,1:])
                scene0=future[:,-1].clone()
                if start+10<path.shape[1]-1:
                    # Enforce the known planar rigid-body prior between chunks.
                    # R/t come only from the neural point predictions, never the
                    # simulator object pose or simulator future transitions.
                    src=self.scene0[self.object_mask]
                    dst=scene0[:,self.object_mask]
                    a=src[:,:2].mean(0)
                    d=dst[:,:,:2].mean(1)
                    u,_,vh=torch.linalg.svd((src[:,:2]-a)[None].transpose(1,2)@(dst[:,:,:2]-d[:,None]))
                    rot=vh.transpose(1,2)@u.transpose(1,2)
                    bad=torch.linalg.det(rot)<0
                    if bad.any():
                        vh[bad,-1]*=-1
                        rot=vh.transpose(1,2)@u.transpose(1,2)
                    projected=(src[:,:2]-a)[None]@rot.transpose(1,2)+d[:,None]
                    scene0[:,self.object_mask,:2]=projected
                    scene0[:,self.object_mask,2]=src[None,:,2]
                    normal[:,self.object_mask,:2]=self.scene_normals[self.object_mask,:2][None]@rot.transpose(1,2)
            future=torch.cat(pieces,dim=1)[:,:,self.object_mask]
            world=(future+self.shift)@self.base_rotation.T+self.base_translation
            if not torch.isfinite(world).all():
                raise RuntimeError('Nonfinite PointWorld autoregressive prediction')
            predictions.append(world.cpu().numpy())
        self.evaluations+=len(paths)
        self.inference_seconds+=time.monotonic()-started
        self.info['contact_prior']='T motion held fixed unless swept observed gripper surface is within 6 mm of the RGB-D fitted rigid T boxes'
        return np.concatenate(predictions)
