"""Strict restoration and batched inference of the released PointWorld model."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def derivatives(points):
    velocity = torch.empty_like(points)
    velocity[:,0] = points[:,1] - points[:,0]
    velocity[:,-1] = points[:,-1] - points[:,-2]
    velocity[:,1:-1] = (points[:,2:] - points[:,:-2]) / 2
    acceleration = torch.empty_like(points)
    acceleration[:,0] = velocity[:,1] - velocity[:,0]
    acceleration[:,-1] = velocity[:,-1] - velocity[:,-2]
    acceleration[:,1:-1] = (velocity[:,2:] - velocity[:,:-2]) / 2
    return velocity, acceleration


class PointWorldDynamics:
    def __init__(self, source, checkpoint, output, batch_size=4):
        source = Path(source).resolve()
        sys.path.insert(0,str(source))
        from arguments import parse_args
        from pointworld.checkpoint_contract import read_checkpoint_contract, apply_model_contract_to_args
        from scene_featurizer import SceneEncoder2D
        from pointworld.base import BaseModel

        self.device = torch.device('cuda')
        self.batch_size = batch_size
        self.evaluations = 0
        self.forward_calls = 0
        self.inference_seconds = 0.
        loaded = torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        contract, data_contract = read_checkpoint_contract(loaded,context='RoboTwin evaluation')
        args = parse_args(skip_command_line=True)
        apply_model_contract_to_args(args,contract,context='RoboTwin evaluation')
        args.domains = list(data_contract['domains'])
        args.device = 'cuda'
        args.distributed = False
        args.disable_compile = True
        args.norm_stats_path = str(source / ('stats/droid_behavior' if len(args.domains)>1 else 'stats/droid'))
        state = loaded['model']
        info = dict(scene_features_dim=int(state['scene_feature_encoder.scene_raw_feat_proj.weight'].shape[1]),
                    robot_features_dim=int(state['robot_proj.fc1.weight'].shape[1]))
        # The official checkpoint already contains the entire frozen DINOv3.
        # Construct its exact architecture without a redundant external weight download,
        # then restore every parameter and buffer through strict=True below.
        sys.path.insert(0,str(source/'third_party/dinov3'))
        from dinov3.hub import backbones as dinov3_backbones
        SceneEncoder2D._resolve_dinov3_weights = lambda *_: None
        SceneEncoder2D._load_dinov3_model = lambda encoder,config,name: getattr(dinov3_backbones,name)(pretrained=False)
        self.model = BaseModel(args,info).to(self.device)
        status = self.model.load_state_dict(state,strict=True)
        self.model.eval()
        self.domain = 'droid'
        self.model._current_domain_indices = torch.tensor([self.model._domain_to_index[self.domain]],device=self.device)
        self.gripper_dims = 2 if info['robot_features_dim'] == 17 else 1
        self.info = dict(checkpoint=str(checkpoint),model_contract=contract,training_domains=args.domains,
                         feature_dimensions=info,missing_keys=list(status.missing_keys),
                         unexpected_keys=list(status.unexpected_keys),strict_load=True,
                         torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                         parameters=sum(p.numel() for p in self.model.parameters()))
        Path(output).mkdir(parents=True,exist_ok=True)
        (Path(output)/'model-load.json').write_text(json.dumps(self.info,indent=2))
        del state,loaded
        torch.set_float32_matmul_precision('high')
        print('POINTWORLD STRICT CHECKPOINT LOAD PASS',json.dumps(self.info),flush=True)

    def tensor(self,value,dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(value),device=self.device,dtype=dtype)

    @torch.inference_mode()
    def observe(self,scene,robot_points,robot_normals,base_matrix):
        self.base_rotation = self.tensor(base_matrix[:3,:3])
        self.base_translation = self.tensor(base_matrix[:3,3])
        scene_points = (self.tensor(scene['points'])-self.base_translation) @ self.base_rotation
        self.robot0 = (self.tensor(robot_points)-self.base_translation) @ self.base_rotation
        self.robot_normals = self.tensor(robot_normals) @ self.base_rotation
        self.shift = torch.cat([scene_points,self.robot0]).mean(0)
        self.scene0 = scene_points - self.shift
        self.robot0 -= self.shift
        self.scene_colors = self.tensor(scene['colors'])
        self.scene_normals = self.tensor(scene['normals']) @ self.base_rotation
        self.object_mask = self.tensor(scene['object_mask'],torch.bool)
        model_to_world = self.tensor(np.eye(4))
        model_to_world[:3,:3] = self.base_rotation
        model_to_world[:3,3] = self.base_translation + self.base_rotation @ self.shift
        extrinsic = self.tensor(scene['extrinsic']) @ model_to_world
        camera = {'cam0':dict(rgb=self.tensor(scene['rgb'],torch.uint8)[None],
                              depth=self.tensor(scene['depth'])[None],
                              intrinsic=self.tensor(scene['intrinsic'])[None],extrinsic=extrinsic[None])}
        self.model._current_domain_indices = torch.tensor([self.model._domain_to_index[self.domain]],device=self.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            self.backbone_features = self.model.scene_feature_encoder.scene_encoder(
                self.scene0[None],torch.ones((1,len(self.scene0)),device=self.device,dtype=torch.bool),camera).float()

    @torch.inference_mode()
    def predict(self,tip_paths,tip_now):
        started = time.monotonic()
        paths = self.tensor(tip_paths)
        tip = self.tensor(tip_now)
        predictions = []
        for start in range(0,len(paths),self.batch_size):
            path = paths[start:start+self.batch_size]
            b,t = path.shape[:2]
            delta = (path-tip) @ self.base_rotation
            robot = self.robot0[None,None] + delta[:,:,None]
            n = len(self.scene0)
            r = len(self.robot0)
            # The released scene features include distances to robot at all 11
            # time indices; these must be recomputed for every candidate.
            distances = torch.cdist(self.scene0[None,None].expand(b,t,-1,-1),robot).amin(-1).transpose(1,2)
            opens = torch.zeros((b,t,self.gripper_dims),device=self.device)
            raw_scene = torch.cat([self.scene0[None].expand(b,-1,-1),self.scene_colors[None].expand(b,-1,-1),
                                   self.scene_normals[None].expand(b,-1,-1),
                                   opens.reshape(b,1,-1).expand(-1,n,-1),distances],dim=-1)
            velocity,acceleration = derivatives(robot)
            magenta = robot.new_tensor([1.,0.,1.]).view(1,1,1,3).expand(b,t,r,3)
            features = torch.cat([robot,magenta,self.robot_normals[None,None].expand(b,t,-1,-1),
                                  opens[:,:,None].expand(-1,-1,r,-1),velocity,acceleration],dim=-1)
            data = dict(scene_flows=self.scene0[None,None].expand(b,1,-1,-1),
                        scene_features=raw_scene[:,None],scene_exists=torch.ones((b,1,n),device=self.device,dtype=torch.bool),
                        robot_flows=robot,robot_features=features,
                        robot_exists=torch.ones((b,t,r),device=self.device,dtype=torch.bool),__domain__=[self.domain]*b)
            self.model._current_domain_indices = torch.full((b,),self.model._domain_to_index[self.domain],device=self.device,dtype=torch.long)
            encoder = self.model.scene_feature_encoder
            scene_features = torch.cat([encoder.scene_encoder_norm(self.backbone_features.expand(b,-1,-1)),
                                        encoder.scene_raw_norm(encoder.scene_raw_feat_proj(self.model.normalize_scene_features(raw_scene)))],dim=-1)
            encoded = encoder.scene_proj(scene_features)
            output = self.model(data,training=False,encoded_scene_feat0=encoded)
            predicted = output['scene_flows'][:,:,self.object_mask].float()
            world = (predicted + self.shift) @ self.base_rotation.T + self.base_translation
            if not torch.isfinite(world).all():
                raise RuntimeError('PointWorld returned nonfinite scene predictions')
            predictions.append(world)
            self.forward_calls += 1
        result = torch.cat(predictions).cpu().numpy()
        self.evaluations += len(paths)
        self.inference_seconds += time.monotonic()-started
        return result
