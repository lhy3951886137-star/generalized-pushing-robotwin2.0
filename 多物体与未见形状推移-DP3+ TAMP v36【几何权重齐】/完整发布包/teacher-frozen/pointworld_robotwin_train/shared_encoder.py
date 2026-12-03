"""Frozen 4A PointWorld scene features for local policy and value heads."""
import numpy as np
import torch

from pointworld_robotwin_train.affordance import local_features
from pointworld_robotwin_v2.geometry import Pose


@torch.inference_mode()
def observation_features(dynamics):
    """Use a stationary robot reference so features depend only on observation."""
    scene = dynamics.scene0
    count = len(scene)
    opens = scene.new_zeros(11*dynamics.gripper_dims)
    distances = torch.cdist(scene,dynamics.robot0).amin(-1)[:,None].expand(-1,11)
    raw = torch.cat([scene,dynamics.scene_colors,dynamics.scene_normals,
                     opens[None].expand(count,-1),distances],dim=-1)[None]
    encoder = dynamics.model.scene_feature_encoder
    image = encoder.scene_encoder_norm(dynamics.backbone_features)
    geometry = encoder.scene_raw_norm(encoder.scene_raw_feat_proj(dynamics.model.normalize_scene_features(raw)))
    result = encoder.scene_proj(torch.cat([image,geometry],dim=-1))[0]
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite frozen PointWorld observation features')
    return result


def prepare_frame(data,index):
    points = int(data['point_count'][index])
    robots = int(data['robot_count'][index])
    xyz = data['points'][index,:points]
    mask = data['labels'][index,:points]==0
    normal = data['normals'][index,:points]
    robot = data['robot0'][index,:robots]
    robot_normal = data['robot_normals'][index,:robots]
    if mask.sum()<12 or not len(robot):
        raise ValueError('Insufficient observed target or robot surface')
    matrix = data['poses'][index,0]
    pose = Pose(matrix[:2,3],float(np.arctan2(matrix[1,0],matrix[0,0])))
    cameras = []
    for rgb,depth,k,e in zip(*(data[name][index] for name in ('view_rgb','view_depth','view_k','view_e'))):
        cameras.append(dict(rgb=rgb,depth=depth,intrinsic=k,extrinsic=np.vstack([e,[0,0,0,1]])))
    scene = dict(points=xyz,colors=data['colors'][index,:points].astype(np.float32)/255,
                 normals=normal,object_mask=mask,top_points=xyz[mask],pose=pose,cameras=cameras)
    return scene,robot,robot_normal,data['base'][index]


@torch.inference_mode()
def encode_frame(dynamics,data,index,geometry):
    scene,robot,normal,base = prepare_frame(data,index)
    dynamics.observe(scene,robot,normal,base)
    features = observation_features(dynamics)
    target = np.flatnonzero(scene['object_mask'])
    target = target[np.lexsort((scene['points'][target,1],scene['points'][target,0]))]
    selected = target[np.linspace(0,len(target)-1,160,dtype=int)]
    cloud = np.column_stack([scene['points'][selected],scene['normals'][selected]])
    goal = Pose(data['goal'][:2],float(data['goal'][2]))
    template = geometry.samples[np.linspace(0,len(geometry.samples)-1,128,dtype=int)]
    local,goal_cloud,condition = local_features(cloud,goal.world(template),data['tip'][index],scene['pose'],goal)
    return dict(point_features=features[selected].cpu(),local=torch.from_numpy(local),
                goal_cloud=torch.from_numpy(goal_cloud),condition=torch.from_numpy(condition),
                target_indices=torch.from_numpy(selected),cloud=torch.from_numpy(cloud))
