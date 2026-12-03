"""Convert the official BEHAVIOR HDF5 clips with the release data pipeline."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F


def native_sample(clip,key):
    from dataset_components.constants import B1K_GRIPPER_TRANSFORM
    from dataset_components.decoders import _dequantize_quantized_normals_dict
    from transform_utils import convert_pose_mat2quat, convert_pose_quat2mat

    result = {'__key__':key}
    for name,val in clip.attrs.items():
        result[f'__{name}__'] = val
    for name,value in clip.items():
        if name.startswith('camera_'):
            for field in ['intrinsic','extrinsic']:
                result[f'{name}_{field}'] = value[field][:]
            encoded = np.asarray(value['initial_rgb'][0],dtype=np.uint8)
            rgb = cv2.imdecode(encoded,cv2.IMREAD_COLOR)
            if rgb is None:
                raise ValueError(f'Unable to decode {key}/{name}')
            result[f'{name}_initial_rgb'] = np.ascontiguousarray(rgb[:,:,::-1])
            depth = value['initial_depth'][:].astype(np.float32)
            result[f'{name}_initial_depth'] = depth/1000.
            for field in ['local_scene_points','local_scene_colors','local_scene_normals','scene_mesh_trajectories']:
                content = {m:val[:] for m,val in value[field].items()}
                if field.endswith('normals'):
                    content = _dequantize_quantized_normals_dict(content,field)
                result[f'{name}_{field}'] = content
        elif name=='joint_names':
            result[name] = value.asstr()[:].tolist()
        elif isinstance(value,h5py.Dataset):
            result[name] = value[:]
            if name.endswith('gripper_pose'):
                result[name] = convert_pose_mat2quat(convert_pose_quat2mat(result[name])@B1K_GRIPPER_TRANSFORM)
    return result


def replay_loss(model,path):
    data = torch.load(path,map_location=model.device,weights_only=True)
    model.model._current_domain_indices = torch.tensor(
        [model.model._domain_to_index[domain] for domain in data['__domain__']],device=model.device)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        encoded = model.model.encode_scene_features(data)
    # The fused PTv3 head expects normal-precision feature buffers.
    prediction = model.model(data,training=False,encoded_scene_feat0=encoded.float())['scene_relative'][:,1:]
    exact = data['gt_scene_flows_relative'][:,1:]
    movement = exact.norm(dim=-1)
    weight = .15+torch.sigmoid((movement-.003)/.002)
    weight *= data['scene_exists'][:,1:]
    point_loss = F.huber_loss(prediction*1000.,exact*1000.,delta=3.,reduction='none').mean(-1)
    return (weight*point_loss).sum()/weight.sum().clamp_min(.001)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=120)
    p.add_argument('--urdf',type=Path)
    args = p.parse_args()
    project = Path.home()/'pointworld-robotwin/PointWorld-runtime'
    sys.path.insert(0,str(project))
    from arguments import parse_args
    from dataset_components.cameras import sample_cameras
    from dataset_components.collate import custom_collate_fn
    from dataset_components.decoders import build_flow_sample
    from dataset_components.pipeline import apply_release_pipeline_to_sample
    from dataset_components.robot import canonicalize_gripper_keys_and_flags
    from robot_sampler import RobotSampler
    from utils import resolve_robot_urdf

    config = parse_args(skip_command_line=True)
    config.max_scene_points = 1400
    config.max_robot_points = 160
    config.deterministic_train = True
    config.seed = 294
    urdf = args.urdf or project/resolve_robot_urdf('behavior')
    sampler = RobotSampler(urdf_path=str(urdf),gripper_only=True,device='cpu')
    args.output.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(294)
    paths = sorted(args.h5_root.glob('*.hdf5'))
    rng.shuffle(paths)
    records = []
    keep = {'scene_flows','scene_features','scene_exists','robot_flows','robot_features','robot_exists',
            'gt_scene_flows_relative','__domain__'}
    for file in paths:
        with h5py.File(file) as source:
            key = sorted(source.keys())[int(rng.integers(len(source)))]
            try:
                sample = native_sample(source[key],f'{file.stem}/{key}')
                sample = build_flow_sample(sample,'behavior',sampler,config.max_robot_points,deterministic=True,seed=294)
                sample = sample_cameras(sample,2,2,deterministic=True,seed=294)
                sample = canonicalize_gripper_keys_and_flags(sample)
                sample = apply_release_pipeline_to_sample(sample,'behavior','train',config,has_bimanual_robot=True)
                batch = custom_collate_fn([sample],config)
            except (ValueError,RuntimeError,AssertionError,KeyError,TypeError) as exc:
                print('SKIP',file.name,key,type(exc).__name__,str(exc),flush=True)
                if not records and len(paths)>0 and isinstance(exc,(KeyError,TypeError)):
                    raise
                continue
        data = {k:v for k,v in batch.items() if k in keep or k.startswith('cam')}
        assert data['scene_features'].shape[-1]==42 and data['robot_features'].shape[-1]==17
        assert all(torch.isfinite(v).all() for v in data.values() if torch.is_tensor(v))
        output = args.output/f'batch-{len(records):04d}.pt'
        torch.save(data,output.with_suffix('.tmp'))
        output.with_suffix('.tmp').replace(output)
        records.append(dict(file=output.name,episode=file.name,clip=key))
        if len(records)%10==0:
            print('REPLAY_CACHE',len(records),args.count,flush=True)
        if len(records)>=args.count:
            break
    if len(records)<args.count:
        raise RuntimeError(f'Only {len(records)} valid replay samples out of {args.count} requested')
    (args.output/'manifest.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    main()
