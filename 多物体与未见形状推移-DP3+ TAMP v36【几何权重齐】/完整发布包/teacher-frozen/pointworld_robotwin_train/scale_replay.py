"""Build thousands of unique original-domain PointWorld batches by episode shard."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
import torch

from pointworld_robotwin_train.official_replay import native_sample


def droid_sample(clip,key):
    from dataset_components.constants import DROID_WRIST2TCP
    from dataset_components.decoders import _dequantize_quantized_normals_array
    from transform_utils import convert_pose_mat2quat, convert_pose_quat2mat

    result = {'__key__':key}
    for name,value in clip.items():
        if name.startswith('camera_'):
            rgb = cv2.imdecode(np.asarray(value['initial_rgb'][0],np.uint8),cv2.IMREAD_COLOR)
            if rgb is None:
                raise ValueError(f'JPEG decode failed: {key}/{name}')
            result[f'{name}_initial_rgb'] = np.ascontiguousarray(rgb[:,:,::-1])
            result[f'{name}_initial_depth'] = value['initial_depth'][:].astype(np.float32)/1000
            for field in ['intrinsic','extrinsic','scene_flows','scene_colors','scene_visibility','scene_depth_valid_mask']:
                result[f'{name}_{field}'] = value[field][:]
            result[f'{name}_scene_normals'] = _dequantize_quantized_normals_array(value['scene_normals'][:],name)
        elif isinstance(value,h5py.Dataset):
            result[name] = value.asstr()[:].tolist() if name=='joint_names' else value[()]
    wrist = convert_pose_quat2mat(result['gripper_pose'])
    result['gripper_pose'] = convert_pose_mat2quat(wrist@np.linalg.inv(DROID_WRIST2TCP))
    # Match the release decode_data path before the numba point operators.
    for name,value in result.items():
        if isinstance(value,np.ndarray) and value.dtype==np.float16:
            result[name] = value.astype(np.float32)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--domain',choices=['behavior','droid'],required=True)
    p.add_argument('--sources',type=Path,nargs='+',required=True)
    p.add_argument('--urdf',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,required=True)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    args = p.parse_args()
    root = Path.home()/'pointworld-robotwin/PointWorld-runtime'
    sys.path.insert(0,str(root))
    from arguments import parse_args
    from dataset_components.cameras import sample_cameras
    from dataset_components.collate import custom_collate_fn
    from dataset_components.decoders import build_flow_sample
    from dataset_components.pipeline import apply_release_pipeline_to_sample
    from dataset_components.robot import canonicalize_gripper_keys_and_flags
    from robot_sampler import RobotSampler

    settings = parse_args(skip_command_line=True)
    settings.max_scene_points = 1350
    settings.max_robot_points = 150
    settings.deterministic_train = True
    settings.seed = 5678
    sampler = RobotSampler(str(args.urdf),gripper_only=True,device='cpu')
    args.output.mkdir(parents=True,exist_ok=True)
    domain = args.domain
    paths = sorted({file for folder in args.sources for file in folder.rglob('*') if file.suffix in {'.h5','.hdf5'}})
    if not paths:
        raise ValueError('No official HDF5 source files')
    # Round-robin across files so one long recording cannot dominate the cache.
    episodes = []
    rng = np.random.default_rng(7400+args.shard)
    for index,file in enumerate(paths):
        if index%args.shards!=args.shard:
            continue
        with h5py.File(file) as stream:
            clips = sorted(key for key,val in stream.items() if isinstance(val,h5py.Group) and ':' in key)
        if clips:
            rng.shuffle(clips); episodes.append((file,clips))
    manifest = args.output/'manifest.jsonl'
    records = []
    if manifest.exists():
        records = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    found = {r['id'] for r in records}
    keys = {'scene_flows','scene_features','scene_exists','robot_flows','robot_features','robot_exists','gt_scene_flows_relative','__domain__'}
    loader = native_sample if domain=='behavior' else droid_sample
    with manifest.open('a') as log:
        for column in range(max(map(lambda item:len(item[1]),episodes),default=0)):
            for file,clip_keys in episodes:
                if len(records)>=args.count:
                    break
                if column>=len(clip_keys):
                    continue
                clip = clip_keys[column]
                source_id = f'{domain}/{file.parent.name}/{file.name}/{clip}'
                if source_id in found:
                    continue
                try:
                    with h5py.File(file) as stream:
                        sample = loader(stream[clip],source_id)
                    sample = build_flow_sample(sample,domain,sampler,settings.max_robot_points,deterministic=True,seed=settings.seed)
                    sample = sample_cameras(sample,2,2,deterministic=True,seed=settings.seed)
                    sample = canonicalize_gripper_keys_and_flags(sample)
                    sample = apply_release_pipeline_to_sample(sample,domain,'train',settings,has_bimanual_robot=True)
                    data = custom_collate_fn([sample],settings)
                except (ValueError,RuntimeError,AssertionError,KeyError,TypeError) as exc:
                    print('SKIP',source_id,str(exc),flush=True)
                    if not records and isinstance(exc,(KeyError,TypeError)):
                        raise
                    continue
                data = {k:v for k,v in data.items() if k in keys or k.startswith('cam')}
                assert data['scene_features'].shape[-1]==42 and data['robot_features'].shape[-1]==17
                assert all(torch.isfinite(v).all() for v in data.values() if torch.is_tensor(v))
                name = 'batch-'+hashlib.sha256(source_id.encode()).hexdigest()[:24]+'.pt'
                file_out = args.output/name
                temporary = file_out.with_suffix('.tmp')
                torch.save(data,temporary); temporary.replace(file_out)
                record = dict(id=source_id,file=name,domain=domain)
                records.append(record); found.add(source_id)
                log.write(json.dumps(record)+'\n'); log.flush()
                if len(records)%50==0:
                    print('OFFICIAL_CLIPS',domain,args.shard,len(records),flush=True)
            if len(records)>=args.count:
                break
    if len(records)<args.count:
        raise RuntimeError(f'Replay shard {domain}/{args.shard}: only {len(records)} of {args.count} clips')
    print('REPLAY_CACHE_COMPLETE',domain,args.shard,len(records),flush=True)


if __name__=='__main__':
    main()
