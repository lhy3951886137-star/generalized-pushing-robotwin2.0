"""Verify all collection labels, holdout membership and accepted interaction modes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from pointworld_robotwin_train.shapes import HELD_OUT


def audit(root):
    shapes, splits, counts, modes, views = (Counter() for _ in range(5))
    max_residual = 0.
    maximum_bypass = 0.
    total_points = 0
    for path in sorted(root.glob('clip-*.npz')):
        with np.load(path,allow_pickle=False) as ex:
            points, labels, poses, flow = (ex[k] for k in ['points','labels','rigid_world_from_local','point_flow'])
            kind,split = str(ex['kind']),str(ex['split'])
            num_objects = poses.shape[1]
            num_views = len(ex['view_rgb'])
            assert poses.shape==(11,num_objects,4,4) and flow.shape==(11,len(points),3)
            assert ex['robot'].shape[0]==11 and num_views in (2,3)
            assert np.isfinite(flow).all() and np.all(flow[0]==0) and np.all(flow[:,labels<0]==0)
            # Reconstruct via homogeneous rigid transforms, including rotations.
            for actor in range(num_objects):
                q = points[labels==actor].astype(np.float64)
                assert len(q)>=12
                homogeneous = np.column_stack([q,np.ones(len(q))])
                transforms = poses[:,actor] @ np.linalg.inv(poses[0,actor].astype(np.float64))
                expected = (homogeneous @ transforms.transpose(0,2,1))[...,:3]-q
                residual = float(np.max(np.abs(expected-flow[:,labels==actor])))
                max_residual = max(max_residual,residual)
                assert residual<1e-6,(path,residual)
            contacts = ex['contacts']
            if kind=='chain':
                assert contacts[:,0,1].any() and not contacts[:,1,-1].any()
            if kind=='bypass':
                assert not contacts[:,:,-1].any()
                maximum_bypass = max(maximum_bypass,float(np.linalg.norm(flow,axis=-1).max()))
            keys = [str(s) for s in ex['shape_ids']]
            assert all((shape in HELD_OUT)==(split=='unseen') for shape in keys)
            shapes.update(keys); splits[split]+=1; modes[kind]+=1; counts[num_objects]+=1; views[num_views]+=1
            total_points+=len(points)
    return dict(dataset=root.name,clips=sum(splits.values()),shapes=dict(shapes),splits=dict(splits),modes=dict(modes),
                object_counts=dict(counts),view_counts=dict(views),points=total_points,max_se3_residual_m=max_residual,
                max_bypass_displacement_m=maximum_bypass)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datasets',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    result = [audit(root) for root in args.datasets]
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
