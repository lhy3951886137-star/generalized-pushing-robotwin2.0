"""Validate on-policy replay before mixing it with the immutable expert pool."""
import argparse
import json
from pathlib import Path

import torch

from pointworld_robotwin_train.shared_transitions import validation_episode


def audit(folder,expected):
    files=sorted(folder.rglob('online-*.pt'))
    assert len(files)==expected,(len(files),expected)
    seeds=set()
    encoders=set()
    counts=dict(episodes=len(files),successes=0,failures=0,negative_branches=0,branches=0,train=0,validation=0,
                clutter=0,collision_failures=0)
    repeat_position_error=0.
    repeat_rotation_error=0.
    protected=set(range(510000,510010))|set(range(530000,530010))|set(range(511000,511010))
    for path in files:
        data=torch.load(path,map_location='cpu',weights_only=True)
        seed=data['seed']
        assert seed not in seeds and seed not in protected
        assert data['status'] in {'success','time_limit','tracking_failure','collision_failure'}
        assert bool(data['success'])==(data['status']=='success')
        bodies=data['poses'].shape[1]
        assert bool(data['clutter'])==(bodies>1)
        if bodies>1:
            assert 3<=bodies<=5
            drift=(data['poses'][:,1:,:3,3]-data['poses'][0,1:,:3,3]).norm(dim=-1).max()
            assert 1000*float(drift)<=data['drift_mm']+1e-3
        if data['success']:
            assert data['drift_mm']<=5.
        seeds.add(seed)
        encoders.add(data['encoder_delta_sha256'])
        n=len(data['chosen'])
        assert 1<=n<=20 and data['point_features'].shape==(n+1,160,256)
        assert len(data['expert_weights'])==len(data['paths'])
        assert all(torch.isfinite(value).all() for value in data.values() if torch.is_tensor(value))
        offsets=data['offsets']
        assert len(offsets)==n+1 and int(offsets[0])==0 and int(offsets[-1])==len(data['paths'])
        for lo,hi in zip(offsets[:-1],offsets[1:]):
            weights=data['expert_weights'][lo:hi]
            assert (weights>=0).all()
            assert torch.isclose(weights.sum(),weights.new_tensor(1.)) or weights.sum()==0
            assert not (weights[~data['branch_valid'][lo:hi]]>0).any()
        repeated=data['body_poses'][data['chosen']]
        actual=data['poses'][1:]
        position_error=float((repeated[:,:,:3,3]-actual[:,:,:3,3]).norm(dim=-1).max())
        rotation_error=float((repeated[:,:,:3,:3]-actual[:,:,:3,:3]).abs().max())
        # Older exports retain the independently replayed selected outcome.
        # Contact solver rounding can amplify snapshot-level floating error.
        # New exports label the selected branch with the live actual endpoint.
        assert position_error<=1e-4 and rotation_error<=1e-3,(path,position_error,rotation_error)
        repeat_position_error=max(repeat_position_error,position_error)
        repeat_rotation_error=max(repeat_rotation_error,rotation_error)
        counts['successes' if data['success'] else 'failures']+=1
        counts['negative_branches']+=int(data['negative'].sum())
        counts['branches']+=len(data['paths'])
        counts['validation' if validation_episode(seed) else 'train']+=1
        counts['clutter']+=bool(data['clutter'])
        counts['collision_failures']+=data['status']=='collision_failure'
    assert len(encoders)==1
    return dict(**counts,encoder_delta_sha256=next(iter(encoders)),audit='passed',
                maximum_selected_repeat_position_mm=1000*repeat_position_error,
                maximum_selected_repeat_rotation_element_error=repeat_rotation_error)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--expected',type=int,required=True)
    args=p.parse_args()
    result=audit(args.source,args.expected)
    temporary=args.source/'audit.tmp'
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(args.source/'audit.json')
    print('ONLINE_AUDIT',result,flush=True)
