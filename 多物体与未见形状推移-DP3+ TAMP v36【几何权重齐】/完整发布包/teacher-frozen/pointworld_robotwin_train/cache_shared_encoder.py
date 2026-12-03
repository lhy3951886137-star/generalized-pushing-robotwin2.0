"""Build restartable policy inputs from audited teacher RGB-D with frozen 4A."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pointworld_robotwin_train.finetune import load_delta
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.shared_encoder import encode_frame
from pointworld_robotwin_train.shape_spectrum import register_shapes
from pointworld_robotwin_v2.dynamics import Dynamics


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(8*1024**2),b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--delta',type=Path,required=True)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=2)
    p.add_argument('--limit',type=int)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    assert 0<=args.shard<args.shards
    args.output.mkdir(parents=True,exist_ok=True)
    root = Path.home()/'pointworld-robotwin'
    if not args.smoke:
        audit = json.loads((args.source/'data-summary.json').read_text())
        assert audit['audit']=='passed' and audit['total']==20000
    files = sorted((args.source/'data').glob('*/success-*.npz'))
    files = files[args.shard::args.shards]
    if args.limit is not None:
        files = files[:args.limit]
    assert files
    checkpoint = root/'checkpoints/large-droid+behavior/model-best.pt'
    contract = dict(base_sha256=sha256(checkpoint),delta_sha256=sha256(args.delta),
                    source=str(args.source.resolve()),stationary_reference_frames=11,
                    frozen=True,shard=args.shard,shards=args.shards)
    contract_path = args.output/'encoder-contract.json'
    if contract_path.exists():
        assert json.loads(contract_path.read_text())==contract,'Frozen encoder contract changed'
    else:
        contract_path.write_text(json.dumps(contract,indent=2))
    register_shapes()
    torch.manual_seed(6871)
    model = Dynamics(root/'PointWorld-runtime',checkpoint,args.output,1)
    load_delta(model,args.delta)
    model.model.requires_grad_(False)
    geometries = {}
    for file in files:
        output = args.output/(file.stem+'.pt')
        if output.exists():
            continue
        with np.load(file,allow_pickle=False) as data:
            shape = str(data['shape'])
            if shape not in geometries:
                geometries[shape] = Geometry(shape)
            frames = len(data['chosen'])+1
            rows = [encode_frame(model,data,index,geometries[shape]) for index in range(frames)]
            packed = {key:torch.stack([row[key] for row in rows]) for key in rows[0]}
            packed.update({key:torch.from_numpy(np.array(data[key],copy=True)) for key in (
                'chosen','offsets','paths','commands','branch_cost','branch_overlap','branch_valid',
                'negative','body_poses','poses','executed','goal','tip')})
            packed.update(seed=int(data['seed']),shape=shape,hard=bool(data['hard']),
                          clutter=bool(data['clutter']),coverage=float(data['coverage']),
                          drift_mm=float(data['drift_mm']),source=str(file),
                          encoder_delta_sha256=contract['delta_sha256'])
        if args.smoke:
            with np.load(file,allow_pickle=False) as data:
                repeated = encode_frame(model,data,0,geometries[shape])
            torch.testing.assert_close(rows[0]['point_features'],repeated['point_features'],rtol=.01,atol=.01)
            assert not any(param.requires_grad for param in model.model.parameters())
            assert packed['point_features'].shape[:2]==(frames,160)
        temporary = output.with_suffix('.pending')
        torch.save(packed,temporary)
        temporary.replace(output)
        print('ENCODED',file.name,frames,list(packed['point_features'].shape),flush=True)
    complete = args.output/'summary.json'
    temporary = complete.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(episodes=len(files),status='complete',**contract),indent=2))
    temporary.replace(complete)


if __name__=='__main__':
    main()
