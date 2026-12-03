"""Real-data guards for supervision balance and head-only gradient isolation."""
import argparse
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch

from pointworld_robotwin_train.shared_heads import SharedHeads
from pointworld_robotwin_train.shared_transitions import episode, specialist_batch, validation_episode
from pointworld_robotwin_train.shape_spectrum import register_shapes
from pointworld_robotwin_train.train_shared_heads import loss, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    register_shapes()
    manifest=json.loads(args.manifest.read_text())
    files=[args.cache/name for name in manifest['files'] if not validation_episode(int(Path(name).stem.split('-')[-1]))]
    model=SharedHeads().cuda()
    target=copy.deepcopy(model).eval().requires_grad_(False)
    rows=specialist_batch(files,random.Random(85721),16)
    assert sum(r['supervision']=='success' for r in rows)==10
    assert sum(r['supervision']=='physical_negative' for r in rows)==6
    for row in rows:
        assert all(not x.requires_grad for x in row['current'])
    total,stats=loss(model,target,rows,'cuda',bootstrap_mask=False)
    altered=copy.deepcopy(rows)
    for row in altered:
        if row['supervision']=='physical_negative':
            row['actions']=np.full_like(row['actions'],100.)
            row['contact']=(row['contact']+73)%160
            row['action_valid']=True
    repeated,_=loss(model,target,altered,'cuda',bootstrap_mask=False)
    torch.testing.assert_close(total,repeated,rtol=0,atol=0)
    total.backward()
    assert all(p.grad is None for p in target.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(p.grad.abs().sum()>0 for p in model.action.parameters())
    assert any(p.grad.abs().sum()>0 for p in model.critics.parameters())
    assert not any('encoder' in name for name,_ in model.named_parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4)
    before={k:v.clone() for k,v in model.state_dict().items()}
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    assert any(not torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,dict(passed=True,loss=float(total.detach()),**stats,
        negative_policy_label_invariance=True,target_frozen=True,
        optimizer_contains_only_heads=True,cached_encoder_features_require_grad=False,
        teacher_source='audited single T successful episodes with actual SAPIEN physical negative branches'))
    print('SPECIALIST_SMOKE_PASSED',stats,flush=True)


if __name__=='__main__': main()
