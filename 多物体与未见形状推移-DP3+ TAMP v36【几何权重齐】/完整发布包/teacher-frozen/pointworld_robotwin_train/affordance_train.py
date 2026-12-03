"""Distill surface-indexed push actions and remaining steps from expert episodes."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from pointworld_robotwin_train.affordance import SurfacePolicy, action_sigma, local_features
from pointworld_robotwin_v2.geometry import Pose, rotation


@lru_cache(maxsize=64)
def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def item(file,rng):
    data = load(file)
    step = rng.randrange(len(data['cloud']))
    cloud,goal_cloud,tip = (data[key][step] for key in ['cloud','goal_cloud','tip'])
    current = data['current_pose'][step]
    goal_pose = data['goal_pose'][step]
    pose,goal = Pose(current[:2],float(current[2])),Pose(goal_pose[:2],float(goal_pose[2]))
    feature,goal_feature,condition = local_features(cloud,goal_cloud,tip,pose,goal)
    contact = data['contact'][step]
    selected = int(np.linalg.norm(feature[:,:2]-contact[:2],axis=1).argmin())
    paths = data['path'][step]
    moving = np.linalg.norm(np.diff(paths[:,:2],axis=0),axis=1)
    first = np.flatnonzero((moving>.001)&(paths[1:,2]<.775)&
                           (np.linalg.norm(pose.local(paths[1:,:2])/.1-contact[:2],axis=1)<.04))
    valid = bool(data['success'] and data['contact_valid'][step] and len(first))
    offset = int(first[0]) if len(first) else 0
    push = paths[np.minimum(np.arange(offset,offset+11),len(paths)-1)]
    commands = np.diff(push[:,:2],axis=0)@rotation(pose.yaw)/.10
    remaining = (len(data['cloud'])-step)/float(data['budget']) if data['success'] else 1.
    return (feature,goal_feature,condition,selected,np.r_[contact[2:4],commands.flatten()].astype(np.float32),
            np.float32(remaining),valid)


def batch_loss(model,files,rng,device):
    rows = [item(path,rng) for path in files]
    features,goals,context,ids,actions,values,valid = [torch.as_tensor(np.stack(x),device=device) for x in zip(*rows)]
    outputs,remaining = model(features,goals,context)
    value_loss = F.smooth_l1_loss(remaining,values,beta=.12)
    if not valid.any():
        return value_loss,0
    pose = outputs[valid,ids[valid],1:]
    direction = (1-F.cosine_similarity(pose[:,:2],actions[valid,:2])).mean()
    error = pose[:,2:22]-actions[valid,2:]
    offset = F.smooth_l1_loss(error,torch.zeros_like(error),beta=.025)
    if pose.shape[1]>22:
        sigma = action_sigma(pose[:,22:])
        # Gaussian likelihood in the same local action coordinates used by PoG.
        offset += .05*(.5*(error/sigma).square()+sigma.log()).mean()
    contact = F.cross_entropy(outputs[valid,:,0],ids[valid])
    return value_loss+.5*contact+.3*direction+2.*offset,int(valid.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=16000)
    p.add_argument('--episodes',type=int,default=20000)
    p.add_argument('--gaussian',action='store_true')
    args = p.parse_args()
    paths = sorted(args.source.rglob('*.npz'))
    good = [path for path in paths if path.name.startswith('success-')]
    assert len(good)>=args.episodes,(len(good),args.episodes)
    failed = []
    for path in paths:
        if path.name.startswith('failure-'):
            with np.load(path,allow_pickle=False) as data:
                if 'cloud' in data and len(data['cloud']):
                    failed.append(path)
    # Split at the episode level before drawing individual time indices.
    rng = random.Random(731)
    rng.shuffle(good); rng.shuffle(failed)
    n = max(1,len(good)//20)
    validation = good[:n]+failed[:min(n,len(failed)//2)]
    train,negative = good[n:],failed[min(n,len(failed)//2):]
    assert train and validation
    torch.manual_seed(8246)
    device = 'cuda'
    model = SurfacePolicy(args.gaussian).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0005)
    args.output.mkdir(parents=True,exist_ok=True)
    latest = args.output/'latest.pt'
    step0 = 0
    if latest.is_file():
        state = torch.load(latest,map_location=device,weights_only=True)
        model.load_state_dict(state['state']); opt.load_state_dict(state['optim']); step0 = state['step']
    loss_val = None
    for step in range(step0+1,args.updates+1):
        rng = random.Random(888+step)
        selected = rng.choices(train,k=24)+rng.choices(negative or train,k=8)
        loss,n = batch_loss(model,selected,rng,device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%100==0 or step==args.updates:
            print('POLICY_VALUE_UPDATE',step,float(loss.detach()),n,flush=True)
        if step%250==0 or step==args.updates:
            model.eval()
            with torch.no_grad():
                testing = random.Random(8899)
                loss_val = float(batch_loss(model,testing.choices(validation,k=128),testing,device)[0])
            model.train()
            pending = latest.with_suffix('.tmp')
            torch.save(dict(step=step,state=model.state_dict(),optim=opt.state_dict()),pending)
            pending.replace(latest)
    state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save(dict(state=state,gaussian=args.gaussian),args.output/'surface-policy.pt')
    (args.output/'summary.json').write_text(json.dumps(dict(updates=args.updates,verified_successes=len(good),
        available_failures_with_observations=len(failed),validation_episodes=len(validation),validation_loss=loss_val),indent=2))


if __name__=='__main__':
    main()
