"""Distill contact proposals from logged successful PointWorld MPPI episodes."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from pointworld_robotwin.task import t_surface_points
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose, rotation, template, wrap


def context(tip,pose,goal,geometry):
    delta = pose.local(goal.xy)
    offset = pose.local(tip[:2])
    angle = float(wrap((goal.yaw-pose.yaw)*geometry.symmetry))/geometry.symmetry
    bounds = geometry.outline.bounds
    return np.asarray([*(offset/.15),*(delta/.15),np.sin(angle),np.cos(angle),
                       (tip[2]-.755)/.08,(bounds[2]-bounds[0])/.15,(bounds[3]-bounds[1])/.15,
                       geometry.outline.area/.02],dtype=np.float32)


def route_target(path,pose,geometry):
    starts,ends = path[:-1],path[1:]
    displacement = ends[:,:2]-starts[:,:2]
    norm = np.linalg.norm(displacement,axis=1)
    eligible = (ends[:,2]<.775)&(norm>.001)&(geometry.distance(pose.local(ends[:,:2]))<.018)
    hits = np.flatnonzero(eligible)
    if not len(hits):
        return None
    first = hits[0]
    point = pose.local(ends[first,:2])/.1
    direction = (displacement[first]/norm[first])@rotation(pose.yaw)
    return np.r_[point,direction].astype(np.float32)


class ContactNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(10,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,4))

    def forward(self,x):
        return self.layers(x)


class ProposalRanker:
    def __init__(self,checkpoint,geometry):
        self.geometry = geometry
        self.model = ContactNet().eval()
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model.load_state_dict(state['model'])

    @torch.inference_mode()
    def __call__(self,routes,tip,pose,goal):
        pred = self.model(torch.from_numpy(context(tip,pose,goal,self.geometry))).numpy()
        direction = pred[2:]/max(1e-6,np.linalg.norm(pred[2:]))
        def cost(path):
            target = route_target(path,pose,self.geometry)
            if target is None:
                return 10.
            return float(np.linalg.norm(target[:2]-pred[:2])+.3*(1-target[2:]@direction))
        return sorted(routes,key=cost)


def infer_goal(folder):
    target = np.load(folder/'prediction-000.npz')['target'][:,:2]
    source = template()
    if len(source)!=len(target):
        source = t_surface_points()
    a,b = source.mean(0),target.mean(0)
    u,_,vt = np.linalg.svd((source-a).T@(target-b))
    r = vt.T@u.T
    xy = b-r@a
    if np.max(np.linalg.norm(source@r.T+xy-target,axis=1))>1e-5:
        raise ValueError(f'Cannot recover goal from teacher points in {folder}')
    return Pose(xy,float(np.arctan2(r[1,0],r[0,0])))


def load_episodes(root,geometry):
    results = json.loads((root/'summary.json').read_text())
    episodes = {}
    for row in results['episodes']:
        if not row['success']:
            continue
        seed = row['seed']
        folder = root/f'seed-{seed}'
        goal = infer_goal(folder)
        examples = []
        for line in (folder/'steps.jsonl').read_text().splitlines():
            step = json.loads(line)
            observed = step['observed_pose']
            pose = Pose(np.asarray(observed['xy']),observed['yaw'])
            tip = np.asarray(step['tip_world'])
            target = route_target(np.asarray(step['selected_path']),pose,geometry)
            if target is not None:
                examples.append((context(tip,pose,goal,geometry),target))
        episodes[seed] = examples
    return episodes


@torch.no_grad()
def evaluate(model,x,y):
    start = time.perf_counter()
    for row in x:
        model(row)
    duration = (time.perf_counter()-start)/len(x)*1000
    pred = model(x)
    pos = (pred[:,:2]-y[:,:2]).norm(dim=1)*100
    angle = torch.rad2deg(F.cosine_similarity(pred[:,2:],y[:,2:]).clamp(-1,1).acos())
    center_pos = (y[:,:2]-torch.zeros_like(y[:,:2])).norm(dim=1)*100
    return dict(examples=len(x),contact_error_mm=float(pos.mean()),centroid_baseline_error_mm=float(center_pos.mean()),
                direction_error_deg=float(angle.mean()),model_cpu_ms=duration)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(882)
    args.output.mkdir(parents=True,exist_ok=True)
    geometry = Geometry('T')
    episodes = load_episodes(args.teacher,geometry)
    seeds = sorted(episodes)
    assert len(seeds)>=6
    train,test = seeds[:-2],seeds[-2:]
    def arrays(split):
        x,y = zip(*(example for seed in split for example in episodes[seed]))
        return torch.from_numpy(np.stack(x)),torch.from_numpy(np.stack(y))
    x,y = arrays(train)
    tx,ty = arrays(test)
    model = ContactNet()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for step in range(300):
        ids = torch.randint(len(x),(32,))
        pred = model(x[ids])
        location = F.smooth_l1_loss(pred[:,:2],y[ids,:2],beta=.10)
        heading = (1-F.cosine_similarity(pred[:,2:],y[ids,2:])).mean()
        loss = location+.4*heading
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    torch.save(dict(model=model.state_dict(),training_shape='T'),args.output/'warmstart.pt')
    report = dict(train_episodes=train,held_out_episodes=test,training_examples=len(x),updates=300,
                  validation=evaluate(model,tx,ty),teacher=str(args.teacher))
    (args.output/'summary.json').write_text(json.dumps(report,indent=2))
    print('DISTILLATION_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':
    main()
