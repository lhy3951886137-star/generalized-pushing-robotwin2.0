"""Learn three pre-push modes and two object-pose increments per mode."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from pointworld_robotwin_train.contact_data import episodes, samples_from_bank
from pointworld_robotwin_train.warmstart import context, route_target
from pointworld_robotwin_v2.contact import contact_rollout
from pointworld_robotwin_v2.geometry import rotation, wrap


class SubgoalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3,48),nn.SiLU(),nn.Linear(48,64),nn.SiLU())
        self.regress = nn.Sequential(nn.Linear(266,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,33))

    def forward(self,object_points,goal_points,context):
        descriptors = []
        for cloud in [object_points,goal_points]:
            latent = self.points(cloud)
            descriptors.extend([latent.amax(-2),latent.mean(-2)])
        return self.regress(torch.cat([*descriptors,context],-1)).reshape(-1,3,11)


def point_inputs(observed,goal,pose,geometry):
    cloud = np.asarray(observed)
    local = np.column_stack([pose.local(cloud[:,:2]),cloud[:,2]-.77])
    target = geometry.samples[::max(1,len(geometry.samples)//180)]
    target = np.column_stack([pose.local(goal.world(target)),np.zeros(len(target))])
    out = []
    for support in [local,target]:
        order = np.lexsort((support[:,1],support[:,0]))
        choose = order[np.linspace(0,len(order)-1,96,dtype=int)]
        out.append((support[choose]/.10).astype(np.float32))
    return out


def mode_target(path,pose,geometry,future):
    route = route_target(path,pose,geometry)
    if route is None:
        return None
    mode = list(route)
    for next_pose in future:
        move = pose.local(next_pose.xy)
        angle = float(wrap((next_pose.yaw-pose.yaw)*geometry.symmetry))/geometry.symmetry
        mode.extend([*(move/.1),angle/.6])
    return np.asarray(mode,dtype=np.float32)


class SubgoalRanker:
    def __init__(self,checkpoint,geometry):
        self.geometry = geometry
        self.model = SubgoalNet().eval()
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model.load_state_dict(state['model'])
        self.observed = None
        self.seconds = 0.

    def set_observation(self,points):
        self.observed = points

    @torch.inference_mode()
    def __call__(self,routes,tip,pose,goal):
        if self.observed is None:
            return routes
        started = time.perf_counter()
        points = point_inputs(self.observed,goal,pose,self.geometry)
        model_inputs = [torch.from_numpy(arr[None]) for arr in [*points,context(tip,pose,goal,self.geometry)]]
        modes = self.model(*model_inputs)[0].numpy()
        order = np.argsort(-modes[:,-1])
        # Each mode nominates a different route. Remaining geometric routes
        # stay available in their original order to preserve exploration.
        encoded = []
        for route in routes:
            target = route_target(route,pose,self.geometry)
            encoded.append(target)
        selected = []
        for index in order:
            candidates = []
            for j,target in enumerate(encoded):
                if target is None or j in selected:
                    continue
                direction = modes[index,2:4]/max(1e-6,np.linalg.norm(modes[index,2:4]))
                rating = np.linalg.norm(modes[index,:2]-target[:2])+.2*(1-direction@target[2:])
                candidates.append((float(rating),j))
            # Use the object-level subgoal to break ties among the best tracks.
            final = []
            for rating,j in sorted(candidates)[:3]:
                predicted = contact_rollout(routes[j][:11],pose,geometry=self.geometry)
                first,second = predicted[min(5,len(predicted)-1)],predicted[-1]
                target = mode_target(routes[j],pose,self.geometry,[first,second])
                if target is not None:
                    final.append((rating+.35*float(np.linalg.norm(target[4:]-modes[index,4:10])),j))
            if final:
                selected.append(min(final)[1])
        self.seconds += time.perf_counter()-started
        return [routes[i] for i in selected]+[route for i,route in enumerate(routes) if i not in selected]


def tensors(records):
    columns = list(zip(*records))
    return [torch.from_numpy(np.stack(column)) for column in columns]


def loss_for_modes(output,target):
    modes = output[:,:,:10]
    errors = F.smooth_l1_loss(modes,target[:,None].expand_as(modes),reduction='none',beta=.1)
    distances = errors[:,:,:2].mean(-1)+.35*errors[:,:,2:4].mean(-1)+.65*errors[:,:,4:].mean(-1)
    winner = distances.detach().argmin(-1)
    index = torch.arange(len(target))
    distances_between = torch.cdist(modes[:,:,:2],modes[:,:,:2])
    upper = torch.triu_indices(3,3,offset=1)
    diversity = F.relu(.12-distances_between[:,upper[0],upper[1]]).mean()
    return distances[index,winner].mean()+.15*F.cross_entropy(output[:,:,-1],winner)+.1*diversity


@torch.no_grad()
def metrics(model,records):
    *model_input,target = tensors(records)
    output = model(*model_input)
    errors = (output[:,:,:2]-target[:,None,:2]).norm(dim=-1)*100.
    direction = F.cosine_similarity(output[:,:,2:4],target[:,None,2:4],dim=-1).clamp(-1,1)
    top = output[:,:,-1].argmax(-1)
    row = torch.arange(len(target))
    endpoints = (output[row,top,7:9]-target[:,7:9]).norm(dim=-1)*100.
    return dict(examples=len(records),prepush_top1_mm=float(errors[row,top].mean()),
                prepush_best_of_3_mm=float(errors.amin(-1).mean()),direction_top1_deg=float(torch.rad2deg(direction[row,top].acos()).mean()),
                second_subgoal_top1_mm=float(endpoints.mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher',type=Path,required=True)
    p.add_argument('--onpolicy',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(4773)
    args.output.mkdir(parents=True,exist_ok=True)
    groups = episodes(args.teacher,point_inputs,mode_target)
    train_seeds,test_seeds = sorted(groups)[:-2],sorted(groups)[-2:]
    train = [sample for seed in train_seeds for sample in groups[seed]]
    validation = [sample for seed in test_seeds for sample in groups[seed]]
    expert_count = len(train)
    for path in sorted(args.onpolicy.glob('bank-*.npz')):
        train.extend(samples_from_bank(path,point_inputs,mode_target))
    assert train and validation
    *inputs,target = tensors(train)
    model = SubgoalNet()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(400):
        ids = torch.randint(len(target),(24,))
        loss = loss_for_modes(model(*(arr[ids] for arr in inputs)),target[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    torch.save(dict(model=model.state_dict(),modes=3),args.output/'subgoal.pt')
    result = dict(train_examples=len(train),successful_expert_examples=expert_count,teacher_train_seeds=train_seeds,
                  teacher_validation_seeds=test_seeds,on_policy_examples=len(train)-expert_count,updates=400,
                  validation=metrics(model,validation))
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))
    print('SUBGOAL_DONE',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
