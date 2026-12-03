"""Train RGB-D masks and a partial-point/goal-outline embedding on recorded clips."""
import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

from pointworld_robotwin_train.finetune import read_examples
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.shapes import SHAPES


def view_input(data,view):
    rgb = cv2.resize(data['view_rgb'][view],(160,90),interpolation=cv2.INTER_AREA)
    depth = cv2.resize(data['view_depth'][view],(160,90),interpolation=cv2.INTER_NEAREST_EXACT)
    k = data['view_k'][view]
    w = np.linalg.inv(np.vstack([data['view_e'][view],[0,0,0,1]]))
    v,u = np.indices(depth.shape)
    rays = np.stack([(2*u+.5-k[0,2])/k[0,0],(2*v+.5-k[1,2])/k[1,1],np.ones_like(u)],-1)
    xyz = (rays*depth[...,None])@w[:3,:3].T+w[:3,3]
    height = np.clip((xyz[:,:,2]-.74)/.06,-1,2)
    features = np.concatenate([rgb/255.,height[:,:,None]],-1).transpose(2,0,1).astype(np.float32)
    labels = cv2.resize(data['view_instances'][view],(160,90),interpolation=cv2.INTER_NEAREST_EXACT)
    return features,labels,xyz


class MaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU())
        self.context = nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,16,3,padding=1),nn.ReLU())
        self.output = nn.Sequential(nn.Conv2d(32,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,1,1))

    def forward(self,x):
        high = self.high(x)
        context = F.interpolate(self.context(high),size=high.shape[-2:],mode='bilinear',align_corners=False)
        return self.output(torch.cat([high,context],dim=1))[:,0]


class ShapeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(3,48),nn.ReLU(),nn.Linear(48,96),nn.ReLU(),nn.Linear(96,128),nn.ReLU())
        self.global_features = nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Linear(128,48))

    def forward(self,points):
        feature = self.local(points)
        feature = torch.cat([feature.amax(1),feature.mean(1)],dim=1)
        return F.normalize(self.global_features(feature),dim=-1)


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.object = ShapeEncoder()
        self.goal = ShapeEncoder()


def sample_cloud(points,rng,goal=False,augment=False):
    points = np.asarray(points).copy()
    if goal:
        points = np.column_stack([points,np.zeros(len(points))])
    points -= np.median(points,axis=0)
    if augment:
        angle = rng.uniform(-np.pi,np.pi)
        c,s = np.cos(angle),np.sin(angle)
        points[:,:2] = points[:,:2]@np.array([[c,s],[-s,c]])
        if not goal:
            # Remove a random side to mimic partial camera or gripper occlusion.
            axis = rng.integers(2)
            keep = points[:,axis]>=np.quantile(points[:,axis],rng.uniform(0,.28))
            points = points[keep]
    return (points[rng.choice(len(points),160,replace=len(points)<160)]/.10).astype(np.float32)


def clouds(data):
    labels = data['labels']
    points = data['points']
    return [(str(shape),points[labels==index]) for index,shape in enumerate(data['shape_ids'])]


def fused_instances(world_points):
    xyz = np.concatenate(world_points)
    origin = np.array([-.34,-.35])
    xy = np.floor((xyz[:,:2]-origin)/.004).astype(int)
    valid = ((xy>=0)&(xy<180)).all(1)&(xyz[:,2]>.745)&(xyz[:,2]<.782)
    xyz,xy = xyz[valid],xy[valid]
    grid = np.zeros((180,180),dtype=np.uint8)
    grid[xy[:,1],xy[:,0]] = 1
    closed = cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    components = cv2.connectedComponents(closed,connectivity=8)[1]
    ids = components[xy[:,1],xy[:,0]]
    return [xyz[ids==index] for index in np.unique(ids) if index and np.count_nonzero(ids==index)>=30]


@torch.no_grad()
def evaluate(mask_model,pair_model,examples,geometry,device):
    ious, assignments, learned, geometric, instance_recall, pipeline = [],[],[],[],[],[]
    for number,path in enumerate(examples):
        with np.load(path,allow_pickle=False) as data:
            observed = clouds(data)
            predicted_views = []
            for view in range(len(data['view_rgb'])):
                features,labels,xyz = view_input(data,view)
                predicted = mask_model(torch.from_numpy(features[None]).to(device))[0].cpu().numpy()>0
                predicted_views.append(xyz[predicted])
                positive = labels>0
                ious.append(float(np.count_nonzero(predicted&positive)/max(1,np.count_nonzero(predicted|positive))))
                segmentation = cv2.connectedComponents(predicted.astype(np.uint8))[1]
                for index in np.unique(labels[positive]):
                    gt = labels==index
                    matched = np.bincount(segmentation[gt]); matched[0] = 0
                    if not matched.max():
                        instance_recall.append(False)
                    else:
                        correct = segmentation==matched.argmax()
                        instance_recall.append(np.count_nonzero(gt&correct)/np.count_nonzero(gt|correct)>=.5)
        if len(observed)<2 or len({shape for shape,_ in observed})<len(observed):
            continue
        rng = np.random.default_rng(7000+number)
        names = [shape for shape,_ in observed]
        columns = rng.permutation(len(names))
        object_tensor = torch.from_numpy(np.stack([sample_cloud(points,rng) for _,points in observed])).to(device)
        goals = [geometry[names[i]].boundary for i in columns]
        goal_tensor = torch.from_numpy(np.stack([sample_cloud(points,rng,goal=True,augment=True) for points in goals])).to(device)
        cost = -(pair_model.object(object_tensor)@pair_model.goal(goal_tensor).T).cpu().numpy()
        rows,cols = linear_sum_assignment(cost)
        learned.extend((rows==columns[cols]).tolist())
        geom_cost = []
        for _,points in observed:
            top = points[points[:,2]>np.quantile(points[:,2],.45)]
            geom_cost.append([geometry[names[i]].fit(top).fit_error for i in columns])
        r,c = linear_sum_assignment(geom_cost)
        geometric.extend((r==columns[c]).tolist())
        assignments.append(bool(np.all(rows==columns[cols])))
        instances = fused_instances(predicted_views)
        # Compare physical identities after prediction, with test labels used here only for scoring.
        if len(instances)!=len(observed):
            pipeline.append(False)
            continue
        observed_xy = np.stack([np.median(points[:,:2],axis=0) for _,points in observed])
        instance_xy = np.stack([np.median(points[:,:2],axis=0) for points in instances])
        distances = np.linalg.norm(instance_xy[:,None]-observed_xy[None],axis=-1)
        _,instance_ids = linear_sum_assignment(distances)
        vectors = torch.from_numpy(np.stack([sample_cloud(points,rng) for points in instances])).to(device)
        r,c = linear_sum_assignment(-(pair_model.object(vectors)@pair_model.goal(goal_tensor).T).cpu().numpy())
        pipeline.append(bool(np.max(distances[r,instance_ids[r]])<.03 and np.all(instance_ids[r]==columns[c])))
    ratio = lambda values:float(np.mean(values)) if values else None
    return dict(clips=len(examples),view_masks=len(ious),foreground_iou=ratio(ious),instance_recall_at_iou50=ratio(instance_recall),
                matching_scenes=len(assignments),matched_objects=len(learned),point_outline_accuracy=ratio(learned),
                geometric_icp_accuracy=ratio(geometric),complete_assignment_rate=ratio(assignments),
                end_to_end_complete_assignment_rate=ratio(pipeline))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--weights',type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(71)
    torch.manual_seed(71)
    chooser = random.Random(71)
    device = 'cuda'
    multi,single = read_examples(args.dataset),read_examples(args.replay)
    geometry = {name:Geometry(name) for name in SHAPES}
    mask_model,pair_model = MaskNet().to(device),PairNet().to(device)
    if args.weights:
        weights = torch.load(args.weights,map_location=device,weights_only=True)
        mask_model.load_state_dict(weights['mask']); pair_model.load_state_dict(weights['matching'])
        summary = dict(weights=str(args.weights),training_shapes=weights['train_shapes'],
                       validation=evaluate(mask_model,pair_model,multi['validation'],geometry,device),
                       unseen=evaluate(mask_model,pair_model,multi['unseen'],geometry,device))
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
        print('PERCEPTION_PIPELINE',json.dumps(summary),flush=True)
        return
    optimizer = torch.optim.AdamW([*mask_model.parameters(),*pair_model.parameters()],lr=.001)
    examples = multi['train']+single['train']
    from collections import defaultdict
    by_shape = defaultdict(list)
    views = []
    for path in examples:
        with np.load(path,allow_pickle=False) as data:
            for name,points in clouds(data):
                by_shape[name].append(points)
            views.extend(view_input(data,index)[:2] for index in range(len(data['view_rgb'])))
    if len(by_shape)!=8:
        raise ValueError(f'Expected eight training shapes, got {sorted(by_shape)}')
    for step in range(1,args.steps+1):
        inputs,labels = zip(*chooser.sample(views,8))
        images = torch.from_numpy(np.stack(inputs)).to(device)
        masks = torch.from_numpy(np.stack(labels)>0).to(device).float()
        logits = mask_model(images)
        ce = F.binary_cross_entropy_with_logits(logits,masks,pos_weight=logits.new_tensor(8.))
        prob = logits.sigmoid()
        dice = 1-(2*(prob*masks).sum()+1)/(prob.sum()+masks.sum()+1)
        shapes = chooser.sample(list(by_shape),len(by_shape))
        objects = [sample_cloud(chooser.choice(by_shape[shape]),rng,augment=True) for shape in shapes]
        targets = [sample_cloud(geometry[shape].boundary,rng,goal=True,augment=True) for shape in shapes]
        obj = pair_model.object(torch.from_numpy(np.stack(objects)).to(device))
        goal = pair_model.goal(torch.from_numpy(np.stack(targets)).to(device))
        similarity = obj@goal.T/.08
        correct = torch.arange(len(shapes),device=device)
        contrast = (F.cross_entropy(similarity,correct)+F.cross_entropy(similarity.T,correct))/2
        loss = ce+dice+contrast
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step%50==0:
            print('PERCEPTION_UPDATE',step,float((ce+dice).detach()),float(contrast.detach()),flush=True)
    torch.save(dict(mask=mask_model.state_dict(),matching=pair_model.state_dict(),train_shapes=sorted(by_shape)),
               args.output/'perception.pt')
    summary = dict(updates=args.steps,training_views=len(views),train_shapes=sorted(by_shape),
                   matching_source='observed RGB-D object points with reference labels for evaluation; rendered CAD outlines as target input',
                   validation=evaluate(mask_model,pair_model,multi['validation'],geometry,device),
                   unseen=evaluate(mask_model,pair_model,multi['unseen'],geometry,device))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print('PERCEPTION_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
