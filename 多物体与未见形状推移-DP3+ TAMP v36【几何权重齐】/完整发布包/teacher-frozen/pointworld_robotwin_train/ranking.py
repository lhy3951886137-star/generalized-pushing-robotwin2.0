"""Action-pair tuning and checkpoint selection with real simulator regret."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
import warnings

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from pointworld_robotwin.dynamics import derivatives
from pointworld_robotwin_train.finetune import Adapter, load_delta, save_delta, weighted_huber
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose, predicted_pose
from pointworld_robotwin_v2.mppi import MPPI


class RankModel(Adapter):
    def forward_bank(self,bank,indices):
        device,tensor = self.device,self.tensor
        base = tensor(bank['base'])
        rotation,position = base[:3,:3],base[:3,3]
        world = tensor(bank['points'])
        scene = (world-position)@rotation
        hand = (tensor(bank['robot0'])-position)@rotation
        shift = torch.cat([scene,hand]).mean(0)
        scene,hand = scene-shift,hand-shift
        paths = tensor(bank['paths'][indices])
        robot = hand[None,None]+((paths-paths[:,:1])@rotation)[:,:,None]
        batch,frames,n_robot = robot.shape[:3]
        n_scene = len(scene)
        raw = torch.cat([scene,tensor(bank['colors'])/255.,tensor(bank['normals'])@rotation],-1)
        opens = torch.zeros((batch,frames,self.gripper_dims),device=device)
        distances = torch.cdist(scene.expand(batch,frames,-1,-1),robot).amin(-1).transpose(1,2)
        raw = torch.cat([raw.expand(batch,-1,-1),opens.flatten(1)[:,None].expand(-1,n_scene,-1),distances],-1)
        velocity,acceleration = derivatives(robot)
        robot_features = torch.cat([robot,robot.new_tensor([1,0,1]).expand_as(robot),
                                    (tensor(bank['robot_normals'])@rotation).expand_as(robot),
                                    opens[:,:,None].expand(-1,-1,n_robot,-1),velocity,acceleration],-1)
        exists = torch.ones((batch,n_scene),device=device,dtype=torch.bool)
        model_to_world = torch.eye(4,device=device)
        model_to_world[:3,:3],model_to_world[:3,3] = rotation,position+rotation@shift
        cameras = {}
        for i,(rgb,depth,k,e) in enumerate(zip(bank['view_rgb'],bank['view_depth'],bank['view_k'],bank['view_e'])):
            cameras[f'cam{i}'] = dict(rgb=tensor(rgb,torch.uint8)[None],depth=tensor(depth)[None],
                                      intrinsic=tensor(k)[None],extrinsic=(tensor(np.vstack([e,[0,0,0,1]]))@model_to_world)[None])
        self.model._current_domain_indices = torch.full((batch,),self.model._domain_to_index[self.domain],device=device,dtype=torch.long)
        encoder = self.model.scene_feature_encoder
        with torch.no_grad():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                image = encoder.scene_encoder(scene[None],exists[:1],cameras).float()
            features = torch.cat([encoder.scene_encoder_norm(image).expand(batch,-1,-1),
                                  encoder.scene_raw_norm(encoder.scene_raw_feat_proj(self.model.normalize_scene_features(raw)))],-1)
        data = dict(scene_flows=scene.expand(batch,1,-1,-1),scene_features=raw[:,None],scene_exists=exists[:,None],
                    robot_flows=robot,robot_features=robot_features,__domain__=[self.domain]*batch,
                    robot_exists=torch.ones((batch,frames,n_robot),device=device,dtype=torch.bool))
        prediction = self.model(data,training=False,encoded_scene_feat0=encoder.scene_proj(features))['scene_relative'][:,1:]
        object_mask = tensor(bank['labels'],torch.long)==0
        poses = tensor(bank['poses'][indices,1:])
        initial = tensor(bank['base_pose'])
        body = (world[object_mask]-initial[:3,3])@initial[:3,:3]
        future = body[None,None]@poses[:,:,:3,:3].transpose(-1,-2)+poses[:,:,:3,3][:,:,None]
        exact = torch.zeros_like(prediction)
        exact[:,:,object_mask] = (future-world[object_mask])@rotation
        exact = torch.where(exact.norm(dim=-1,keepdim=True)<1e-6,0.,exact)
        return prediction,exact,object_mask,scene,rotation


def pair_loss(prediction,exact,mask,points):
    main = weighted_huber(prediction,exact,mask.long()-1)
    # Contrast displacements from the same pixels and the same initial state.
    difference = (prediction[1:,:,mask]-prediction[:1,:,mask])*1000.
    exact_difference = (exact[1:,:,mask]-exact[:1,:,mask])*1000.
    relative = F.huber_loss(difference,exact_difference,delta=2.)
    start = points[mask]
    ends = prediction[:,:,mask]+start
    with torch.no_grad():
        center = start.mean(0)
        a = start-center
        b = ends-ends.mean(dim=-2,keepdim=True)
        u,_,vt = torch.linalg.svd(a.T@b)
        correction = torch.ones_like(vt[...,0,:]); correction[...,-1] = torch.linalg.det(u@vt)
        rigid = (a@(u@torch.diag_embed(correction)@vt))+ends.mean(dim=-2,keepdim=True)
    stiffness = F.huber_loss(ends*1000,rigid*1000,delta=1.)
    return main+.55*relative+.15*stiffness,dict(absolute=float(main.detach()),relative=float(relative.detach()),
                                                rigid=float(stiffness.detach()))


def ranking_loss(bank,indices,prediction,mask,rotation,geometry,margin_ranking=False):
    """Penalize errors in the relative task cost of two executed actions."""
    world = prediction.new_tensor(bank['points'][bank['labels']==0])
    future = world+prediction[:,-1,mask]@rotation.T
    start = world[:,:2]-world[:,:2].mean(0)
    center = future[:,:,:2].mean(1)
    finish = future[:,:,:2]-center[:,None]
    cross = (start[:,0]*finish[:,:,1]-start[:,1]*finish[:,:,0]).sum(-1)
    dot = (start*finish).sum((-1,-2))
    angle = torch.atan2(cross,dot+1e-9)
    cosine,sine = angle.cos(),angle.sin()
    matrices = torch.stack([cosine,-sine,sine,cosine],dim=-1).reshape(-1,2,2)
    start_pose = bank['base_pose']
    origin = prediction.new_tensor(start_pose[:2,3])-world[:,:2].mean(0)
    object_xy = center+(matrices@origin[None,:,None])[:,:,0]
    object_angle = angle+float(np.arctan2(start_pose[1,0],start_pose[0,0]))
    goal = Pose(bank['goal_xy'],float(bank['goal_yaw']))
    desired = prediction.new_tensor(goal.world(geometry.samples[::4]))
    c,s = object_angle.cos(),object_angle.sin()
    world_rotation = torch.stack([c,-s,s,c],dim=-1).reshape(-1,2,2)
    local = (desired-object_xy[:,None])@world_rotation
    polygon = prediction.new_tensor(geometry.polygon)
    edges = torch.roll(polygon,-1,0)-polygon
    relative = local[:,:,None]-polygon
    fraction = ((relative*edges).sum(-1)/edges.square().sum(-1)).clamp(0,1)
    from_edge = (relative-fraction[:,:,:,None]*edges).norm(dim=-1).amin(-1)
    with torch.no_grad():
        inside = geometry.contains(local.detach().cpu().numpy())
        sign = torch.where(torch.as_tensor(inside,device=local.device),-1.,1.)
    coverage = torch.sigmoid(-sign*from_edge/.002).mean(-1)
    yaw = (object_angle-goal.yaw)*geometry.symmetry
    yaw = torch.atan2(yaw.sin(),yaw.cos()).abs()/geometry.symmetry
    cost = 5*(object_xy-prediction.new_tensor(goal.xy)).norm(dim=1)+.60*yaw+.70*(1-coverage)
    true = prediction.new_tensor(bank['costs'][indices])
    target_gap = true[1]-true[0]
    predicted_gap = cost[1]-cost[0]
    gap = F.smooth_l1_loss(predicted_gap,target_gap,beta=.05)
    # Ignore physically indistinguishable true costs in the sign term.
    if margin_ranking:
        margin = target_gap.abs().clamp(min=.005,max=.1)*.5
        order = F.relu(margin-predicted_gap*target_gap.sign())/.055
        order = order*(target_gap.abs()>.005)
    else:
        order = F.softplus(-predicted_gap*target_gap.sign()/.055)*min(1.,float(target_gap.abs())/.06)
    return 15*gap+order


def choice_costs(bank,prediction,geometry):
    start = bank['base_pose']
    pose = Pose(start[:2,3],np.arctan2(start[1,0],start[0,0]))
    goal = Pose(bank['goal_xy'],float(bank['goal_yaw']))
    start_points = bank['points'][bank['labels']==0]
    paths = bank['paths']
    planner = MPPI(None,goal,0,None,horizon=10,geometry=geometry)
    values = []
    for delta,path in zip(prediction,paths):
        estimate = predicted_pose(start_points,start_points+delta,pose)
        values.append(planner.pose_cost(estimate)[0]+4*estimate.fit_error+3*float(np.abs(delta[:,2]).mean()))
    return np.asarray(values)


def rank_stats(pred,true):
    winner = int(np.argmin(pred))
    elite = np.argsort(pred)[:max(1,int(np.ceil(.25*len(pred))))]
    regret = float(true[winner]-true.min())
    elite_regret = float(true[elite].min()-true.min())
    relative = regret/max(.015,float(np.ptp(true)))
    if np.ptp(pred)<=1e-8:
        correlation = 0.
    else:
        correlation = float(spearmanr(pred,true).statistic)
    return dict(spearman=correlation,regret=regret,elite_regret=elite_regret,normalized_regret=relative)


@torch.no_grad()
def evaluate(model,files):
    accumulator = defaultdict(list)
    per_case = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(2333)
        for path in files:
            with np.load(path,allow_pickle=False) as raw:
                bank = dict(raw)
            truth = bank['costs']
            if np.ptp(truth)<.015:
                continue
            prediction,exact,mask,_,rotation = model.forward_bank(bank,np.arange(len(truth)))
            deltas = (prediction[:,-1,mask]@rotation.T).cpu().numpy()
            scores = choice_costs(bank,deltas,Geometry(str(bank['shape'])))
            errors = ((prediction-exact).norm(dim=-1)*1000)[:,:,mask]
            movement = exact.norm(dim=-1)[:,:,mask]
            fine = (movement>=.001)&(movement<=.010)
            values = dict(**rank_stats(scores,truth),epe_mm=float(errors.mean()),
                          response_epe_mm=float((((prediction[1:]-prediction[:1])-(exact[1:]-exact[:1])).norm(dim=-1)*1000)[:,:,mask].mean()))
            if fine.any():
                values['fine_epe_mm'] = float(errors[fine].mean())
            for metric,value in values.items():
                accumulator[metric].append(value)
            per_case.append(dict(file=path.name,shape=str(bank['shape']),origin=str(bank['origin']),**values))
    if not per_case:
        raise ValueError('No held-out banks with distinguishable true candidate costs')
    return dict(banks=len(per_case),total_banks=len(files),**{key:float(np.mean(values)) for key,values in accumulator.items()},rows=per_case)


def files_by_split(folders):
    sets = defaultdict(list)
    for folder in folders:
        for path in sorted(folder.glob('bank-*.npz')):
            with np.load(path,allow_pickle=False) as bank:
                if str(bank['split'])=='train' and str(bank['shape'])=='trapezoid':
                    raise ValueError(f'Held-out shape leaked into training: {path}')
                sets[str(bank['split'])].append(path)
    return sets


def main():
    root = Path.home()/'pointworld-robotwin'
    p = argparse.ArgumentParser()
    p.add_argument('--banks',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--legacy',type=Path)
    p.add_argument('--original-replay',type=Path,help='Native PointWorld BEHAVIOR replay cache')
    p.add_argument('--updates',type=int,default=180)
    p.add_argument('--eval-every',type=int,default=30)
    p.add_argument('--cost-weight',type=float,default=0.)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    splits = files_by_split(args.banks)
    if not all(splits[key] for key in ['train','validation','test']):
        p.error('Need disjoint train, validation and final test banks')
    replay = sorted(args.original_replay.glob('batch-*.pt')) if args.original_replay else []
    if args.original_replay and not replay:
        p.error('No official replay examples available')
    rng = random.Random(8422)
    torch.manual_seed(8292)
    checkpoint = root/'checkpoints/large-droid+behavior/model-best.pt'
    model = RankModel(root/'PointWorld-runtime',checkpoint,args.output,'decoder')
    optimizer = torch.optim.AdamW(model.trainable.values(),lr=1e-5)
    started = time.monotonic()
    base_validation = evaluate(model,splits['validation'])
    best_step,best = 0,(base_validation['elite_regret'],base_validation['regret'])
    save_delta(model,checkpoint,args.output/'best.pt')
    base_test = evaluate(model,splits['test'])
    if args.legacy:
        load_delta(model,args.legacy)
        legacy_test = evaluate(model,splits['test'])
        load_delta(model,args.output/'best.pt')
    else:
        legacy_test = None
    print('INITIAL_RANK',json.dumps({k:v for k,v in base_validation.items() if k!='rows'}),flush=True)
    order=[]
    steps_replayed=0
    geometry_cache = {}
    with (args.output/'updates.jsonl').open('w') as log:
        for step in range(1,args.updates+1):
            optimizer.zero_grad(set_to_none=True)
            if replay and step%10 in [1,4,7]:
                from pointworld_robotwin_train.official_replay import replay_loss
                loss = replay_loss(model,rng.choice(replay))
                components = dict(source='official_behavior')
                steps_replayed += 1
            else:
                if not order:
                    order=splits['train'].copy(); rng.shuffle(order)
                with np.load(order.pop(),allow_pickle=False) as bank:
                    count = len(bank['paths'])
                    # Pair the same start with ranked alternatives, plus diverse random pairs.
                    if step%2 and np.ptp(bank['costs'])>.015:
                        choices = [int(np.argmin(bank['costs'])),int(np.argmax(bank['costs']))]
                    else:
                        choices = rng.sample(range(count),2)
                    prediction,exact,mask,scene,rotation = model.forward_bank(bank,choices)
                    loss,components = pair_loss(prediction,exact,mask,scene)
                    if args.cost_weight:
                        shape = str(bank['shape'])
                        if shape not in geometry_cache:
                            geometry_cache[shape] = Geometry(shape)
                        rank = ranking_loss(bank,choices,prediction,mask,rotation,geometry_cache[shape])
                        loss = loss+args.cost_weight*rank
                        components['cost_pair_loss'] = float(rank.detach())
                components.update(source='robopair')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.trainable.values(),1.,error_if_nonfinite=True)
            optimizer.step()
            row = dict(step=step,loss=float(loss.detach()),grad=float(grad),seconds=time.monotonic()-started,**components)
            log.write(json.dumps(row)+'\n'); log.flush()
            if step%10==0:
                print('UPDATE',json.dumps(row),flush=True)
            if step%args.eval_every==0 or step==args.updates:
                metrics = evaluate(model,splits['validation'])
                score = metrics['elite_regret'],metrics['regret']
                print('RANK',step,json.dumps({k:v for k,v in metrics.items() if k!='rows'}),flush=True)
                if score<best:
                    best_step,best = step,score
                    save_delta(model,checkpoint,args.output/'best.pt')
    load_delta(model,args.output/'best.pt')
    report = dict(base_test=base_test,legacy_test=legacy_test,base_validation=base_validation,
                  final_test=evaluate(model,splits['test']),final_validation=evaluate(model,splits['validation']),
                  best_step=best_step,updates=args.updates,official_behavior_updates=steps_replayed,
                  total_train_banks=len(splits['train']),replay_examples=len(replay),
                  cost_weight=args.cost_weight,
                  trainable_parameters=model.info['trainable_parameters'],gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
                  objective='motion-weighted Huber + paired flow differences + SE(3) projection residual; checkpoints chosen by validation elite regret then winner regret')
    (args.output/'summary.json').write_text(json.dumps(report,indent=2))
    print('DONE',args.output,best_step,args.updates,flush=True)


if __name__=='__main__':
    main()
