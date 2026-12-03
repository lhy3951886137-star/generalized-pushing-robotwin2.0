"""Train a bounded PointWorld parameter subset on observed-point SE(3) labels."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from pointworld_robotwin.dynamics import PointWorldDynamics, derivatives


def read_examples(root):
    result = {split:[] for split in ['train','validation','unseen']}
    for path in sorted(root.glob('clip-*.npz')):
        with np.load(path,allow_pickle=False) as example:
            result[str(example['split'])].append(path)
    return result


class Adapter(PointWorldDynamics):
    def __init__(self,source,checkpoint,output,scope):
        super().__init__(source,checkpoint,output,batch_size=1)
        self.domain = 'behavior' if 'behavior' in self.model._domains else 'droid'
        self.model.requires_grad_(False)
        prefixes = ['dynamics_predictor.dynamics_head.', 'dynamics_predictor.skip_film_',
                    'dynamics_predictor.robot_film_', 'scene_feature_encoder.scene_proj.']
        if scope=='decoder':
            prefixes.append('dynamics_predictor.predictor_model.dec.dec0.')
        self.trainable = {name:param for name,param in self.model.named_parameters() if any(name.startswith(p) for p in prefixes)}
        if not self.trainable or (scope=='decoder' and not any('.dec.dec0.' in n for n in self.trainable)):
            raise RuntimeError(f'Unable to find PointWorld {scope} parameters')
        for param in self.trainable.values():
            param.requires_grad_(True)
        self.info.update(domain=self.domain,scope=scope,trainable_parameters=sum(p.numel() for p in self.trainable.values()))

    def prepare(self,example):
        tensor = self.tensor
        base = tensor(example['base'])
        rotation,position = base[:3,:3],base[:3,3]
        scene = (tensor(example['points'])-position)@rotation
        robot = (tensor(example['robot'])-position)@rotation
        shift = torch.cat([scene,robot[0]]).mean(0)
        scene,robot = scene-shift,robot-shift
        normals = tensor(example['normals'])@rotation
        colors = tensor(example['colors'])/255.
        robot_normals = (tensor(example['robot_normals'])@rotation).expand(*robot.shape)
        distances = torch.cdist(scene[None].expand(11,-1,-1),robot).amin(-1).T
        opens = torch.zeros((11,self.gripper_dims),device=self.device)
        raw = torch.cat([scene,colors,normals,opens.flatten()[None].expand(len(scene),-1),distances],-1)[None]
        velocity,acceleration = derivatives(robot[None])
        robot_features = torch.cat([robot,robot.new_tensor([1.,0.,1.]).expand(*robot.shape),robot_normals,
                                    opens[:,None].expand(-1,robot.shape[1],-1),velocity[0],acceleration[0]],-1)
        world = torch.eye(4,device=self.device)
        world[:3,:3],world[:3,3] = rotation,position+rotation@shift
        cameras = {}
        for index,(rgb,depth,k,e) in enumerate(zip(example['view_rgb'],example['view_depth'],example['view_k'],example['view_e'])):
            e = np.vstack([e,[0,0,0,1]])
            cameras[f'cam{index}'] = dict(rgb=tensor(rgb,torch.uint8)[None],depth=tensor(depth)[None],
                                         intrinsic=tensor(k)[None],extrinsic=(tensor(e)@world)[None])
        exists = torch.ones((1,len(scene)),device=self.device,dtype=torch.bool)
        self.model._current_domain_indices = torch.tensor([self.model._domain_to_index[self.domain]],device=self.device)
        encoder = self.model.scene_feature_encoder
        with torch.no_grad():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                image = encoder.scene_encoder(scene[None],exists,cameras).float()
            features = torch.cat([encoder.scene_encoder_norm(image),
                                  encoder.scene_raw_norm(encoder.scene_raw_feat_proj(self.model.normalize_scene_features(raw)))],-1)
        encoded = encoder.scene_proj(features)
        data = dict(scene_flows=scene[None,None],scene_features=raw[:,None],scene_exists=exists[:,None],
                    robot_flows=robot[None],robot_features=robot_features[None],__domain__=[self.domain],
                    robot_exists=torch.ones((1,*robot.shape[:2]),device=self.device,dtype=torch.bool))
        flow = tensor(example['point_flow'])
        flow = torch.where(flow.norm(dim=-1,keepdim=True)<1e-6,0.,flow)
        return data,encoded,flow[None]@rotation,tensor(example['labels'],torch.long)

    def predict_example(self,example):
        inputs,encoded,target,labels = self.prepare(example)
        result = self.model(inputs,training=False,encoded_scene_feat0=encoded)
        if result['_has_nan_outputs']:
            raise RuntimeError('Nonfinite PointWorld output')
        return result['scene_relative'][:,1:],target[:,1:],labels


def weighted_huber(prediction,exact,labels):
    movement = exact.norm(dim=-1)
    object_mask = labels>=0
    # Keep positive mass on stationary objects even in clips with moving actors.
    weights = torch.where(object_mask,1.+5.*torch.sigmoid((movement-.002)/.001),.12)
    error = F.huber_loss(prediction*1000.,exact*1000.,reduction='none',delta=3.).mean(-1)
    return (error*weights).sum()/weights.sum()


@torch.no_grad()
def evaluate(adapter,examples):
    # PTv3 randomizes serialization even in eval mode. Pair both checkpoints
    # on the same permutations and restore the RNG for training afterward.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(7331)
        return evaluate_pairs(adapter,examples)


def evaluate_pairs(adapter,examples):
    # Aggregate by point-time count, separately for each physical label class.
    sums = {}
    for path in examples:
        with np.load(path,allow_pickle=False) as data:
            prediction,exact,labels = adapter.predict_example(data)
            epe = (prediction-exact).norm(dim=-1)*1000.
            movement = exact.norm(dim=-1)
            object_mask = (labels>=0).expand_as(epe)
            for name,mask in [
                ('object',object_mask),('moving',object_mask&(movement>=.002)),
                ('fine_motion',object_mask&(movement>=.001)&(movement<=.010)),
                ('stationary_object',object_mask&(movement<.0005)),
                ('untouched',object_mask & ~torch.isin(labels,torch.tensor(np.flatnonzero(data['contacts'].any(axis=(0,2))),device=labels.device))),
                ('collision_recipient', (labels==1).expand_as(epe)&(str(data['kind'])=='chain')),
            ]:
                total,count = sums.get(name,(0.,0))
                sums[name] = total+float(epe[mask].sum()),count+int(mask.sum())
    return dict(clips=len(examples),**{name:dict(epe_mm=total/count if count else None,point_timesteps=count)
                                       for name,(total,count) in sums.items()})


def save_delta(adapter,checkpoint,output):
    state = {name:p.detach().cpu() for name,p in adapter.trainable.items()}
    temporary = output.with_suffix('.tmp')
    torch.save(dict(base_checkpoint=Path(checkpoint).name,domain=adapter.domain,parameters=state),temporary)
    temporary.replace(output)


def load_delta(adapter,path):
    saved = torch.load(path,map_location='cpu',weights_only=True)
    if not saved['parameters'].keys() <= dict(adapter.model.named_parameters()).keys():
        raise ValueError(f'Parameter delta incompatible with selected base model: {path}')
    with torch.no_grad():
        model_params = dict(adapter.model.named_parameters())
        for name,param in saved['parameters'].items():
            model_params[name].copy_(param)


def main():
    root = Path.home()/'pointworld-robotwin'
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=root/'checkpoints/large-droid+behavior/model-best.pt')
    parser.add_argument('--source',type=Path,default=root/'PointWorld-runtime')
    parser.add_argument('--initial-delta',type=Path)
    parser.add_argument('--replay-probability',type=float,default=.30)
    parser.add_argument('--fine-weight',type=float,default=0.)
    parser.add_argument('--scope',choices=['head','decoder'],default='decoder')
    parser.add_argument('--steps',type=int,default=120)
    parser.add_argument('--accumulate',type=int,default=2)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--eval-every',type=int,default=30)
    parser.add_argument('--max-eval',type=int,default=0)
    parser.add_argument('--seed',type=int,default=481)
    args = parser.parse_args()
    splits = read_examples(args.dataset)
    if not all(splits.values()):
        parser.error('Dataset needs train, validation, and entirely unseen shape examples')
    if args.steps<1 or args.accumulate<1 or args.eval_every<1 or not 0<=args.replay_probability<=1 or args.fine_weight<0:
        parser.error('Training steps, accumulation and evaluation interval must be positive')
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train = splits['train']
    replay = read_examples(args.replay)['train'] if args.replay else []
    if args.max_eval:
        for split in ['validation','unseen']:
            splits[split] = rng.sample(splits[split], min(args.max_eval,len(splits[split])))
    args.output.mkdir(parents=True,exist_ok=True)
    adapter = Adapter(args.source,args.checkpoint,args.output,args.scope)
    if args.initial_delta:
        load_delta(adapter,args.initial_delta)
    optimizer = torch.optim.AdamW(adapter.trainable.values(),lr=args.lr,weight_decay=.01)
    metadata = dict(settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    model=adapter.info,split_counts={k:len(v) for k,v in splits.items()},replay_train_clips=len(replay),
                    objective='movement-weighted Huber (3 mm delta); no aleatoric loss; stationary-object weight floor')
    (args.output/'config.json').write_text(json.dumps(metadata,indent=2))
    started = time.monotonic()
    def run_eval(step,log):
        values = evaluate(adapter,splits['validation'])
        row = dict(step=step,split='validation',metrics=values)
        print('VALIDATION',json.dumps(row),flush=True)
        log.write(json.dumps(row)+'\n'); log.flush()
        return values
    with (args.output/'metrics.jsonl').open('w') as log:
        initial_validation = run_eval(0,log)
        replay_examples = read_examples(args.replay)['validation'] if replay else []
        replay_before = evaluate(adapter,replay_examples) if replay else None
        def selection(values,replay_values):
            objective = values['object']['epe_mm']
            return objective+args.fine_weight*replay_values['fine_motion']['epe_mm'] if replay_values else objective
        best,best_step = selection(initial_validation,replay_before),0
        save_delta(adapter,args.checkpoint,args.output/'best.pt')
        initial_unseen = evaluate(adapter,splits['unseen'])
        order=[]
        for step in range(1,args.steps+1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.
            for _ in range(args.accumulate):
                if replay and rng.random()<args.replay_probability:
                    path = rng.choice(replay)
                else:
                    if not order:
                        order=train.copy(); rng.shuffle(order)
                    path=order.pop()
                with np.load(path,allow_pickle=False) as example:
                    prediction,exact,labels = adapter.predict_example(example)
                loss = weighted_huber(prediction,exact,labels)
                if args.fine_weight:
                    movement = exact.norm(dim=-1)
                    fine = (labels>=0)&(movement>=.001)&(movement<=.010)
                    if fine.any():
                        loss += .35*F.huber_loss(prediction[fine]*1000.,exact[fine]*1000.,delta=3.)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite supervised loss')
                (loss/args.accumulate).backward()
                step_loss += float(loss.detach())/args.accumulate
            norm = torch.nn.utils.clip_grad_norm_(adapter.trainable.values(),1.,error_if_nonfinite=True)
            optimizer.step()
            row = dict(step=step,loss=step_loss,grad_norm=float(norm),elapsed_s=time.monotonic()-started)
            log.write(json.dumps(row)+'\n'); log.flush()
            print('UPDATE',json.dumps(row),flush=True)
            if step%args.eval_every==0 or step==args.steps:
                validation = run_eval(step,log)
                replay_result = evaluate(adapter,replay_examples) if replay and args.fine_weight else replay_before
                score = selection(validation,replay_result)
                if score<best:
                    best,best_step=score,step
                    save_delta(adapter,args.checkpoint,args.output/'best.pt')
    load_delta(adapter,args.output/'best.pt')
    result = dict(status='completed',updates=args.steps,best_step=best_step,initial_validation=initial_validation,
                  initial_unseen=initial_unseen,final_validation=evaluate(adapter,splits['validation']),
                  final_unseen=evaluate(adapter,splits['unseen']),initial_replay_validation=replay_before,
                  final_replay_validation=evaluate(adapter,replay_examples) if replay else None,
                  peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
                  elapsed_s=time.monotonic()-started)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))
    print('TRAINING_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
