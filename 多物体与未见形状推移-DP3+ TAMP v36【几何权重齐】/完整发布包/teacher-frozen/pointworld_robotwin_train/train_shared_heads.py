"""Train local Gaussian proposals with multi-step TD and paired cost critics."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from pointworld_robotwin_train.affordance import action_sigma
from pointworld_robotwin_train.shared_heads import SharedHeads
from pointworld_robotwin_train.shared_transitions import sample, specialist_batch, stack, validation_episode
from pointworld_robotwin_train.shape_spectrum import register_shapes


def loss(model,target,rows,device,bootstrap_mask=True):
    if any('supervision' in row for row in rows):
        assert all(row['supervision'] in ('success','physical_negative') for row in rows)
        assert sum(row['supervision']=='success' for row in rows)*5>=3*len(rows)
        assert all(row['episode_success'] for row in rows)
    current = stack(rows,'current',device)
    prediction,value = model(*current)
    with torch.no_grad():
        next_value = target(*stack(rows,'future',device))[1]
        cost = torch.tensor([row['td'] for row in rows],device=device)[:,None]
        discount = torch.tensor([row['bootstrap'] for row in rows],device=device)[:,None]
        desired = cost+discount*next_value
    td = F.smooth_l1_loss(value,desired,reduction='none',beta=.2)
    success_slots = torch.tensor([row.get('supervision','success')=='success' for row in rows],device=device)
    negative_slots = torch.tensor([row.get('supervision','physical_negative')=='physical_negative' for row in rows],device=device)
    mask = (torch.rand_like(value)<.8).float() if bootstrap_mask else torch.ones_like(value)
    mask = mask*success_slots[:,None]
    temporal = (td*mask).sum()/mask.sum().clamp_min(1)
    mc = torch.tensor([row['mc'] for row in rows],device=device)
    monte_carlo = F.smooth_l1_loss(value[success_slots],mc[success_slots,None].expand(-1,value.shape[1]),beta=.2)
    preferred = model(*stack(rows,'preferred',device))[1]
    alternative = model(*stack(rows,'alternative',device))[1]
    margin = torch.tensor([row['margin'] for row in rows],device=device)[:,None]
    valid_pair = torch.tensor([row['preference'] for row in rows],device=device)&negative_slots
    preference = F.relu(margin+preferred-alternative)
    preference = preference[valid_pair].mean() if valid_pair.any() else value.sum()*0
    terminals = torch.tensor([row['branch_terminal'] for row in rows],device=device)&negative_slots
    target_boundary = torch.tensor([row['branch_terminal_cost'] for row in rows],device=device)
    boundary = F.smooth_l1_loss(alternative[terminals],target_boundary[terminals,None].expand(-1,value.shape[1]),beta=.2) if terminals.any() else value.sum()*0
    valid_action = torch.tensor([row['action_valid'] for row in rows],device=device)&success_slots
    ids = torch.tensor([row['contact'] for row in rows],device=device)
    action_targets = torch.as_tensor(np.stack([row['actions'] for row in rows]),device=device)
    policy = prediction.sum()*0
    if valid_action.any():
        chosen = prediction[valid_action,ids[valid_action],1:]
        actions = action_targets[valid_action]
        contact = F.cross_entropy(prediction[valid_action,:,0],ids[valid_action])
        direction = (1-F.cosine_similarity(chosen[:,:2],actions[:,:2])).mean()
        error = chosen[:,2:22]-actions[:,2:]
        sigma = action_sigma(chosen[:,22:])
        gaussian = (.5*(error/sigma).square()+sigma.log()).mean()
        regression = F.smooth_l1_loss(error,torch.zeros_like(error),beta=.03)
        policy = .4*contact+.2*direction+2*regression+.05*gaussian
    total = temporal+.3*monte_carlo+.5*preference+.5*boundary+policy
    return total,dict(td=float(temporal.detach()),mc=float(monte_carlo.detach()),
                      preference=float(preference.detach()),terminal=float(boundary.detach()),
                      policy=float(policy.detach()),valid_actions=int(valid_action.sum()),
                      pairs=int(valid_pair.sum()),terminal_branches=int(terminals.sum()),
                      on_policy_samples=sum(row['on_policy'] for row in rows),
                      success_supervision_samples=int(success_slots.sum()),
                      physical_negative_supervision_samples=int(negative_slots.sum()),
                      unsuccessful_episode_samples=sum(not row['episode_success'] for row in rows))


def atomic_save(path,data):
    temporary = path.with_suffix('.pending')
    torch.save(data,temporary)
    temporary.replace(path)


def write_json(path,data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2))
    temporary.replace(path)


@torch.no_grad()
def evaluate(model,target,files,device,limit=128,specialist=False):
    rng = random.Random(37291)
    rows = ([row for _ in range(max(1,limit//16)) for row in specialist_batch(files,rng,16)]
            if specialist else [sample(file,rng) for file in rng.sample(files,min(len(files),limit))])
    values = []
    training = model.training
    model.eval()  # Feature dropout is a training-only regularizer.
    try:
        for offset in range(0,len(rows),16):
            value,stats = loss(model,target,rows[offset:offset+16],device,bootstrap_mask=False)
            values.append(dict(total=float(value),**stats))
    finally:
        model.train(training)
    return {key:float(np.mean([row[key] for row in values])) for key in values[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=30000)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--save-every',type=int,default=250)
    p.add_argument('--eval-every',type=int,default=1000)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--online-cache',type=Path)
    p.add_argument('--initial-head',type=Path)
    p.add_argument('--specialist-manifest',type=Path,help='Audited single-T <=20-step successes; enforces 60/40 supervision')
    p.add_argument('--feature-dropout',type=float,default=0.,help='Dropout on embedded frozen features, training only')
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--lr-final',type=float,help='Cosine decay target over --updates; constant rate when omitted')
    p.add_argument('--eval-rows',type=int,default=128,help='Validation rows used for checkpoint selection')
    args = p.parse_args()
    if not 0<=args.feature_dropout<1 or args.weight_decay<0 or args.lr<=0 or args.eval_rows<16:
        p.error('Invalid regularization or validation settings')
    if args.lr_final is not None and not 0<args.lr_final<=args.lr:
        p.error('--lr-final must be positive and no larger than --lr')
    recipe = dict(feature_dropout=args.feature_dropout,weight_decay=args.weight_decay,lr=args.lr,
                  lr_final=args.lr_final,eval_rows=args.eval_rows)
    default_recipe = recipe==dict(feature_dropout=0.,weight_decay=.01,lr=2e-4,lr_final=None,eval_rows=128)
    register_shapes()
    all_files = sorted(args.cache.rglob('success-*.pt'))
    files = all_files
    manifest = None
    if args.specialist_manifest:
        assert not args.online_cache, 'T specialist excludes the old mixed on-policy pool'
        manifest = json.loads(args.specialist_manifest.read_text())
        assert manifest['shape']=='T' and manifest['single_object'] and manifest['audit']=='passed'
        assert manifest['max_replans']==20 and args.batch_size>=5
        files = [args.cache/row for row in manifest['files']]
        assert len(files)==len(set(files)) and set(files).issubset(set(all_files))
    train = [file for file in files if not validation_episode(int(file.stem.split('-')[-1]))]
    validation = [file for file in files if validation_episode(int(file.stem.split('-')[-1]))]
    online_files = sorted(args.online_cache.rglob('online-*.pt')) if args.online_cache else []
    online_train = [file for file in online_files if not validation_episode(int(file.stem.split('-')[-1]))]
    online_validation = [file for file in online_files if validation_episode(int(file.stem.split('-')[-1]))]
    if args.online_cache:
        assert online_train,'No on-policy training episodes'
    if args.smoke:
        assert train
    else:
        summary = json.loads((args.cache.parent/'summary.json').read_text())
        assert summary['episodes']==len(all_files)==20000 and validation
    args.output.mkdir(parents=True,exist_ok=True)
    contracts = [json.loads(file.read_text()) for file in sorted(args.cache.glob('*/encoder-contract.json'))]
    assert contracts and len({row['delta_sha256'] for row in contracts})==1
    assert all(row['frozen'] is True for row in contracts), '4A feature encoder must be frozen'
    sha = contracts[0]['delta_sha256']
    protected = set(range(510000,510010))|set(range(530000,530010))|set(range(511000,511010))
    online_seeds = set()
    for file in online_files:
        replay = torch.load(file,map_location='cpu',weights_only=True)
        assert replay['encoder_delta_sha256']==sha, 'Online replay encoder fingerprint differs'
        seed = int(replay['seed'])
        assert seed not in protected and seed not in online_seeds, 'Evaluation or duplicated seed in online replay'
        online_seeds.add(seed)
    contract = dict(feature_dim=256,critics=3,gamma=.98,n_step=3,encoder_delta_sha256=sha,
                    train_episodes=len(train),validation_episodes=len(validation))
    if manifest:
        assert manifest['encoder_delta_sha256']==sha
        assert all(int(file.stem.split('-')[-1]) not in protected for file in files)
        contract.update(specialist='single_object_T',encoder_frozen=True,
                        trainable_modules=['SharedHeads'],minimum_success_fraction=.6,
                        maximum_physical_negative_fraction=.4,
                        manifest_sha256=hashlib.sha256(args.specialist_manifest.read_bytes()).hexdigest())
    if args.online_cache:
        contract.update(online_train_episodes=len(online_train),online_validation_episodes=len(online_validation),
                        online_source=str(args.online_cache.resolve()))
    if not default_recipe:
        # Earlier runs keep their exact contract. A changed recipe, including the
        # schedule length, can never silently resume another run's checkpoint.
        contract.update(recipe=dict(recipe,scheduled_updates=args.updates))
    path = args.output/'contract.json'
    if path.exists():
        assert json.loads(path.read_text())==contract
    else:
        write_json(path,contract)
    device = 'cuda'
    torch.manual_seed(5723)
    model = SharedHeads(feature_dropout=args.feature_dropout).to(device)
    if args.initial_head:
        initial = torch.load(args.initial_head,map_location=device,weights_only=True)
        assert initial['contract']['encoder_delta_sha256']==sha
        model.load_state_dict(initial['model'])
    target = copy.deepcopy(model).eval()
    target.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    latest = args.output/'latest.pt'
    start,best_score = 0,float('inf')
    if latest.exists():
        saved = torch.load(latest,map_location=device,weights_only=True)
        assert saved['contract']==contract
        model.load_state_dict(saved['model'])
        target.load_state_dict(saved['target'])
        optimizer.load_state_dict(saved['optimizer'])
        start,best_score = saved['step'],saved['best_score']
        history = args.output/'updates.jsonl'
        if history.exists():
            # An interrupted run may have logged updates after its last atomic
            # checkpoint. They are recomputed, so drop them to keep one row per step.
            lines = [line for line in history.read_text().splitlines() if line.strip()]
            kept = [line for line in lines if json.loads(line)['step']<=start]
            if len(kept)!=len(lines):
                pending = history.with_suffix('.tmp')
                pending.write_text(''.join(line+'\n' for line in kept))
                pending.replace(history)
    started = time.monotonic()
    with (args.output/'updates.jsonl').open('a') as log:
        for step in range(start+1,args.updates+1):
            rng = random.Random(99127+step)
            torch.manual_seed(71100+step)
            if manifest:
                rows = specialist_batch(train,rng,args.batch_size)
            else:
                number = args.batch_size//2 if online_train else 0
                selected = rng.choices(train,k=args.batch_size-number)
                selected += rng.choices(online_train,k=number)
                rows = [sample(file,rng) for file in selected]
            assert all(not validation_episode(row['seed']) for row in rows)
            value,stats = loss(model,target,rows,device)
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if args.lr_final is not None:
                # A function of the step alone, so a resumed run follows the same schedule.
                rate = args.lr_final+.5*(args.lr-args.lr_final)*(1+math.cos(math.pi*(step-1)/max(1,args.updates-1)))
                for group in optimizer.param_groups:
                    group['lr'] = rate
                stats['lr'] = rate
            optimizer.step()
            with torch.no_grad():
                for parameter,online in zip(target.parameters(),model.parameters()):
                    parameter.lerp_(online,.005)
            record = dict(step=step,total=float(value.detach()),norm=float(norm),
                          elapsed_s=time.monotonic()-started,**stats)
            log.write(json.dumps(record)+'\n')
            log.flush()
            if step%100==0 or args.smoke:
                print('SHARED_UPDATE',json.dumps(record),flush=True)
            if validation and (step%args.eval_every==0 or step==args.updates):
                measured = evaluate(model,target,validation,device,limit=args.eval_rows,specialist=bool(manifest))
                if online_validation:
                    measured['online'] = evaluate(model,target,online_validation,device)
                write_json(args.output/f'validation-{step:05d}.json',measured)
                if measured['total']<best_score:
                    best_score = measured['total']
                    atomic_save(args.output/'best.pt',dict(model=model.state_dict(),step=step,contract=contract))
            elif args.smoke:
                atomic_save(args.output/'best.pt',dict(model=model.state_dict(),step=step,contract=contract))
            if step%args.save_every==0 or step%args.eval_every==0 or step==args.updates:
                atomic_save(latest,dict(model=model.state_dict(),target=target.state_dict(),
                            optimizer=optimizer.state_dict(),step=step,best_score=best_score,contract=contract))
                write_json(args.output/'progress.json',dict(step=step,best_score=best_score,**contract))
    write_json(args.output/'summary.json',dict(status='complete',updates=args.updates,best_score=best_score,**contract))


if __name__=='__main__':
    main()
