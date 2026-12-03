"""Restartable two-GPU paired training with fixed evaluation before promotion."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from pointworld_robotwin_train.finetune import load_delta, save_delta
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.official_replay import replay_loss
from pointworld_robotwin_train.ranking import choice_costs, evaluate as evaluate_single_chunk, rank_stats
from pointworld_robotwin_train.scale_rollout import TwoChunkModel, loss
from pointworld_robotwin_train.shape_spectrum import register_shapes


def write_json(path,data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2))
    temporary.replace(path)


def shuffled_file(files,position,seed):
    epoch,index = divmod(position,len(files))
    order = random.Random(seed+epoch).sample(range(len(files)),len(files))
    return files[order[index]]


def banks(root,split):
    return sorted((root/'banks'/split).glob('bank-*.npz'))


@torch.no_grad()
def evaluate(model,files,geometry_cache):
    rows = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(987887)
        for path in files:
            with np.load(path,allow_pickle=False) as source:
                bank = dict(source)
            shape = str(bank['shape'])
            if shape not in geometry_cache:
                geometry_cache[shape] = Geometry(shape)
            geom = geometry_cache[shape]
            if np.ptp(bank['costs'])<.015:
                continue
            predicted,actual,fine,total = [],[],[],0
            for index in range(0,len(bank['paths']),4):
                selector = np.arange(index,min(index+4,len(bank['paths'])))
                estimate,exact,labels,_,rotation,_ = model.sequence(bank,selector,0.)
                mask = labels==0
                predicted.extend((estimate[:,-1,mask]@rotation.T).cpu().numpy())
                error = (estimate[:,:,mask]-exact[:,:,mask]).norm(dim=-1)*1000.
                movement = exact[:,:,mask].norm(dim=-1)
                small = (movement>=.001)&(movement<=.010)
                actual.append(float(error.mean()))
                if small.any():
                    fine.append(float(error[small].mean()))
                total+=len(selector)
            scores = choice_costs(bank,np.asarray(predicted),geom)
            record = dict(file=path.name,shape=shape,branches=total,**rank_stats(scores,bank['costs']),epe_mm=float(np.mean(actual)))
            if fine:
                record['fine_epe_mm'] = float(np.mean(fine))
            rows.append(record)
    if not rows:
        raise ValueError('No validation states have distinguishable candidate costs')
    metrics = ['spearman','regret','elite_regret','epe_mm','fine_epe_mm']
    result = {key:float(np.mean([r[key] for r in rows if key in r])) for key in metrics if any(key in r for r in rows)}
    return dict(banks=len(rows),available_banks=len(files),**result,rows=rows)


def update_pair(model,file,rng,step,geometry_cache,fully_autoregressive=False):
    with np.load(file,allow_pickle=False) as bank:
        shape = str(bank['shape'])
        if shape not in geometry_cache:
            geometry_cache[shape] = Geometry(shape)
        truth = bank['costs']
        ranked = np.argsort(truth)
        if step%3==0:
            selected = [int(ranked[0]),int(rng.choice(ranked[1:5]))]
        elif step%3==1:
            selected = [int(rng.choice(ranked[:5])),int(rng.choice(ranked[5:]))]
        else:
            selected = rng.sample(range(len(ranked)),2)
        teacher = 0. if fully_autoregressive else max(.05,.90*(1.-step/3500))
        estimate = model.sequence(bank,selected,teacher)
        return loss(bank,selected,estimate,geometry_cache[shape]),teacher


def persist(path,model,optimizer,state):
    temporary = path.with_suffix('.pending')
    torch.save(dict(**state,weights={k:v.detach().cpu() for k,v in model.trainable.items()},optimizer=optimizer.state_dict()),temporary)
    temporary.replace(path)


def restore(path,model,optimizer):
    state = torch.load(path,map_location=model.device,weights_only=True)
    with torch.no_grad():
        for name,param in model.trainable.items():
            param.copy_(state['weights'][name])
    optimizer.load_state_dict(state['optimizer'])
    return {k:v for k,v in state.items() if k not in {'weights','optimizer'}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--updates',type=int,default=9000)
    p.add_argument('--eval-every',type=int,default=500)
    p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    work = Path.home()/'pointworld-robotwin'
    register_shapes()
    local = int(os.environ.get('LOCAL_RANK','0'))
    world_size = int(os.environ.get('WORLD_SIZE','1'))
    torch.cuda.set_device(local)
    if world_size>1:
        # The other worker waits while rank zero evaluates the full fixed banks.
        dist.init_process_group('nccl',timeout=timedelta(hours=2))
    rank = dist.get_rank() if world_size>1 else 0
    train = banks(args.root,'train')
    validation = banks(args.root,'validation')
    test = banks(args.root,'test')
    legacy_test = [] if args.smoke else sorted((work/'datasets/counterfactual-v1-316000').glob('bank-*.npz'))
    replay = sorted(args.replay.rglob('batch-*.pt'))
    if not args.smoke:
        assert len(train)>=5000 and len(validation)==120 and len(test)==180
        assert len(replay)>=5000 and {path.parent.parent.name for path in replay}>={'droid','behavior'}
        assert len(legacy_test)==20, 'Previous artificial-perturbation test must remain available'
    assert train and validation and replay
    args.output.mkdir(parents=True,exist_ok=True)
    checkpoint = work/'checkpoints/large-droid+behavior/model-best.pt'
    torch.manual_seed(9753)
    model = TwoChunkModel(work/'PointWorld-runtime',checkpoint,args.output/f'worker-{rank}','decoder')
    shallow = model.configure_shallow()
    optimizer = torch.optim.AdamW([{'params':[p for name,p in model.trainable.items() if name not in shallow],'lr':1e-5},
                                  {'params':list(shallow.values()),'lr':1e-6}],weight_decay=.01)
    cache = {}
    latest = args.output/'latest.pt'
    state = dict(step=0,sim_updates=0,replay_updates=0,best_step=0,best_score=[float('inf'),float('inf')])
    if rank==0:
        if not (args.output/'original-validation.json').exists():
            baseline = evaluate(model,validation,cache)
            write_json(args.output/'original-validation.json',baseline)
            print('ORIGINAL_VALIDATION',json.dumps({k:v for k,v in baseline.items() if k!='rows'}),flush=True)
        if test and not (args.output/'original-test.json').exists():
            write_json(args.output/'original-test.json',evaluate(model,test,cache))
        if legacy_test and not (args.output/'original-test-legacy.json').exists():
            write_json(args.output/'original-test-legacy.json',evaluate_single_chunk(model,legacy_test))
    if world_size>1:
        dist.barrier()
    if latest.exists():
        state = restore(latest,model,optimizer)
    started = time.monotonic()
    log = (args.output/'updates.jsonl').open('a') if rank==0 else None
    for step in range(state['step']+1,args.updates+1):
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(700000+step*5+rank)
        rng = random.Random(6300+step*3+rank)
        is_replay = (step%10 in {2,5,8}) or (args.smoke and step%2==0)
        if is_replay:
            file = shuffled_file(replay,state['replay_updates']*world_size+rank,7300)
            value = replay_loss(model,file)
            component = dict(source='official',file=file.name)
            state['replay_updates']+=1
        else:
            file = shuffled_file(train,state['sim_updates']*world_size+rank,8310)
            (value,component),teacher = update_pair(model,file,rng,step,cache,args.smoke)
            component.update(source='robopair',teacher_probability=teacher,file=file.name)
            state['sim_updates']+=1
        value.backward()
        if world_size>1:
            for param in model.trainable.values():
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
                dist.all_reduce(param.grad)
                param.grad.div_(world_size)
        norm = torch.nn.utils.clip_grad_norm_(model.trainable.values(),1.,error_if_nonfinite=True)
        optimizer.step()
        state['step']=step
        if rank==0:
            row = dict(step=step,loss=float(value.detach()),norm=float(norm),wall_s=time.monotonic()-started,
                       gpu_gib=torch.cuda.max_memory_allocated()/1024**3,**component)
            log.write(json.dumps(row)+'\n'); log.flush()
            if step%10==0 or args.smoke:
                print('UPDATE',json.dumps(row),flush=True)
            if step%args.eval_every==0 or step==args.updates:
                checked = evaluate(model,validation,cache)
                score = [checked['elite_regret'],checked['regret']]
                write_json(args.output/f'validation-{step:05d}.json',checked)
                if score<state['best_score']:
                    state.update(best_step=step,best_score=score)
                    save_delta(model,checkpoint,args.output/'best.pt')
                print('VALIDATION',step,json.dumps({k:v for k,v in checked.items() if k!='rows'}),flush=True)
            if step%args.save_every==0 or step%args.eval_every==0 or step==args.updates:
                persist(latest,model,optimizer,state)
                write_json(args.output/'progress.json',state)
        if world_size>1 and (step%args.eval_every==0 or step==args.updates):
            dist.barrier()
    if rank==0:
        log.close()
        load_delta(model,args.output/'best.pt')
        result = dict(**state,status='complete',world_size=world_size,train_banks=len(train),replay_clips=len(replay),
                      shallow_params=sum(p.numel() for p in shallow.values()),
                      trainable_params=sum(p.numel() for p in model.trainable.values()))
        if test:
            result['selected_test'] = evaluate(model,test,cache)
        if legacy_test:
            result['selected_test_legacy'] = evaluate_single_chunk(model,legacy_test)
        write_json(args.output/'summary.json',result)
    if world_size>1:
        dist.barrier()
        dist.destroy_process_group()


if __name__=='__main__':
    main()
