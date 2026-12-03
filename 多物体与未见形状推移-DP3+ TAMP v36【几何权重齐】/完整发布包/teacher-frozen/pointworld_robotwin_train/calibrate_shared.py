"""Choose terminal-value scales on episode-disjoint physical branch validation."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from pointworld_robotwin_train.shared_heads import SharedHeads
from pointworld_robotwin_train.shared_transitions import branch_state, episode, validation_episode
from pointworld_robotwin_train.shape_spectrum import register_shapes


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--head',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=128)
    p.add_argument('--specialist-manifest',type=Path)
    args=p.parse_args()
    register_shapes()
    saved=torch.load(args.head,map_location='cpu',weights_only=True)
    contract=saved['contract']
    model=SharedHeads(contract['feature_dim'],contract['critics']).eval()
    model.load_state_dict(saved['model'])
    files=sorted(file for file in args.cache.rglob('success-*.pt') if validation_episode(int(file.stem.split('-')[-1])))
    if args.specialist_manifest:
        manifest=json.loads(args.specialist_manifest.read_text())
        assert manifest['shape']=='T' and manifest['single_object'] and manifest['audit']=='passed'
        assert saved['contract']['manifest_sha256']==__import__('hashlib').sha256(args.specialist_manifest.read_bytes()).hexdigest()
        allowed={args.cache/row for row in manifest['files']}
        files=[file for file in files if file in allowed]
    rng=random.Random(77328)
    files=rng.sample(files,min(len(files),args.episodes))
    assert files
    grid={alpha:[] for alpha in (.25,.5,1.)}
    per_state=[]
    for file in files:
        data=episode(str(file))
        step=rng.randrange(len(data['chosen']))
        lo,hi=map(int,data['offsets'][step:step+2])
        indices=list(range(lo,hi))
        inputs=[branch_state(data,step,index) for index in indices]
        packed=tuple(torch.stack(items) for items in zip(*inputs))
        with torch.inference_mode():
            value=model(*packed)[1]
        assert torch.isfinite(value).all(), 'Nonfinite critic value during calibration'
        means,std=value.mean(-1).numpy(),value.std(-1,unbiased=False).numpy()
        cost=data['branch_cost'][lo:hi].numpy()
        valid=data['branch_valid'][lo:hi].numpy()
        if valid.sum()<2 or np.ptp(cost[valid])<.01:
            continue
        truth=np.where(valid,cost,np.inf)
        # Fit terminal ordering alone before comparing the complete MPC policy.
        # This calibration uses exact branch endpoints, never held-out rollout seeds.
        for alpha in grid:
            score=means+alpha*std
            score=np.where(valid,score,np.inf)
            winner=int(np.argmin(score))
            grid[alpha].append(float(truth[winner]-truth.min()))
        per_state.append(dict(seed=data['seed'],step=step,branches=hi-lo))
    assert per_state
    # Scale is not identifiable from ordering alone. Retain the conservative
    # fixed scale .75 and calibrate only uncertainty using regret.
    scores=[dict(value_scale=.75,uncertainty=alpha,regret=float(np.mean(values))) for alpha,values in grid.items()]
    selected=min(scores,key=lambda row:(row['regret'],row['uncertainty']))
    result=dict(selected=selected,scores=scores,states=per_state,head_step=saved['step'],
                encoder_delta_sha256=contract['encoder_delta_sha256'],
                limitation='Ordering uses exact branch endpoints. Value scale .75 is fixed; complete closed-loop benefit remains unmeasured.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pending=args.output.with_suffix('.tmp')
    pending.write_text(json.dumps(result,indent=2))
    pending.replace(args.output)
    print('CALIBRATED',selected,len(per_state),flush=True)


if __name__=='__main__':
    main()
