"""Summarize on-policy replay quality without changing collection or targets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from pointworld_robotwin_train.shared_transitions import quality
from pointworld_robotwin_train.shape_spectrum import register_shapes
from pointworld_robotwin_v2.geometry import Pose


def summarize(folder,limit):
    files=sorted(folder.rglob('online-*.pt'))
    if limit and len(files)>limit:
        files=[files[i] for i in np.linspace(0,len(files)-1,limit,dtype=int)]
    rows=[]
    totals=Counter()
    shapes=Counter()
    for file in files:
        data=torch.load(file,map_location='cpu',weights_only=True)
        goal=Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
        poses=data['poses'][:,0].numpy()
        coverage=[quality(matrix,goal,data['shape'])[0] for matrix in poses]
        choice=data['chosen']
        valid=data['branch_valid']
        costs=data['branch_cost']
        predicted=data['mppi_scores']
        frames=[]
        for step,(low,high) in enumerate(zip(data['offsets'][:-1],data['offsets'][1:])):
            lo,hi=int(low),int(high)
            good=valid[lo:hi]
            candidate=costs[lo:hi]
            predicted_cost=predicted[lo:hi]
            regret=None
            if good.any():
                best=candidate[good].min()
                selected=int(choice[step])-lo
                regret=float(candidate[selected]-best)
                predicted_winner=int(predicted_cost.argmin())
                totals['predicted_winner_invalid']+=not bool(good[predicted_winner])
            weights=data['expert_weights'][lo:hi]
            entropy=float(-(weights[weights>0]*weights[weights>0].log()).sum())
            totals['states']+=1
            totals['no_valid_branch']+=not bool(good.any())
            totals['no_observed_progress']+=coverage[step+1]-coverage[step]<.005
            totals['stationary_object']+=float(np.linalg.norm(poses[step+1,:2,3]-poses[step,:2,3]))<.001
            frames.append(dict(regret=regret,elite_entropy=entropy,branches=hi-lo))
        rows.append(dict(seed=data['seed'],shape=data['shape'],success=data['success'],steps=len(choice),
                         final_coverage=data['coverage'],best_coverage=max(coverage),
                         reached_80pct_by_15=max(coverage[:16])>=.8,
                         physical_commands=int(data['executed'].sum()),frames=frames))
        shapes[data['shape']]+=1
    regrets=[frame['regret'] for row in rows for frame in row['frames'] if frame['regret'] is not None]
    return dict(episodes=len(rows),successes=sum(row['success'] for row in rows),shapes=dict(shapes),
                counters=dict(totals),mean_physical_regret=float(np.mean(regrets)) if regrets else None,
                failed_after_80pct_by_15=sum(not row['success'] and row['reached_80pct_by_15'] for row in rows),
                rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=128)
    args=p.parse_args()
    register_shapes()
    result=summarize(args.source,args.limit)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(args.output)
    print('ONLINE_QUALITY',{key:value for key,value in result.items() if key not in {'rows'}},flush=True)
