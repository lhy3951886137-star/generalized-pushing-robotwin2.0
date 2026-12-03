"""Diagnostic upper bound using GT prefix potentials; never a deployed policy."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pointworld_robotwin_train.shared_transitions import geometry, pose, quality
from pointworld_robotwin_v2.geometry import Pose, wrap


def potential(matrix,goal,shape):
    current=pose(matrix)
    coverage=quality(matrix,goal,shape)[0]
    order=geometry(shape).symmetry
    yaw=abs(float(wrap((current.yaw-goal.yaw)*order)))/order
    return 5*float(np.linalg.norm(current.xy-goal.xy))+.60*yaw+.70*(1-coverage)


def analyze(folder):
    rows=[]
    for file in sorted(folder.rglob('online-*.pt')):
        data=torch.load(file,map_location='cpu',weights_only=True)
        goal=Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
        for step,choice in enumerate(data['chosen']):
            matrix=data['poses'][step,0].numpy()
            before=quality(matrix,goal,data['shape'])[0]
            if not .8<=before<.9: continue
            lo,hi=map(int,data['offsets'][step:step+2]); chosen=int(choice)-lo
            valid=data['branch_valid'][lo:hi].numpy()
            if not valid.any(): continue
            scores=data['mppi_scores'][lo:hi].numpy()
            coverage=data['branch_overlap'][lo:hi].numpy()
            delta=np.array([potential(end,goal,data['shape'])-potential(matrix,goal,data['shape'])
                            for end in data['body_poses'][lo:hi,0].numpy()])
            # Use the same GT validity filter for both diagnostic selections.
            baseline=int(np.argmin(np.where(valid,scores,np.inf)))
            adjusted=int(np.argmin(np.where(valid,scores+delta,np.inf)))
            rows.append(dict(seed=data['seed'],replan=step+1,initial_coverage=before,
                actual_selected_gain=float(coverage[chosen]-before),
                valid_baseline_gain=float(coverage[baseline]-before),
                oracle_prefix_gain=float(coverage[adjusted]-before),
                changed=adjusted!=baseline,
                baseline_potential_delta=float(delta[baseline]),
                adjusted_potential_delta=float(delta[adjusted])))
    assert rows
    return dict(near_goal_steps=len(rows),changed_choices=sum(r['changed'] for r in rows),
        baseline_improving_choices=sum(r['valid_baseline_gain']>.005 for r in rows),
        oracle_prefix_improving_choices=sum(r['oracle_prefix_gain']>.005 for r in rows),
        baseline_mean_coverage_gain=float(np.mean([r['valid_baseline_gain'] for r in rows])),
        oracle_prefix_mean_coverage_gain=float(np.mean([r['oracle_prefix_gain'] for r in rows])),rows=rows,
        limitation='GT-only reranking of a fixed recorded candidate pool with coefficient1; not executable observation-only control and not closed-loop success. Both selections use actual prefix validity, so neither is an exact replay of all planner decisions. A neural estimate may not realize this benefit.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=analyze(args.replay)
    from pointworld_robotwin_train.train_shared_heads import write_json
    write_json(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__': main()
