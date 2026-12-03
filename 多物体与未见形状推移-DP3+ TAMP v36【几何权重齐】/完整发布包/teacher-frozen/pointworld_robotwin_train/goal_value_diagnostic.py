"""Measure raw and goal-anchored terminal values on held-out physical branches."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from pointworld_robotwin_train.affordance import local_features
from pointworld_robotwin_train.shared_heads import SharedHeads
from pointworld_robotwin_train.shared_transitions import episode, geometry, state, validation_episode
from pointworld_robotwin_train.shape_spectrum import register_shapes
from pointworld_robotwin_v2.geometry import Pose, rotation, wrap


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--head',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=64)
    args=p.parse_args()
    register_shapes()
    saved=torch.load(args.head,map_location='cpu',weights_only=True)
    model=SharedHeads().eval()
    model.load_state_dict(saved['model'])
    files=sorted(path for path in args.cache.rglob('success-*.pt') if validation_episode(int(path.stem.split('-')[-1])))
    rows=[]
    for file in random.Random(61129).sample(files,min(args.episodes,len(files))):
        data=episode(str(file))
        index=max(0,len(data['chosen'])-1)
        current=state(data,index)
        matrix=data['poses'][index,0].numpy()
        pose=Pose(matrix[:2,3],float(np.arctan2(matrix[1,0],matrix[0,0])))
        goal=Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
        cloud=data['cloud'][index].numpy().copy()
        cloud[:,:2]=goal.world(pose.local(cloud[:,:2]))
        cloud[:,3:5]=cloud[:,3:5]@rotation(float(wrap(goal.yaw-pose.yaw))).T
        geom=geometry(data['shape'])
        template=geom.samples[np.linspace(0,len(geom.samples)-1,128,dtype=int)]
        fields=local_features(cloud,goal.world(template),data['tip'][index].numpy(),goal,goal)
        reference=(current[0],*(torch.from_numpy(item) for item in fields))
        with torch.no_grad():
            raw=model.terminal_cost(*(item[None] for item in current),uncertainty_weight=.25)
            at_goal=model.terminal_cost(*(item[None] for item in reference),uncertainty_weight=.25)
        assert torch.isfinite(raw).all() and torch.isfinite(at_goal).all()
        adjusted=float((raw-at_goal).clamp_min(0)[0])
        rows.append(dict(seed=data['seed'],raw=float(raw[0]),raw_at_goal=float(at_goal[0]),
                         anchored=adjusted,goal_anchored=max(0.,float(at_goal[0]-at_goal[0]))))
    result=dict(episodes=len(rows),raw_goal_mean=float(np.mean([row['raw_at_goal'] for row in rows])),
                raw_mean=float(np.mean([row['raw'] for row in rows])),
                anchored_mean=float(np.mean([row['anchored'] for row in rows])),
                clipped_nonterminal=sum(row['anchored']==0 for row in rows),
                maximum_anchored_goal=max(row['goal_anchored'] for row in rows),
                head_step=saved['step'],rows=rows)
    temporary=args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(args.output)
    print('GOAL_VALUE_DIAGNOSTIC',{key:value for key,value in result.items() if key!='rows'},flush=True)


if __name__=='__main__':
    main()
