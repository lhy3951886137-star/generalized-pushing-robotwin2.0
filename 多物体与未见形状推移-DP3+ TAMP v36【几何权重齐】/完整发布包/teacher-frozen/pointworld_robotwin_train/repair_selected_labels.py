"""Preserve original replays and relabel selected actions with live execution facts."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.shape_spectrum import register_shapes
from pointworld_robotwin_v2.geometry import Pose, wrap


def repair(folder):
    backup=folder.parent/'before-selected-label-repair'
    backup.mkdir(exist_ok=True)
    report=backup/'manifest.json'
    records=json.loads(report.read_text()) if report.exists() else []
    known={row['file'] for row in records}
    by_file={row['file']:row for row in records}
    def persist():
        pending=report.with_suffix('.tmp')
        pending.write_text(json.dumps(records,indent=2))
        pending.replace(report)
    changed=0
    for path in sorted(folder.rglob('online-*.pt')):
        data=torch.load(path,map_location='cpu',weights_only=True)
        repeated=data['body_poses'][data['chosen']].clone()
        actual=data['poses'][1:]
        relative=str(path.relative_to(folder))
        if torch.equal(repeated,actual):
            if relative in by_file and not by_file[relative].get('applied',True):
                assert (backup/path.relative_to(folder)).is_file()
                by_file[relative]['applied']=True
                persist()
            continue
        assert not data['clutter'],'Historical clutter replays require actual drift recapture'
        original=backup/path.relative_to(folder)
        original.parent.mkdir(parents=True,exist_ok=True)
        if not original.exists():
            copying=original.with_suffix('.copying')
            shutil.copy2(path,copying)
            copying.replace(original)
        position=float((repeated[:,:,:3,3]-actual[:,:,:3,3]).norm(dim=-1).max())
        if relative not in known:
            entry=dict(file=relative,maximum_repeat_position_error_mm=1000*position,applied=False)
            records.append(entry)
            by_file[relative]=entry
            known.add(relative)
        persist()
        geometry=Geometry(data['shape'])
        goal=Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
        requested=data.get('requested_commands',data['commands']).clone()
        for step,selected in enumerate(data['chosen']):
            index=int(selected)
            lo,hi=map(int,data['offsets'][step:step+2])
            matrix=actual[step,0].numpy()
            pose=Pose(matrix[:2,3],float(np.arctan2(matrix[1,0],matrix[0,0])))
            coverage=float(geometry.contains(pose.local(goal.world(geometry.samples))).mean())
            count=int(data['executed'][step])
            valid=bool(data['branch_valid'][index]) and count==int(requested[index]) and abs(float(matrix[2,3])-.755)<=.014
            error=abs(float(wrap((pose.yaw-goal.yaw)*geometry.symmetry)))/geometry.symmetry
            distance=float(np.linalg.norm(pose.xy-goal.xy))
            bound=max(abs(pose.xy[0])-.185,0)+max(abs(pose.xy[1])-.145,0)
            cost=5.5*distance+.28*error+12*bound+.30*(1-coverage)+.0015*count+(0 if valid else 3)
            if valid and coverage>=.9 and abs(float(matrix[2,3])-.755)<.01:
                cost-=2
            data['body_poses'][index]=actual[step]
            data['commands'][index]=count
            data['branch_valid'][index]=valid
            data['branch_cost'][index]=cost
            data['branch_overlap'][index]=coverage
            costs,valids=data['branch_cost'][lo:hi],data['branch_valid'][lo:hi]
            data['negative'][lo:hi]=~valids|(costs>costs.min()+.035)
            weights=torch.zeros_like(data['expert_weights'][lo:hi])
            if valids.any():
                best=costs[valids].min()
                eligible=valids&(costs<=best+.15)
                weights[eligible]=torch.exp(-(costs[eligible]-best)/.07).float()
                weights/=weights.sum()
            data['expert_weights'][lo:hi]=weights
        data['selected_repeat_position_error_mm']=1000*position
        pending=path.with_suffix('.repaired')
        torch.save(data,pending)
        pending.replace(path)
        changed+=1
        by_file[relative]['applied']=True
        persist()
    persist()
    return dict(changed=changed,originals_retained=len(records))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args()
    register_shapes()
    print('SELECTED_LABEL_REPAIR',repair(args.source),flush=True)
