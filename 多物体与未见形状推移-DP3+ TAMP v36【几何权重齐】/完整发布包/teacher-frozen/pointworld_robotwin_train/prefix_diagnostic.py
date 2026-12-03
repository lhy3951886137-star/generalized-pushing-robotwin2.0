"""Compare physically executed MPC prefixes with their horizon-level rankings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pointworld_robotwin_train.shared_transitions import geometry, pose, quality
from pointworld_robotwin_v2.geometry import Pose


def diagnose(replay,trials):
    rows=[]
    files=sorted(replay.rglob('online-*.pt'))
    assert files
    for file in files:
        data=torch.load(file,map_location='cpu',weights_only=True)
        assert 'requested_commands' in data, 'Legacy replay lacks requested execution lengths; use a newer physical export'
        seed=data['seed']
        assert data['shape']=='T' and not data['clutter']
        goal=Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
        geom=geometry('T')
        samples=geom.samples[::max(1,len(geom.samples)//128)]
        matches=list(trials.rglob(f'T-{seed}/steps.jsonl'))
        assert len(matches)==1,(seed,matches)
        history=[json.loads(line) for line in matches[0].read_text().splitlines()]
        assert len(history)==len(data['chosen'])
        for step,record in enumerate(history):
            initial=pose(data['poses'][step,0].numpy())
            before=quality(data['poses'][step,0].numpy(),goal,'T')[0]
            lo,hi=map(int,data['offsets'][step:step+2]); chosen=int(data['chosen'][step])
            assert lo<=chosen<hi
            valid=data['branch_valid'][lo:hi].numpy()
            costs=data['branch_cost'][lo:hi].numpy()
            coverage=data['branch_overlap'][lo:hi].numpy()
            actual=data['body_poses'][lo:hi,0].numpy()
            motion=np.array([np.linalg.norm(pose(matrix).world(samples)-initial.world(samples),axis=1).mean()*1000 for matrix in actual])
            requested=data['requested_commands'][lo:hi].numpy()
            assert np.all(requested<=6) and requested.min()>0
            index=chosen-lo
            np.testing.assert_allclose(actual[index],data['poses'][step+1,0].numpy(),atol=1e-6,rtol=0)
            valid_costs=costs[valid]
            full=record['plan']['selected'].get('predicted_coverage')
            observed=record['plan']['observed_pose']
            estimated=Pose(np.asarray(observed['xy']),observed['yaw'])
            estimated_coverage=float(geom.contains(estimated.local(goal.world(geom.samples))).mean())
            scores=data['mppi_scores'][lo:hi].numpy()
            truth_best=int(np.flatnonzero(valid)[valid_costs.argmin()]) if valid.any() else None
            model_best=int(np.flatnonzero(valid)[scores[valid].argmin()]) if valid.any() else None
            rows.append(dict(seed=seed,replan=step+1,precision=record['plan']['precision_phase'],
                initial_actual_coverage=before,initial_observed_coverage=estimated_coverage,
                actual_selected_prefix_coverage=float(coverage[index]),
                selected_prefix_coverage_gain=float(coverage[index]-before),
                selected_point_motion_mm=float(motion[index]),
                selected_full_horizon_predicted_coverage=full,
                selected_is_hold=record['plan'].get('selected_is_hold'),
                prefix_commands=int(requested[index]),branches=hi-lo,valid_branches=int(valid.sum()),
                moving_valid_branches=int((valid&(motion>.5)).sum()),
                improving_valid_branches=int((valid&(coverage>before+.005)).sum()),
                best_valid_prefix_coverage=float(coverage[valid].max()) if valid.any() else None,
                selected_prefix_regret=float(costs[index]-valid_costs.min()) if valid.any() and valid[index] else None,
                model_winner_prefix_regret=float(costs[model_best]-valid_costs.min()) if model_best is not None else None,
                model_and_physics_winner_agree=model_best==truth_best if truth_best is not None else None,
                horizon_gain_without_prefix_gain=bool(full is not None and full>estimated_coverage+.02 and coverage[index]<=before+.005)))
    def summarize(items):
        regrets=[r['selected_prefix_regret'] for r in items if r['selected_prefix_regret'] is not None]
        return dict(steps=len(items),selected_hold_steps=sum(r['selected_is_hold'] is True for r in items),
            no_moving_prefix_candidates=sum(r['moving_valid_branches']==0 for r in items),
            no_improving_prefix_candidates=sum(r['improving_valid_branches']==0 for r in items),
            selected_no_gain_despite_improving_candidate=sum(r['improving_valid_branches']>0 and r['selected_prefix_coverage_gain']<=.005 for r in items),
            horizon_gain_without_prefix_gain=sum(r['horizon_gain_without_prefix_gain'] for r in items),
            mean_selected_prefix_regret=float(np.mean(regrets)) if regrets else None)
    return dict(episodes=len(files),all_steps=summarize(rows),
        near_goal_steps=summarize([r for r in rows if .8<=r['initial_actual_coverage']<.9]),rows=rows,
        limitation='Simulator state is diagnostic truth only. Prefix cost uses torque teacher physical scoring, not the identical full-horizon MPPI objective. No improving prefix does not prove that a non-monotonic reposition is useless; no measured motion does not prove absence of contact.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--trials',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=diagnose(args.replay,args.trials)
    from pointworld_robotwin_train.train_shared_heads import write_json
    write_json(args.output,result)
    print('PHYSICAL_PREFIX_DIAGNOSTIC',json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__': main()
