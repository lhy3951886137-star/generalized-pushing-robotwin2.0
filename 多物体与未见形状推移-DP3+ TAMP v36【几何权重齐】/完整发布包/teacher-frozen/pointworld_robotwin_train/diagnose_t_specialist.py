"""Describe fixed-seed T failure stages without treating heuristics as causes."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np


def original_goal(seed):
    """Reconstruct only the unchanged, single-object benchmark initial sampler."""
    rng=np.random.default_rng(seed)
    xy=np.array([rng.uniform(-.045,.045),rng.uniform(-.10,-.075)])
    yaw=float(rng.uniform(-.30,.30))
    goal_xy=np.array([xy[0]+rng.uniform(-.035,.035),rng.uniform(.058,.09)])
    return goal_xy,float(yaw+rng.uniform(-.35,.35))


def diagnose(evaluation):
    rows=[]
    for group,first in (('t-first',510000),('t-retest',530000)):
        folder=evaluation/group
        settings=json.loads((folder/'benchmark-settings.json').read_text())
        assert settings['shapes']==['T'] and not settings.get('clutter',False)
        assert settings['replans']==20 and settings['episodes_per_shape']==10
        summary=json.loads((folder/'summary.json').read_text())
        trials=summary['rows']
        assert len(trials)==10 and {r['seed'] for r in trials}==set(range(first,first+10))
        for trial in trials:
            path=folder/f"T-{trial['seed']}"/'steps.jsonl'
            steps=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            assert len(steps)==trial['steps']
            assert sum(s['executed'] for s in steps)==trial['commands']
            goal_xy,goal_yaw=original_goal(trial['seed'])
            last=trial.get('actual')
            yaw_error=None
            if last:
                distance=math.dist(goal_xy,last['xy'])*1000
                assert abs(distance-trial['position_mm'])<.01, 'Goal reconstruction differs from actual benchmark'
                difference=last['yaw']-goal_yaw
                yaw_error=abs(math.degrees(math.atan2(math.sin(difference),math.cos(difference))))
            coverage=[s['metrics']['coverage'] for s in steps]
            final=coverage[-1] if coverage else None
            best=max(coverage) if coverage else None
            by15=max(coverage[:15]) if coverage else None
            stalls=sum(math.dist(a['metrics']['actual']['xy'],b['metrics']['actual']['xy'])<.001
                       and abs(a['metrics']['coverage']-b['metrics']['coverage'])<.01
                       for a,b in zip(steps,steps[1:]))
            if trial['status']=='error': stage='software_error'
            elif trial['success']: stage='success'
            elif trial['status']=='tracking_failure': stage='tracking_failure'
            elif yaw_error is not None and yaw_error>45: stage='large_final_yaw'
            elif by15 is not None and by15>=.8: stage='near_goal_by_15_not_finished'
            elif best is not None and best>=.8 and final<.8: stage='lost_coverage_after_reaching_80pct'
            elif final is not None and final>=.8: stage='late_near_goal_not_finished'
            else: stage='insufficient_progress'
            fit=[s['plan']['observed_pose']['fit_error_m']*1000 for s in steps if 'observed_pose' in s['plan']]
            rows.append(dict(seed=trial['seed'],group=group,status=trial['status'],success=trial['success'],
                stage=stage,replans=trial['steps'],commands=trial['commands'],final_coverage=final,
                best_coverage=best,coverage_by_15=by15,final_yaw_error_deg=yaw_error,
                stalled_step_pairs=stalls,mean_commands_first_10=mean(s['executed'] for s in steps[:10]) if steps else None,
                median_observed_fit_mm=median(fit) if fit else None))
    return dict(episodes=len(rows),successes=sum(r['success'] for r in rows),
                stages=dict(Counter(r['stage'] for r in rows)),rows=rows,
                limitation='Descriptive failure stages, not proven causal diagnoses. Software errors are separate from physical failures. Goal reconstruction is checked against recorded position error. No new rollout or training was performed.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=diagnose(args.evaluation)
    from pointworld_robotwin_train.train_shared_heads import write_json
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,result)
    print('T_FAILURE_STAGES',result['stages'],flush=True)


if __name__=='__main__': main()
