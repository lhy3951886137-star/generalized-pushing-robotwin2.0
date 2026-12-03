"""Choose a model on validation banks and audit the paired 20-replan gate."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(path)


def choose(sources,output):
    items = []
    for folder in sources:
        info = read(folder/'summary.json')
        score = info['final_validation']
        items.append(dict(folder=str(folder),best_step=info['best_step'],elite_regret=score['elite_regret'],regret=score['regret']))
    selected = min(items,key=lambda item:(item['elite_regret'],item['regret'],item['folder']))
    result = dict(selected=selected,alternatives=items,rule='validation elite regret, then winner regret')
    write(output,result)
    return Path(selected['folder'])/'best.pt'


def analyze(folder):
    info = read(folder/'summary.json')
    rows = info['rows']
    assert len(rows)==10 and info['max_replans']==20,(folder,'unfinished or invalid gate')
    latency, wall, pose_error = [],[],[]
    stalled_runs = 0
    for row in rows:
        path = folder/f"{row['shape']}-{row['seed']}"/'steps.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        assert len(records)==row['steps'] and sum(item['executed'] for item in records)==row['commands']
        assert bool(row['success'])==bool(records and records[-1]['metrics']['success'])
        latency.extend(item['plan']['planning_seconds']+item.get('transfer_seconds',0) for item in records)
        wall.extend(item['wall_s'] for item in records)
        consecutive = 0
        stalled = False
        for previous,current in zip(records,records[1:]):
            old_xy = previous['metrics']['actual']['xy']
            new_xy = current['metrics']['actual']['xy']
            estimated_xy = current['plan']['observed_pose']['xy']
            pose_error.append(math.dist(old_xy,estimated_xy)*1000)
            if math.dist(old_xy,new_xy)<.001 and abs(previous['metrics']['coverage']-current['metrics']['coverage'])<.01:
                consecutive+=1
            else:
                consecutive=0
            stalled |= consecutive>=3
        stalled_runs += stalled
    success = [row for row in rows if row['success']]
    successful_mean = mean(row['steps'] for row in success) if success else None
    return dict(rows=rows,seeds=[r['seed'] for r in rows],successes=len(success),success_rate=len(success)/10,
                mean_successful_replans=successful_mean,mean_replans_counting_failures_as_20=mean(r['steps'] if r['success'] else 20 for r in rows),
                mean_final_coverage=mean(r.get('coverage',0.) for r in rows),
                median_plan_seconds=median(latency) if latency else None,median_full_loop_seconds=median(wall) if wall else None,
                median_observed_pose_error_mm=median(pose_error) if pose_error else None,three_step_stall_episodes=stalled_runs,
                statuses=dict(Counter(r['status'] for r in rows)),
                transfer_successes=sum(r.get('transfer_successes',0) for r in rows),
                transfer_fallbacks=sum(r.get('transfer_fallbacks',0) for r in rows),
                passes=bool(len(success)>=8 and successful_mean is not None and successful_mean<18))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='task',required=True)
    select = sub.add_parser('select')
    select.add_argument('--training',type=Path,nargs='+',required=True)
    select.add_argument('--output',type=Path,required=True)
    audit = sub.add_parser('audit')
    audit.add_argument('--results',type=Path,required=True)
    audit.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    if args.task=='select':
        print(choose(args.training,args.output),flush=True)
    else:
        all_sets = {}
        for shape in ['t','trap']:
            base = analyze(args.results/f'counterfactual-base-{shape}')
            new = analyze(args.results/f'counterfactual-candidate-{shape}')
            assert base['seeds']==new['seeds']
            all_sets[shape] = dict(baseline=base,candidate=new)
            weight_folder = args.results/f'counterfactual-weight-{shape}'
            if weight_folder.exists():
                weights = analyze(weight_folder)
                assert base['seeds']==weights['seeds']
                all_sets[shape]['weights_only'] = weights
        result = dict(pass_gate=all(s['candidate']['passes'] for s in all_sets.values()),shapes=all_sets,
                      rule='each shape must pass >=8/10 and successful mean <18 in at most 20 replans')
        write(args.output,result)
        for shape,sides in all_sets.items():
            for label,data in sides.items():
                print(shape,label,data['successes'],data['mean_successful_replans'],data['median_plan_seconds'],data['statuses'])
        print('GATE_PASS',result['pass_gate'],flush=True)


if __name__=='__main__':
    main()
