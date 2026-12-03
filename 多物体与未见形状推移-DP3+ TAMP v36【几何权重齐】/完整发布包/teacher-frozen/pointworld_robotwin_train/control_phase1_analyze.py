"""Summarize complete Phase1 physical evidence without changing experiments."""
import argparse,json,statistics
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    gate=json.loads((r/'phase1-gate.json').read_text())
    replay=json.loads((r/'replay/comparison.json').read_text())
    oracle=json.loads((r/'oracle/summary.json').read_text())
    entries=[];times=[];servo_steps=hold_steps=near_steps=0
    for row in sorted(oracle['rows'],key=lambda x:x['seed']):
        logs=[json.loads(s) for s in (r/f"oracle/{row['seed']}/T-{row['seed']}/steps.jsonl").read_text().splitlines()]
        for step in logs:
            plan=step['plan'];times.append(plan['planning_seconds'])
            servo_steps+=int(plan['selected'].get('servo_candidate',False))
            hold_steps+=int(plan['selected_is_hold'])
            assert plan['selected']['contact_weight']==0. and plan['selected']['auxiliary_contact_cost'] is None
            near_steps+=int(plan['precision_phase'])
        entries.append({k:row[k] for k in ['seed','success','status','steps','commands','coverage']})
    result={'phase1_gate':gate,'replay_original_successes':replay['original']['successes'],
        'replay_new_rate_successes':replay['student-rate']['successes'],
        'oracle_successes':oracle['successes'],'oracle_episodes':len(entries),'software_errors':oracle['errors'],
        'mean_replans_all':statistics.mean(x['steps'] for x in entries),
        'mean_successful_replans':statistics.mean(x['steps'] for x in entries if x['success']) if any(x['success'] for x in entries) else None,
        'mean_commands_all':statistics.mean(x['commands'] for x in entries),
        'median_planning_seconds':statistics.median(times),'precision_steps':near_steps,
        'selected_servo_steps':servo_steps,'selected_hold_steps':hold_steps,'rows':entries,
        'interpretation':'Privileged physical control diagnostic; student formal score remains5/20. New settings include search,step caps,execution length,servo proposals,prefix scoring,pure physical score andsettle changes together. Not a single-factor causal ablation.',
        'replay_limit':'Faithful old path replay can consume the entire120-command budget. Path completion and new replanning ability are distinct; retain failed replay gate rather than claiming it passed.'}
    (r/'diagnosis.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
