"""Audit unsuccessful pilot seeds against the matching physics Oracle runs."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np


def read_steps(folder):
    return [json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]


def diagnose(root):
    pilot = json.loads((root/'comparison.json').read_text())['variants']['pog-value']
    rows = []
    for group in ('t-first','t-retest'):
        for trial in pilot[group]['rows']:
            if trial['success']:
                continue
            seed = trial['seed']
            prefix = f'T-{seed}'
            history = read_steps(root/'pog-value'/group/prefix)
            oracle = read_steps(root/'oracle'/str(seed)/prefix)
            initial = np.random.default_rng(seed)
            initial.uniform(-.045,.045)
            initial.uniform(-.10,-.075)
            yaw = initial.uniform(-.30,.30)
            initial.uniform(-.035,.035)
            initial.uniform(.058,.09)
            goal_yaw = yaw+initial.uniform(-.35,.35)
            last_yaw = trial['actual']['yaw']
            yaw_error = abs(math.degrees(math.atan2(math.sin(last_yaw-goal_yaw),math.cos(last_yaw-goal_yaw))))
            cov15 = max(step['metrics']['coverage'] for step in history[:15])
            oracle_end = oracle[-1]['metrics']
            rows.append(dict(seed=seed,status=trial['status'],coverage_by_15=cov15,coverage=trial['coverage'],
                 best_coverage=max(step['metrics']['coverage'] for step in history),position_mm=trial['position_mm'],
                 yaw_error_deg=yaw_error,initial_yaw_error_deg=abs(math.degrees(goal_yaw-yaw)),
                 oracle_success=oracle_end['success'],oracle_coverage=oracle_end['coverage'],
                 mean_commands_first_10=mean(step['executed'] for step in history[:10]),
                 prior_candidates=sum(step['plan']['refinements'][0].get('prior_candidates',0) for step in history)))
    assert len(rows)==11
    return dict(rows=rows,oracle_rescued=sum(row['oracle_success'] for row in rows),
                reached_80pct_by_15=sum(row['coverage_by_15']>=.8 for row in rows),
                reached_80pct_at_any_step=sum(row['best_coverage']>=.8 for row in rows),
                final_yaw_above_45=sum(row['yaw_error_deg']>45 for row in rows),
                oracle_failed_in_80_to_90=sum(not row['oracle_success'] and .8<=row['oracle_coverage']<.9 for row in rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    print(json.dumps(diagnose(parser.parse_args().root),indent=2))
