"""Summarize end-of-trial stalls and executed recovery actions from a completed suite."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from pointworld_dp3.common import atomic


def trace_diagnostics(steps, single):
    previous = {}
    tail = Counter()
    longest = Counter()
    recoveries = Counter()
    zero_actions = 0
    for step in steps:
        zero_actions += not step['executed']
        if single:
            actor = step.get('student') or {}
            if actor.get('pinch_rescue') or actor.get('rank') == -3:
                recoveries['pinch'] += bool(step['executed'])
            elif actor.get('deadlock_recovery'):
                mode = 'fine_micro' if actor.get('fine_micro_atomic') else 'deadlock'
                recoveries[mode] += bool(step['executed'])
            pose = step.get('metrics', {}).get('actual')
            if not pose:
                continue
            idx = 0
            current = (pose['xy'], pose['yaw'])
            prior = previous.get(idx)
            stalled = (prior is not None and math.dist(current[0], prior[0]) < .002
                       and abs(math.remainder(current[1] - prior[1], math.tau)) < .03)
        else:
            idx = step['active_object']
            mode = step.get('recovery_mode')
            if mode or step.get('used_micro'):
                recoveries[mode or 'micro'] += bool(step['executed'])
            current = step['coverage']
            prior = previous.get(idx)
            stalled = prior is not None and abs(current - prior) < .005 and not step['completed']
        previous[idx] = current
        tail[idx] = tail[idx] + 1 if stalled else 0
        longest[idx] = max(longest[idx], tail[idx])

    return dict(zero_command_steps=zero_actions, longest_plateau=max(longest.values(), default=0),
                terminal_plateau=max(tail.values(), default=0), recovery_steps=dict(recoveries))


def trial_paths(stage, tag, case):
    rollouts = stage / 'rollouts'
    if case['kind'] == 'multi':
        return (rollouts / tag).glob('*/trial.json')
    if case['mode'] == 'normal':
        return (rollouts / 'single-normal' / case['shape']).glob('*/*/trial.json')
    return (rollouts / 'single-random' / tag / case['shape']).glob('*/*/trial.json')


def diagnose(stage):
    report = json.loads((stage / 'reports/push-t-suite.json').read_text())
    if report['phase'] != 'complete':
        raise ValueError('Run must complete before diagnostics')
    groups = {}
    for tag, case in report['plan'].items():
        single = case['kind'] == 'single'
        expected_sha = '+'.join(report['weights'][member]['sha256'] for member in case['policy'])
        rows = []
        for path in trial_paths(stage, tag, case):
            trial = json.loads(path.read_text())
            if trial['policy_sha256'] != expected_sha:
                raise ValueError(f'Checkpoint hash mismatch for {tag}, seed {trial["seed"]}')
            trace = path.with_name('steps.jsonl')
            steps = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()] if trace.is_file() else []
            diag = trace_diagnostics(steps, single)
            diag.update(seed=trial['seed'], status=trial['status'], trace_steps=len(steps),
                        success=trial['success' if single else 'all_success'])
            if single:
                diag.update(coverage=trial.get('coverage'), position_mm=trial.get('position_mm'))
            else:
                diag.update(shapes=trial['shapes'], coverage=trial['per_object_coverage'],
                            bystander_events=trial['bystander_disturbances_over_10mm'])
            rows.append(diag)
        if sorted(row['seed'] for row in rows) != sorted(case['seeds']):
            raise ValueError(f'Trial identity mismatch in {tag}')
        failures = [row for row in rows if not row['success']]
        groups[tag] = dict(
            episodes=len(rows), failures=len(failures),
            failures_with_zero_command_steps=sum(row['zero_command_steps'] > 0 for row in failures),
            failures_with_terminal_plateau=sum(row['terminal_plateau'] >= 5 for row in failures),
            failures_after_recovery=sum(any(row['recovery_steps'].values()) for row in failures),
            trials=sorted(rows, key=lambda row: row['seed']),
        )
    return dict(single_plateau='Consecutive pose deltas <2 mm and <0.03 rad',
                multi_plateau='Consecutive same-object coverage deltas <0.005 while incomplete',
                terminal_plateau_minimum=5, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    atomic(args.output, diagnose(args.stage))


if __name__ == '__main__':
    main()
