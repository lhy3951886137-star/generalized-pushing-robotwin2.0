"""Paired inference arms for the already-running bounded pilot supervisor."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def dispatch_pair():
    args = sys.argv[1:]
    if '--flow-policy' not in args or '--flow-mode' in args:
        return
    # The running parent already invokes the benchmark once per10-seed group.
    # Explicit child modes avoid recursion and share weights, seeds and budget.
    output = Path(args[args.index('--output')+1])
    codes = []
    for mode in ('direct', 'ranked'):
        child = list(args)
        destination = output.parent.parent/'evaluation-direct'/output.name if mode == 'direct' else output
        child[child.index('--output')+1] = str(destination)
        code = subprocess.call([sys.executable, '-m', 'pointworld_robotwin_train.benchmark',
                                *child, '--flow-mode', mode])
        if code not in (0, 75):
            raise SystemExit(code)
        codes.append(code)
    raise SystemExit(75 if 75 in codes else 0)


def summarize(root):
    expected = set(range(510000, 510010)) | set(range(530000, 530010))
    groups = {}
    for mode, folder in [('direct','evaluation-direct'), ('ranked','evaluation')]:
        trials = list((root/folder).glob('*/T-*/trial.json'))
        rows = [json.loads(path.read_text()) for path in trials]
        if len(rows) != 20 or {x['seed'] for x in rows} != expected:
            raise ValueError('Both inference arms need the complete original20 seeds')
        hashes = set()
        for path in trials:
            lines = [json.loads(x) for x in (path.parent/'steps.jsonl').read_text().splitlines() if x.strip()]
            hashes.update(x['plan']['flow_checkpoint_sha256'] for x in lines)
            if any(x['plan']['flow_diagnostics']['world_model_goal_sorting'] != (mode == 'ranked') for x in lines):
                raise ValueError('Inference arm selection provenance mismatch')
        groups[mode] = dict(episodes=20,successes=sum(bool(x['success']) for x in rows),
                            errors=sum(x['status']=='error' for x in rows),checkpoint_sha256=sorted(hashes),
                            seeds=sorted(expected),rows=rows)
    hashes = groups['direct']['checkpoint_sha256']
    if len(hashes)!=1 or hashes!=groups['ranked']['checkpoint_sha256']:
        raise ValueError('The comparison must use the same trained checkpoint')
    clean = [mode for mode,g in groups.items() if not g['errors']]
    winner = max(clean,key=lambda mode:groups[mode]['successes']) if clean else None
    score = groups[winner]['successes'] if winner else 0
    errors = sum(g['errors'] for g in groups.values())
    passed = score>=14 and errors==0
    needs_dagger = bool(winner and errors==0 and 11<=score<=14)
    return dict(schema='paired_flow_original20_v1',groups=groups,selected_mode=winner,
        successes=score,episodes=20,errors=errors,passed=passed,needs_dagger=needs_dagger,
        expansion_allowed=passed and not needs_dagger and all(g['errors']==0 for g in groups.values()),
        comparison_delta_direct_minus_ranked=groups['direct']['successes']-groups['ranked']['successes'],
        interpretation='paired20 is a diagnostic comparison, not a proof of generalization',
        dagger_plan=dict(conditional_on_score=[11,14],fresh_rollout_episodes=600,
            rollout_seed_start=78000000,correction='one actually executed teacher prefix from student stagnation/failure state',
            exact_simulator_state_restoration_required=True,protected20_and_archive8_excluded=True,
            original_pilot_replay_fraction=.75,finetune_steps=5000,
            objective='strengthen singleT before expansion; improvement is unverified',
            implementation_state='requires_live_state_restore_and_command_recording_validation_before_launch'))


def finalize(root):
    result = summarize(root)
    (root/'paired-gate.json').write_text(json.dumps(result,indent=2))
    if result['needs_dagger']:
        state='paired_evaluation_complete_dagger_required_before_expansion'
    elif result['expansion_allowed']:
        state='paired_student_passed14_ready_for_expansion_implementation'
    else:
        state='paired_student_not_qualified_no_expansion'
    (root/'state').write_text(state+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        import fcntl
        deadline=time.monotonic()+72*3600
        while not (a.root/'evaluation/gate.json').exists():
            state=(a.root/'state').read_text().strip()
            if state.startswith('failed') or 'no_pilot_or_training' in state:
                raise RuntimeError('Parent pipeline stopped: '+state)
            if time.monotonic()>deadline:raise TimeoutError('Bounded experiment wait exceeded72h')
            time.sleep(20)
        # Parent writes its legacy state immediately after its gate. Wait for
        # the existing supervisor lock to release before publishing paired truth.
        with (a.root/'lock').open('a') as lock:
            while True:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic()>deadline:raise TimeoutError('Parent supervisor did not exit')
                    time.sleep(2)
    result=finalize(a.root)
    print(json.dumps({k:v for k,v in result.items() if k!='groups'}),flush=True)


if __name__=='__main__':main()
