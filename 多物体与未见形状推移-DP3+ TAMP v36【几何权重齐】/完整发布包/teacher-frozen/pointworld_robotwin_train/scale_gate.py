"""Evaluate the user's 4A or 4B gates on frozen paired rollouts."""
import argparse
import json
from pathlib import Path

from pointworld_robotwin_train.rank_gate import analyze, write


def read(path):
    return json.loads(path.read_text())


def compare_rank(original,selected):
    assert [r['file'] for r in original['rows']]==[r['file'] for r in selected['rows']]
    metrics = ('spearman','regret','elite_regret')
    passed = (selected['spearman']>original['spearman'] and
              selected['regret']<original['regret'] and selected['elite_regret']<original['elite_regret'])
    return dict(pass_rank=passed,original={k:original[k] for k in metrics},
                selected={k:selected[k] for k in metrics},banks=selected['banks'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['4A','4B'],default='4A')
    args = p.parse_args()
    root = args.root
    if args.stage=='4A':
        training = root/'training'
        summary = read(training/'summary.json')
        current = compare_rank(read(training/'original-test.json'),summary['selected_test'])
        legacy = compare_rank(read(training/'original-test-legacy.json'),summary['selected_test_legacy'])
        result = dict(rank_pass=current['pass_rank'] and legacy['pass_rank'],rank_two_chunk=current,
                      rank_previous_perturbations=legacy)
        shapes = ('T','trapezoid')
        minimum = 6
    else:
        result = dict(rank_pass=True)
        shapes = ('T','trapezoid','hold_U')
        minimum = 8
    details = {}
    for shape in shapes:
        base = analyze(root/'gates'/f'{args.stage}-base-{shape}')
        trained = analyze(root/'gates'/f'{args.stage}-candidate-{shape}')
        assert base['seeds']==trained['seeds']
        passes = trained['successes']>=minimum
        if args.stage=='4A':
            passes &= trained['successes']>base['successes']
        else:
            mean = trained['mean_successful_replans']
            passes &= (mean is not None and mean<=16)
        details[shape] = dict(baseline=base,candidate=trained,pass_shape=passes)
    result.update(stage=args.stage,shapes=details,pass_gate=result['rank_pass'] and all(item['pass_shape'] for item in details.values()),
                  minimum_successes_per_shape=minimum)
    write(root/'status'/f'{args.stage}-gate.json',result)
    print('GATE',args.stage,result['pass_gate'],{shape:(v['baseline']['successes'],v['candidate']['successes']) for shape,v in details.items()},flush=True)


if __name__=='__main__':
    main()
