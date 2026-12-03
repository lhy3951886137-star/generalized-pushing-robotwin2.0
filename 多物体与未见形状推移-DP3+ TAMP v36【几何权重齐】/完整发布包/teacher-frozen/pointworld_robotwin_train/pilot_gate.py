"""Compare each planning intervention against both fixed T seed sets."""
import argparse
from pathlib import Path

from pointworld_robotwin_train.rank_gate import analyze, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    args = p.parse_args()
    baseline = [args.base/'gates/4A-candidate-T',args.base/'retest-t/candidate',
                args.base/'gates/4A-candidate-trapezoid']
    groups = ('t-first','t-retest','trapezoid')
    variants = {
        'base': dict(zip(groups,map(analyze,baseline))),
        'multimodal': {group:analyze(args.root/'multimodal'/group) for group in groups},
        'pog-value': {group:analyze(args.root/'pog-value'/group) for group in groups},
    }
    scores = {}
    for name,groups_scores in variants.items():
        for group in groups:
            assert groups_scores[group]['seeds']==variants['base'][group]['seeds']
            assert not groups_scores[group]['statuses'].get('error'),(name,group)
        t = sum(groups_scores[group]['successes'] for group in groups[:2])
        trap = groups_scores['trapezoid']['successes']
        passed = name!='base' and t>=13 and trap>=variants['base']['trapezoid']['successes']
        scores[name]=dict(t=t,trapezoid=trap,passed=passed)
    write(args.root/'comparison.json',dict(scores=scores,variants=variants,
          expand=any(result['passed'] for result in scores.values())))
    print('PILOT',scores,flush=True)


if __name__=='__main__':
    main()
