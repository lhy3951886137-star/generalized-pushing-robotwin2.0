"""Audited T-only inputs and explicit teacher/student stage gates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.tmp')
    pending.write_text(json.dumps(data,indent=2))
    pending.replace(path)


def build_manifest(cache,source,output):
    from pointworld_robotwin_train.shared_transitions import validation_episode
    audit=json.loads((source/'data-summary.json').read_text())
    assert audit['audit']=='passed' and audit['total']==20000
    contracts=[json.loads(p.read_text()) for p in cache.glob('*/encoder-contract.json')]
    assert contracts and all(c['frozen'] for c in contracts)
    assert len({c['delta_sha256'] for c in contracts})==1
    sha=contracts[0]['delta_sha256']
    candidates={p.stem:p for p in cache.rglob('success-*.pt')}
    selected=[]
    protected=set(range(510000,510010))|set(range(530000,530010))|set(range(511000,511010))
    hard=validation=0
    for raw in sorted((source/'data').glob('*/success-*.npz')):
        with np.load(raw,allow_pickle=False) as data:
            if str(data['shape'])!='T' or bool(data['clutter']): continue
            seed=int(data['seed'])
            assert seed not in protected
            assert bool(data['success']) and 0<len(data['chosen'])<=20
            assert float(data['coverage'])>=.90 and float(data['drift_mm'])<=5.
            assert len(data['poses'].shape)==4 and data['poses'].shape[1]==1
            file=candidates[raw.stem]
            packed=torch.load(file,map_location='cpu',weights_only=True)
            assert packed['shape']=='T' and not packed['clutter']
            assert packed['encoder_delta_sha256']==sha and Path(packed['source']).resolve()==raw.resolve()
            assert 0<len(packed['chosen'])<=20 and packed['coverage']>=.90 and packed['drift_mm']<=5.
            assert bool(packed['negative'].any()), 'Every negative sampling source needs actual physical negatives'
            assert not packed['point_features'].requires_grad
            selected.append(str(file.relative_to(cache)))
            hard+=bool(packed['hard'])
            validation+=validation_episode(seed)
        if len(selected)%250==0: print('T_MANIFEST',len(selected),flush=True)
    assert len(selected)>100 and validation>=16
    result=dict(audit='passed',shape='T',single_object=True,max_replans=20,
                min_coverage=.90,max_bystander_drift_mm=5.,encoder_delta_sha256=sha,
                frozen_encoder=True,episodes=len(selected),hard_episodes=hard,
                training_episodes=len(selected)-validation,validation_episodes=validation,
                source_audit=str(source/'data-summary.json'),files=selected)
    if output.exists(): assert json.loads(output.read_text())==result, 'Manifest changed; use a new experiment directory'
    else: write(output,result)
    print('T_MANIFEST_COMPLETE',len(selected),hard,validation,flush=True)


def teacher_gate(root):
    groups={}
    for name,count in (('regular',20),('hard-a',20),('hard-b',20)):
        rows=[json.loads(file.read_text()) for file in sorted((root/'teacher'/name).glob('*.json'))]
        assert len(rows)==count and len({r['seed'] for r in rows})==count
        first={'regular':72000000,'hard-a':72001000,'hard-b':72002000}[name]
        assert {r['seed'] for r in rows}==set(range(first,first+count))
        assert all(r['shape']=='T' and not r['clutter'] for r in rows)
        assert all(bool(r['hard'])==(name!='regular') for r in rows)
        if name!='regular': assert all(120-1e-5<=abs(r['initial_yaw_deg'])<=180+1e-5 for r in rows if r.get('status')!='error')
        success=[r for r in rows if r['success'] and r['steps']<=20 and r['coverage']>=.9 and r['drift_mm']<=5.]
        groups[name]=dict(successes=len(success),episodes=count,passed=len(success)>=16,
                          mean_successful_replans=float(np.mean([r['steps'] for r in success])) if success else None,
                          errors=[r['seed'] for r in rows if r.get('status')=='error'])
        groups[name]['passed'] &= not bool(groups[name]['errors'])
    result=dict(passed=all(g['passed'] for g in groups.values()),groups=groups,
                rule='Each independent T-only group >=80%, <=20 replans, no errors',
                caveat='Teacher can execute up to16 commands/replan; student benchmark uses6/4. Rates are not interchangeable.')
    write(root/'teacher-gate.json',result)
    print('T_TEACHER_GATE',json.dumps(result),flush=True)
    return result['passed']


def student_gate(root):
    from pointworld_robotwin_train.rank_gate import analyze
    from pointworld_robotwin_train.diagnose_t_specialist import diagnose
    groups={name:analyze(root/'evaluation'/name) for name in ('t-first','t-retest')}
    assert set(groups['t-first']['seeds'])==set(range(510000,510010))
    assert set(groups['t-retest']['seeds'])==set(range(530000,530010))
    write(root/'failure-stages.json',diagnose(root/'evaluation'))
    successes=sum(g['successes'] for g in groups.values())
    passed=successes>=14 and all(not g['statuses'].get('error') for g in groups.values())
    write(root/'student-gate.json',dict(passed=passed,successes=successes,episodes=20,
          rule='T-only specialist >=14/20 within20 replans; 16/20 stretch target',groups=groups,
          next_stage='geometry_specialists_design' if passed else 'diagnose_T_failures_no_generalist_or_multiobject'))
    print('T_STUDENT_GATE',successes,20,passed,flush=True)
    return passed


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['manifest','teacher-gate','student-gate'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    if args.task=='manifest': build_manifest(args.cache,args.source,args.root/'manifest.json')
    else: raise SystemExit(0 if (teacher_gate(args.root) if args.task=='teacher-gate' else student_gate(args.root)) else 3)


if __name__=='__main__': main()
