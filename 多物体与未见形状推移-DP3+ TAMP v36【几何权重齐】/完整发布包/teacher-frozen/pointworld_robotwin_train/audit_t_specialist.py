"""Read-only audit of the live specialist's saved batches and frozen contract."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from pointworld_robotwin_train.shared_heads import SharedHeads
from pointworld_robotwin_train.shared_transitions import validation_episode
from pointworld_robotwin_train.train_shared_heads import write_json


def audit(root,delta):
    head=root/'heads'
    contract=json.loads((head/'contract.json').read_text())
    assert contract['specialist']=='single_object_T' and contract['encoder_frozen'] is True
    assert contract['trainable_modules']==['SharedHeads']
    assert hashlib.sha256(delta.read_bytes()).hexdigest()==contract['encoder_delta_sha256']
    manifest_path=root/'manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest()==contract['manifest_sha256']
    manifest=json.loads(manifest_path.read_text())
    assert manifest['audit']=='passed' and manifest['shape']=='T' and manifest['single_object']
    assert manifest['max_replans']==20 and manifest['encoder_delta_sha256']==contract['encoder_delta_sha256']
    seeds=[int(Path(name).stem.split('-')[-1]) for name in manifest['files']]
    protected=set(range(510000,510010))|set(range(530000,530010))|set(range(511000,511010))
    assert len(seeds)==len(set(seeds)) and not protected.intersection(seeds)
    assert sum(validation_episode(seed) for seed in seeds)==contract['validation_episodes']
    assert sum(not validation_episode(seed) for seed in seeds)==contract['train_episodes']
    saved=torch.load(head/'latest.pt',map_location='cpu',weights_only=True)
    assert saved['contract']==contract
    expected=SharedHeads(contract['feature_dim'],contract['critics']).state_dict()
    assert saved['model'].keys()==expected.keys() and saved['target'].keys()==expected.keys()
    for key in expected:
        assert saved['model'][key].shape==expected[key].shape and torch.isfinite(saved['model'][key]).all()
        assert torch.isfinite(saved['target'][key]).all()
    parameter_ids=[i for group in saved['optimizer']['param_groups'] for i in group['params']]
    assert len(parameter_ids)==len(set(parameter_ids))==len(expected)
    rows=[json.loads(line) for line in (head/'updates.jsonl').read_text().splitlines()]
    assert rows and [r['step'] for r in rows]==list(range(1,rows[-1]['step']+1))
    assert saved['step']<=rows[-1]['step']
    for row in rows:
        assert all(math.isfinite(row[key]) for key in ('total','norm','td','mc','policy','preference','terminal'))
        positive=row['success_supervision_samples']; negative=row['physical_negative_supervision_samples']
        assert positive+negative==16 and positive*5>=3*(positive+negative)
        assert negative*5<=2*(positive+negative)
        assert row['on_policy_samples']==row['unsuccessful_episode_samples']==0
        assert row['valid_actions']<=positive and row['pairs']<=negative
    validations=[]
    for file in sorted(head.glob('validation-*.json')):
        data=json.loads(file.read_text())
        assert all(math.isfinite(float(value)) for value in data.values())
        assert data['success_supervision_samples']==10 and data['physical_negative_supervision_samples']==6
        validations.append(dict(step=int(file.stem.split('-')[-1]),total=data['total']))
    best=torch.load(head/'best.pt',map_location='cpu',weights_only=True)
    assert best['contract']==contract and best['step']<=rows[-1]['step']
    matching=[v for v in validations if v['step']==best['step']]
    assert matching and matching[0]['total']<=min(v['total'] for v in validations)+1e-7
    return dict(passed=True,audited_training_updates=len(rows),last_update=rows[-1]['step'],
        atomic_checkpoint_step=saved['step'],selected_validation_step=best['step'],
        success_per_batch=rows[-1]['success_supervision_samples'],negative_per_batch=rows[-1]['physical_negative_supervision_samples'],
        encoder_delta_unchanged=True,optimizer_heads_only=True,original_eval_seed_isolation=True,
        train_episodes=contract['train_episodes'],validation_episodes=contract['validation_episodes'],
        validation_history=validations,
        limitation='Checks saved contracts, checkpoints and every logged batch; closed-loop success still requires the independent test.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--delta',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.root,args.delta)
    write_json(args.output,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
