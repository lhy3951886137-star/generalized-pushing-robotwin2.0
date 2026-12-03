"""Audit independent on-policy action banks and summarize collected data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from pointworld_robotwin_train.finetune import load_delta
from pointworld_robotwin_train.ranking import RankModel, evaluate, files_by_split


def inventory(folders):
    result = {}
    for split,paths in files_by_split(folders).items():
        shapes,source = Counter(),Counter()
        branches = 0
        maximum_restore = 0.
        repeated = []
        for path in paths:
            with np.load(path,allow_pickle=False) as data:
                shape = str(data['shape'])
                origin = str(data['origin'])
                n = len(data['paths'])
                assert 3<=n<=8 and data['paths'].shape==(n,11,3) and data['poses'].shape==(n,11,4,4)
                assert np.max(np.abs(data['poses'][:,0]-data['base_pose']))<1e-5
                assert np.allclose(data['paths'][:,0],data['paths'][0,0],atol=1e-5)
                assert np.isfinite(data['costs']).all()
                assert np.sum(data['labels']==0)>=12
                maximum_restore = max(maximum_restore,float(data['restore_error']))
                if np.isfinite(data['repeat_m']):
                    repeated.append(float(data['repeat_m']))
                shapes[shape]+=1
                source[origin]+=1
                branches+=n
        result[split] = dict(banks=len(paths),branches=branches,by_shape=dict(shapes),by_source=dict(source),
                             max_restore_error=maximum_restore,repeated_banks=len(repeated),
                             max_repeat_m=max(repeated,default=None))
    return result


def main():
    root = Path.home()/'pointworld-robotwin'
    p = argparse.ArgumentParser()
    p.add_argument('--banks',type=Path,nargs='+',required=True)
    p.add_argument('--onpolicy-test',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data = inventory(args.banks)
    data['onpolicy_test'] = inventory([args.onpolicy_test])['test']
    replay = json.loads((root/'replay-behavior/batches/manifest.json').read_text())
    assert len({r['episode'] for r in replay})==len(replay)==120
    files = files_by_split([args.onpolicy_test])['test']
    checkpoint = root/'checkpoints/large-droid+behavior/model-best.pt'
    model = RankModel(root/'PointWorld-runtime',checkpoint,args.output,'decoder')
    compare = {}
    choice = json.loads(args.selection.read_text())['selected']
    selected = Path(choice['folder'])/'best.pt'
    legacy = root/'training/geometry-large-stage1-v1/best.pt'
    for name,delta in [('pretrained',None),('legacy',legacy),('selected',selected)]:
        if delta:
            load_delta(model,delta)
        result = evaluate(model,files)
        compare[name] = result
        print('ON_POLICY_RANK',name,json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
    result = dict(dataset=data,official_replay_clips=len(replay),models=compare,selection=choice,
                  selected_delta_sha256=hashlib.sha256(selected.read_bytes()).hexdigest())
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
