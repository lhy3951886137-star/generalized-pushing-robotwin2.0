"""Quarantine archives recorded after OIDN failure and audit resumed collection."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def quarantine(root):
    target = root/'quarantine-oidn'
    target.mkdir(exist_ok=True)
    manifest = target/'manifest.json'
    if manifest.exists():
        return json.loads(manifest.read_text())
    operations = []
    for shard in range(24):
        folder = root/'data'/str(shard)
        log = root/'data'/f'{shard}.log'
        attempts = 0
        for line in log.read_text().splitlines():
            if 'OIDN Error' in line:
                break
            attempts += line.startswith('COLLECT')
        else:
            raise ValueError(f'Cannot locate the original OIDN failure in {log}')
        assert attempts==855,(shard,attempts)
        threshold = 68000000+50000*shard+attempts
        for directory,pattern in ((folder,'success-*.npz'),(folder/'attempts','*.json')):
            for path in directory.glob(pattern):
                seed = int(path.stem.split('-')[-1])
                if seed>=threshold:
                    destination = target/path.relative_to(root/'data')
                    operations.append((path,destination))
    # Save the complete plan before the first rename so interruption is recoverable.
    plan = target/'plan.json'
    if plan.exists():
        operations = [(root/row['source'],root/row['destination']) for row in json.loads(plan.read_text())]
    else:
        plan.write_text(json.dumps([dict(source=str(src.relative_to(root)),destination=str(dst.relative_to(root)))
                                    for src,dst in operations],indent=2))
    for src,dst in operations:
        assert src.resolve().is_relative_to((root/'data').resolve())
        assert dst.resolve().is_relative_to(target.resolve())
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            assert not src.exists(),(src,dst)
        else:
            src.rename(dst)
    result = dict(quarantined_success=sum(src.suffix=='.npz' for src,_ in operations),
                  quarantined_attempts=sum(src.suffix=='.json' for src,_ in operations),
                  remaining_success=len(list((root/'data').glob('*/success-*.npz'))),
                  reason='Original OIDN pthread_key_create failure after 855 completed attempts per process')
    temporary = manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(manifest)
    return result


def audit(root,expected):
    files = sorted((root/'data').glob('*/success-*.npz'))
    assert len(files)==expected,(len(files),expected)
    counts = Counter()
    shapes = Counter()
    for path in files:
        with np.load(path,allow_pickle=False) as item:
            chosen = item['chosen']
            offsets = item['offsets']
            n = len(chosen)
            assert bool(item['success']) and 1<=n<=20
            assert float(item['coverage'])>=.90 and float(item['drift_mm'])<=5
            assert len(offsets)==n+1 and np.all(np.diff(offsets)>0)
            assert np.all((chosen>=offsets[:-1])&(chosen<offsets[1:]))
            assert item['branch_valid'][chosen].all()
            assert np.isfinite(item['branch_cost']).all() and np.isfinite(item['body_poses']).all()
            rgb,depth = item['view_rgb'],item['view_depth']
            assert rgb.dtype==np.uint8 and rgb.shape[0]==n+1 and rgb.shape[1]==2 and rgb.shape[-1]==3
            assert np.isfinite(depth).all() and depth.shape==rgb.shape[:-1]
            assert all(np.ptp(frame)>10 for frame in rgb.reshape(-1,*rgb.shape[-3:]))
            assert all((frame>0).mean()>.05 for frame in depth.reshape(-1,*depth.shape[-2:]))
            assert item['poses'].shape[0]==n+1
            counts['clutter' if bool(item['clutter']) else 'single']+=1
            counts['negative_branches']+=int(item['negative'].sum())
            shapes[str(item['shape'])]+=1
    assert counts['single']==counts['clutter']==expected//2,counts
    result = dict(**counts,total=expected,shapes=dict(shapes),audit='passed')
    temporary = root/'data-summary.tmp'
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(root/'data-summary.json')
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--quarantine',action='store_true')
    p.add_argument('--expected',type=int,default=20000)
    args = p.parse_args()
    print(json.dumps(quarantine(args.root) if args.quarantine else audit(args.root,args.expected)),flush=True)
