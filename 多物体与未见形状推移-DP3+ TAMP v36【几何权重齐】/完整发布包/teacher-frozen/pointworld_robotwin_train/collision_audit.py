"""Replay held-out trajectories and measure movement alarms for individual bodies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pointworld_robotwin_train.finetune import Adapter, load_delta, read_examples


@torch.no_grad()
def alerts(model, paths, threshold):
    torch.manual_seed(7331)
    counts = {'bystander':0, 'false_alarm':0, 'recipient':0, 'miss':0}
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            predicted,actual,labels = model.predict_example(data)
            contact = data['contacts']
            untouched = ~(contact.any(axis=(0,2)))
            for actor in range(len(untouched)):
                mask = labels==actor
                # RMS displacement per frame preserves rotations around the object's centroid.
                measured = actual[0,:,mask].square().sum(-1).mean(-1).sqrt().max().item()
                estimate = predicted[0,:,mask].square().sum(-1).mean(-1).sqrt().max().item()
                if untouched[actor] and measured<threshold:
                    counts['bystander'] += 1
                    counts['false_alarm'] += estimate>=threshold
                if actor==1 and str(data['kind'])=='chain' and measured>=threshold:
                    counts['recipient'] += 1
                    counts['miss'] += estimate<threshold
    return counts


def main():
    root = Path.home()/'pointworld-robotwin'
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--delta',action='append',type=Path,default=[])
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    model = Adapter(root/'PointWorld-runtime',root/'checkpoints/large-droid+behavior/model-best.pt',args.output,'decoder')
    test = read_examples(args.dataset)['unseen']
    result = {'threshold_mm':5,'clips':len(test),'models':{}}
    for delta in [None,*args.delta]:
        label = delta.parent.name if delta else 'pretrained'
        if delta:
            load_delta(model,delta)
        result['models'][label] = alerts(model,test,.005)
        print(label,json.dumps(result['models'][label]),flush=True)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
