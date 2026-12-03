"""Read actual RGB-D snapshots and motion outcomes for subgoal supervision."""
import json

import numpy as np

from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.warmstart import context, infer_goal
from pointworld_robotwin_v2.geometry import Pose


def logged_pose(value):
    return Pose(np.asarray(value['xy']),value['yaw'])


def matrix_pose(matrix):
    return Pose(matrix[:2,3],float(np.arctan2(matrix[1,0],matrix[0,0])))


def episodes(root,inputs,target):
    summary = json.loads((root/'summary.json').read_text())
    geometry = Geometry('T')
    result = {}
    for row in summary['episodes']:
        if not row['success']:
            continue
        seed = row['seed']
        folder = root/f'seed-{seed}'
        goal = infer_goal(folder)
        lines = [json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
        samples = []
        for path in sorted(folder.glob('prediction-*.npz')):
            step = int(path.stem.split('-')[1])
            record = lines[step]
            pose = logged_pose(record['observed_pose'])
            tip = np.asarray(record['tip_world'])
            goals = []
            for offset in [2,5]:
                later = lines[min(step+offset,len(lines)-1)]['metrics']
                goals.append(Pose(np.asarray(later['object_xy']),later['object_yaw_rad']))
            behavior = target(np.asarray(record['selected_path']),pose,geometry,goals)
            if behavior is None:
                continue
            with np.load(path,allow_pickle=False) as image:
                cloud = image['observed'][image['object_mask']]
            samples.append((*inputs(cloud,goal,pose,geometry),context(tip,pose,goal,geometry),behavior))
        if samples:
            result[seed] = samples
    return result


def samples_from_bank(path,inputs,target):
    with np.load(path,allow_pickle=False) as saved:
        bank = dict(saved)
    assert str(bank['split'])=='train'
    geometry = Geometry(str(bank['shape']))
    cloud = bank['points'][bank['labels']==0]
    observed = geometry.fit(cloud[cloud[:,2]>=np.quantile(cloud[:,2],.5)])
    goal = Pose(bank['goal_xy'],float(bank['goal_yaw']))
    states = bank['poses']
    initial = states[0,0]
    tip = bank['paths'][0,0]
    features = (*inputs(cloud,goal,observed,geometry),context(tip,observed,goal,geometry))
    out = []
    for index in np.argsort(bank['costs'])[:3]:
        if np.linalg.norm(states[index,-1,:2,3]-initial[:2,3])<.001:
            continue
        behavior = target(bank['paths'][index],observed,geometry,[matrix_pose(states[index,5]),matrix_pose(states[index,-1])])
        if behavior is not None:
            out.append((*features,behavior))
    return out
