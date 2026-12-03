"""Replay logged long-budget successes and recover per-step RGB-D training data."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.observation import observe


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    base = Path.home()/'pointworld-robotwin'
    robotwin = Path.home()/'RoboTwin'
    sys.path.insert(0,str(robotwin))
    from pointworld_robotwin_train.scale_expert import select_points, state_pose
    from pointworld_robotwin_train.warmstart import route_target
    from pointworld_robotwin_v2.task import PushTTask

    args.output.mkdir(parents=True,exist_ok=True)
    geometry = Geometry('T')
    for source in sorted((base/'results').glob('v2-precision-shard-*/seed-*/result.json')):
        row = json.loads(source.read_text())
        if not row['success']:
            continue
        seed = int(row['seed'])
        output = args.output/f'success-replayed-{seed}.npz'
        if output.exists():
            continue
        env = PushTTask()
        trace = []
        try:
            env.setup(str(robotwin),seed)
            scene = observe(env.capture_multi())
            obj = scene['points'][scene['object_mask']]
            env.position_pusher([float(np.median(obj[:,0])),float(obj[:,1].min()-.055)])
            goal = Pose(env.goal_xy.copy(),env.goal_yaw)
            target = goal.world(geometry.samples[np.linspace(0,len(geometry.samples)-1,128,dtype=int)])
            for line in (source.parent/'steps.jsonl').read_text().splitlines():
                record = json.loads(line)
                pose = state_pose(env.t_actor.get_pose().to_transformation_matrix())
                tip = env.tip_position()
                scene = observe(env.capture_multi())
                mask = scene['object_mask']
                cloud = select_points(scene['points'][mask],scene['normals'][mask])
                path = np.asarray(record['selected_path'],dtype=np.float32)
                contact = route_target(path,pose,geometry)
                executed = int(record['executed'])
                if not all(env.move_tip(waypoint,.1) for waypoint in path[1:executed+1]):
                    break
                env.settle()
                trace.append(dict(cloud=cloud,goal_cloud=target.astype(np.float32),tip=tip.astype(np.float32),
                                  current_pose=np.r_[pose.xy,pose.yaw].astype(np.float32),
                                  goal_pose=np.r_[goal.xy,goal.yaw].astype(np.float32),
                                  contact=np.zeros(4,np.float32) if contact is None else contact,
                                  contact_valid=contact is not None,path=path,executed=executed))
            metrics = env.metrics()
            print('REPLAY_EXPERT',seed,len(trace),metrics['coverage'],metrics['success'],flush=True)
            if trace and metrics['success']:
                arrays = {key:np.asarray([item[key] for item in trace]) for key in trace[0]}
                temporary = output.with_suffix('.tmp.npz')
                np.savez_compressed(temporary,**arrays,seed=seed,shape='T',success=True,coverage=metrics['coverage'],budget=60)
                temporary.replace(output)
        finally:
            env.close()


if __name__=='__main__':
    main()
