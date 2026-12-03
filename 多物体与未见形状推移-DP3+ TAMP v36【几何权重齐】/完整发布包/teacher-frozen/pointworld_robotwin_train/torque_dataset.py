"""Archive actual execution and same-state counterfactuals for the torque teacher."""
import argparse
import json
from pathlib import Path

import numpy as np

from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.scale_collect import observe, task_factory
from pointworld_robotwin_train.shape_spectrum import HOLDOUT, register_shapes
from pointworld_robotwin_train.torque_teacher import MAX_COMMANDS, MAX_REPLANS, run


class Recorder:
    def __init__(self,robotwin,folder):
        self.gripper = GripperSurface(robotwin/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
        self.folder = folder
        self.rng = np.random.default_rng(6721)

    def observe(self,env,tested,winner):
        rgbd = observe(env,self.gripper,self.rng)
        paths = np.zeros((len(tested),MAX_COMMANDS+1,3),np.float32)
        commands = []
        body_poses, cost, drift, overlap, valid, negative = [],[],[],[],[],[]
        choice = -1
        for index,entry in enumerate(tested):
            _,path,outcome = entry
            paths[index,:len(path)] = path
            paths[index,len(path):] = path[-1]
            commands.append(outcome['executed'])
            body_poses.append(outcome['matrices'])
            cost.append(outcome['cost'])
            drift.append(outcome['drift'])
            overlap.append(outcome['coverage'])
            valid.append(outcome['valid'])
            negative.append(not outcome['valid'] or outcome['cost']>winner[2]['cost']+.035)
            if entry is winner:
                choice = index
        assert choice>=0
        return dict(rgbd=rgbd,initial=env.poses(),tip=env.tip_position(),paths=paths,commands=commands,
                    body_poses=body_poses,branch_cost=cost,branch_drift=drift,branch_overlap=overlap,
                    branch_valid=valid,negative=negative,choice=choice)

    def save(self,seed,shape,goal,records,env,trial):
        # Failed actual rollouts are counted in per-seed JSON; keep the paired
        # alternatives from verified successful demonstrations in the archive.
        if not trial['success']:
            return
        assert 0<len(records)<=MAX_REPLANS and trial['steps']==len(records)
        assert trial['coverage']>=.90 and trial['drift_mm']<=5., 'Only clean <=20-replan successes may enter the archive'
        frames = [row['rgbd'] for row in records]+[observe(env,self.gripper,self.rng)]
        arrays = {}
        for key in ('points','colors','normals','labels','robot0','robot_normals'):
            rows = [frame[key] for frame in frames]
            lengths = np.asarray([len(row) for row in rows],np.int16)
            padded = np.full((len(rows),max(lengths),*rows[0].shape[1:]),-1 if key=='labels' else 0,rows[0].dtype)
            for index,row in enumerate(rows):
                padded[index,:len(row)] = row
            arrays[key] = padded
        arrays['point_count'] = [len(row['points']) for row in frames]
        arrays['robot_count'] = [len(row['robot0']) for row in frames]
        for key in ('base','view_rgb','view_depth','view_k','view_e','view_instances'):
            arrays[key] = np.stack([row[key] for row in frames])
        fields = ('paths','commands','body_poses','branch_cost','branch_drift','branch_overlap','branch_valid','negative')
        arrays.update({key:np.concatenate([row[key] for row in records]) for key in fields})
        offsets = np.r_[0,np.cumsum([len(row['commands']) for row in records])]
        arrays['offsets'] = offsets
        arrays['chosen'] = offsets[:-1]+np.asarray([row['choice'] for row in records])
        arrays['poses'] = np.stack([row['initial'] for row in records]+[env.poses()])
        arrays['tip'] = np.stack([row['tip'] for row in records]+[env.tip_position()])
        output = self.folder/f'success-{seed}.npz'
        temporary = output.with_suffix('.tmp.npz')
        np.savez_compressed(temporary,**arrays,shape=shape,goal=np.r_[goal.xy,goal.yaw],seed=seed,
                            success=True,hard=trial['hard'],clutter=trial['clutter'],budget=MAX_REPLANS,
                            executed=np.asarray([step['commands'] for step in trial['trace']],np.int16),
                            coverage=trial['coverage'],drift_mm=trial['drift_mm'])
        temporary.replace(output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--target',type=int,required=True)
    p.add_argument('--clutter',action='store_true')
    p.add_argument('--shape',default='mixed',choices=['mixed','T'])
    p.add_argument('--precision-recovery',action='store_true')
    p.add_argument('--rotation-first',action='store_true')
    p.add_argument('--branches',type=int,default=8)
    p.add_argument('--max-attempts',type=int,default=20000)
    p.add_argument('--attempts-per-process',type=int,default=128)
    args = p.parse_args()
    if not 1<=args.attempts_per_process<=128:
        p.error('--attempts-per-process must be between 1 and 128')
    pool = register_shapes()
    robotwin = Path.home()/'RoboTwin'
    factory = task_factory(robotwin,args.assets,pool+list(HOLDOUT))
    args.output.mkdir(parents=True,exist_ok=True)
    records = args.output/'attempts'
    records.mkdir(exist_ok=True)
    collector = Recorder(robotwin,args.output)
    count = len(list(args.output.glob('success-*.npz')))
    attempted = 0
    for index in range(args.max_attempts):
        if count>=args.target:
            break
        seed = args.seed+index
        trace = records/f'{seed}.json'
        if trace.exists() or (args.output/f'success-{seed}.npz').exists():
            continue
        if attempted>=args.attempts_per_process:
            print('RECYCLE_PROCESS',attempted,count,flush=True)
            raise SystemExit(75)
        attempted += 1
        hard = index%2==0
        shape = args.shape if args.shape!='mixed' else ('T' if index%5==0 else pool[(seed*47)%len(pool)])
        try:
            trial = run(factory,robotwin,shape,seed,pool,hard,args.clutter,args.branches,collector,
                        precision_recovery=args.precision_recovery,rotation_first=args.rotation_first)
        except (RuntimeError,ValueError) as exc:
            trial = dict(seed=seed,shape=shape,success=False,status='error',error=str(exc))
        if trial['success']:
            count += 1
        temporary = trace.with_suffix('.tmp')
        temporary.write_text(json.dumps(trial,indent=2))
        temporary.replace(trace)
        print('COLLECT',count,json.dumps({key:value for key,value in trial.items() if key!='trace'}),flush=True)
    assert count>=args.target,(count,args.target)


if __name__=='__main__':
    main()
