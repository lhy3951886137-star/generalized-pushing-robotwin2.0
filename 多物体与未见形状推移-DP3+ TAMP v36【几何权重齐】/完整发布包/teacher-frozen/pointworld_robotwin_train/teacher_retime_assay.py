"""Physical replay of recorded teachers at original versus student control rates.

This is an archive replay assay, not a replanning teacher or a learned policy.
No interpolated object poses or point-flow labels are generated.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pointworld_robotwin_train.scale_collect import task_factory
from pointworld_robotwin_train.shape_spectrum import HOLDOUT, register_shapes
from pointworld_robotwin_train.shared_transitions import pose, validation_episode
from pointworld_robotwin_train.torque_teacher import scene
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose, wrap


def bounded_waypoint(current,target,initial,geometry,fine,fine_limit=.004):
    low=min(float(current[2]),float(target[2]))<.775
    contact=min(float(geometry.distance(initial.local(current[:2]))),
                float(geometry.distance(initial.local(target[:2]))))<.025
    cap=fine_limit if fine and low and contact else .020
    delta=target-current; length=float(np.linalg.norm(delta))
    reached=length<=cap+1e-9
    return (target.copy() if reached else current+delta*(cap/length)),reached,cap


def student_fine(initial,goal):
    return bool(np.linalg.norm(initial.xy-goal.xy)<.04 and abs(float(wrap(initial.yaw-goal.yaw)))<.4)


def run(factory,robotwin,pool,raw,mode,control_profile='legacy'):
    from pointworld_robotwin_v2.control_contract import contract
    control=contract(control_profile)
    with np.load(raw,allow_pickle=False) as data:
        seed=int(data['seed']); hard=bool(data['hard'])
        expected=data['poses'][0]
        goal=Pose(data['goal'][:2],float(data['goal'][2]))
        paths=[path[:int(count)+1].copy() for path,count in zip(data['paths'][data['chosen']],data['executed'])]
        original_commands=int(data['executed'].sum())
    layout,regions,tip,generated_goal,rng,_=scene(pool,'T',seed,hard,False)
    assert np.linalg.norm(generated_goal.xy-goal.xy)<1e-6 and abs(float(wrap(generated_goal.yaw-goal.yaw)))<1e-6
    env=factory(); env.layout,env.rng,env.views=layout,rng,2
    env.has_targets=False
    geometry=Geometry('T'); trace=[]
    result=dict(seed=seed,hard=hard,mode=mode,success=False,status='time_limit',
                original_commands=original_commands,commands=0,replans=0,coverage=0.,control_contract=control.json())
    try:
        env.setup(robotwin,seed); env.position_pusher(tip)
        discrepancy=float(np.max(np.abs(env.poses()-expected)))
        result['initial_matrix_max_abs_error']=discrepancy
        assert discrepancy<.001, 'Archive initial state could not be reproduced'
        targets=[point for path in paths for point in path[1:]]
        index=0
        for step in range(20):
            initial=pose(env.poses()[0]); fine=student_fine(initial,goal)
            current_coverage=float(geometry.contains(initial.local(goal.world(geometry.samples))).mean())
            if control.name!='legacy':
                fine |= bool(current_coverage>=control.servo_coverage and abs(float(wrap(initial.yaw-goal.yaw)))<control.servo_yaw_radians)
            fine_limit=control.fine_limit(current_coverage)
            commands=paths[step][1:] if mode=='original' and step<len(paths) else []
            budget=len(commands) if mode=='original' else (control.fine_commands if fine else control.coarse_commands)
            executed=0; largest=0.; tracking=True
            for slot in range(budget):
                current=env.tip_position()
                if mode=='student-rate':
                    if index==len(targets): break
                    target,reached,cap=bounded_waypoint(current,targets[index],initial,geometry,fine,fine_limit)
                    jump=float(np.linalg.norm(target-current))
                    assert jump<=cap+1e-7
                else:
                    target=commands[slot]; reached=False; jump=float(np.linalg.norm(target-current))
                if not env.move_tip(target,.1): tracking=False; break
                executed+=1; largest=max(largest,jump)
                if mode=='student-rate' and reached: index+=1
            env.settle()
            matrix=env.poses()[0]; actual=pose(matrix)
            coverage=float(geometry.contains(actual.local(goal.world(geometry.samples))).mean())
            success=coverage>=.90 and abs(float(matrix[2,3])-.755)<.01
            result.update(success=success,replans=step+1,commands=result['commands']+executed,coverage=coverage)
            trace.append(dict(replan=step+1,fine=fine,commands=executed,largest_target_jump_mm=1000*largest,
                              fine_step_limit_m=fine_limit,coverage=coverage,
                              remaining_targets=(len(targets)-index if mode=='student-rate' else None)))
            if success: result['status']='success'; break
            if not tracking: result['status']='tracking_failure'; break
            if mode=='original' and step+1==len(paths): result['status']='path_exhausted'; break
            if mode=='student-rate' and index==len(targets): result['status']='path_exhausted'; break
    finally: env.close()
    result['trace']=trace
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--shard',type=int,required=True,choices=[0,1])
    parser.add_argument('--control-profile',choices=['legacy','expanded-v1'],default='legacy')
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    mapping={p.stem:p for p in (args.source/'data').glob('*/success-*.npz')}
    groups={False:[],True:[]}
    for name in manifest['files']:
        seed=int(Path(name).stem.split('-')[-1])
        if not validation_episode(seed): continue
        raw=mapping[Path(name).stem]
        with np.load(raw,allow_pickle=False) as data: hard=bool(data['hard'])
        if len(groups[hard])<4: groups[hard].append(raw)
        if all(len(items)==4 for items in groups.values()): break
    assert all(len(items)==4 for items in groups.values())
    files=groups[False]+groups[True]
    pool=register_shapes(); robotwin=Path.home()/'RoboTwin'
    factory=task_factory(robotwin,args.assets,pool+list(HOLDOUT))
    args.output.mkdir(parents=True,exist_ok=True)
    from pointworld_robotwin_v2.control_contract import contract
    settings=contract(args.control_profile).json()
    settings_path=args.output/'control-contract.json'
    if settings_path.exists() and json.loads(settings_path.read_text())!=settings:
        raise ValueError('Replay output already contains a different control contract')
    settings_path.write_text(json.dumps(settings,indent=2))
    from pointworld_robotwin_train.train_shared_heads import write_json
    for raw in files[args.shard::2]:
        for mode in ('original','student-rate'):
            output=args.output/f'{raw.stem}-{mode}.json'
            if output.exists(): continue
            try: result=run(factory,robotwin,pool,raw,mode,args.control_profile)
            except (AssertionError,RuntimeError,ValueError) as error:
                result=dict(seed=int(raw.stem.split('-')[-1]),mode=mode,success=False,status='error',error=str(error))
            write_json(output,result)
            print('TEACHER_RETIME_ASSAY',json.dumps({k:v for k,v in result.items() if k!='trace'}),flush=True)


if __name__=='__main__': main()
