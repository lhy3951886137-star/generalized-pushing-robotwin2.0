"""Replan from the same eight archive starts under the new control contract.

This is a supplemental physical controller test, not faithful path replay,
student inference, teacher data collection, or a replacement of the replay gate.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.benchmark import rgbd_scene,score
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.oracle import PhysicsOracle
from pointworld_robotwin_train.scale_collect import task_factory
from pointworld_robotwin_train.shape_spectrum import HOLDOUT,register_shapes
from pointworld_robotwin_train.torque_teacher import scene
from pointworld_robotwin_v2.geometry import Pose,wrap
from pointworld_robotwin_v2.mppi import MPPI


def run(factory,robotwin,pool,raw,gripper,output,control_profile='expanded-v1'):
    with np.load(raw,allow_pickle=False) as z:
        seed=int(z['seed']);hard=bool(z['hard']);expected=z['poses'][0]
        goal=Pose(z['goal'][:2],float(z['goal'][2]))
    layout,_,tip,generated,rng,_=scene(pool,'T',seed,hard,False)
    assert np.linalg.norm(generated.xy-goal.xy)<1e-6 and abs(float(wrap(generated.yaw-goal.yaw)))<1e-6
    env=factory();env.layout,env.rng,env.views=layout,rng,2;env.has_targets=False
    row={'seed':seed,'hard':hard,'success':False,'status':'time_limit','steps':0,'commands':0}
    geometry=Geometry('T');pose=None;model=PhysicsOracle(settle_after=(6,20),exact_pose_scores=control_profile in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'));model.env=env
    try:
        env.setup(robotwin,seed);env.position_pusher(tip)
        row['initial_matrix_max_abs_error']=float(np.max(np.abs(env.poses()-expected)))
        assert row['initial_matrix_max_abs_error']<.001
        planner=MPPI(model,goal,seed,env.path_costs,samples=24,iterations=2,horizon=20,
                     contact_weight=0.,precision=True,geometry=geometry,control_profile=control_profile)
        base=env.articulation.get_root_pose().to_transformation_matrix()
        with (output/f'{seed}-steps.jsonl').open('w') as stream:
            for step in range(1,21):
                started=time.monotonic()
                robot,normals=gripper.world_points(env.articulation)
                observation=rgbd_scene(env.capture_clip(False),robot,rng)
                pose=geometry.fit(observation['top_points'],pose)
                model.observe(observation,robot,normals,base)
                path,_,info=planner.plan(env.tip_position(),observation['points'][observation['object_mask']],pose)
                executed=0
                for point in path[1:info['execution_commands']+1]:
                    if not env.move_tip(point,.1):break
                    executed+=1
                env.settle();planner.advance(executed)
                metrics=score(env,geometry,goal)
                row.update(metrics,steps=step,commands=row['commands']+executed)
                stream.write(json.dumps({'step':step,'metrics':metrics,'plan':info,'executed':executed,'seconds':time.monotonic()-started})+'\n');stream.flush()
                print('ARCHIVE_ORACLE_PLAN',seed,step,round(metrics['coverage'],3),flush=True)
                if row['success'] or executed==0:
                    row['status']='success' if row['success'] else 'tracking_failure';break
    except (AssertionError,RuntimeError,ValueError) as exc:
        row.update(status='error',error=str(exc))
    finally:env.close()
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--shard',type=int,choices=[0,1],required=True)
    p.add_argument('--control-profile',choices=['expanded-v1','adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'],default='expanded-v1')
    p.add_argument('--archive-reference',type=Path)
    a=p.parse_args();b=Path.home()/'pointworld-robotwin';root=a.root
    replay=json.loads((a.archive_reference or root/'replay/comparison.json').read_text())
    seeds=sorted(x['seed'] for x in replay['original']['rows'])
    files={int(x.stem.split('-')[-1]):x for x in (b/'torque-teacher-v2/data').glob('*/success-*.npz')}
    output=root/'archive-replanning';output.mkdir(exist_ok=True)
    pool=register_shapes();robotwin=Path.home()/'RoboTwin'
    factory=task_factory(robotwin,b/'scale-4a-v1/assets',pool+list(HOLDOUT))
    gripper=GripperSurface(robotwin/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
    for seed in seeds[a.shard::2]:
        dest=output/f'{seed}.json'
        if dest.exists():continue
        row=run(factory,robotwin,pool,files[seed],gripper,output,a.control_profile)
        row['control_profile']=a.control_profile
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2));tmp.replace(dest)
        print('ARCHIVE_ORACLE_RESULT',json.dumps(row),flush=True)


if __name__=='__main__':main()
