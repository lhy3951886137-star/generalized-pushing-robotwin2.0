"""Actual v2 closed-loop tests with unchanged scene seeds and success criteria."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback
import hashlib
import shutil
import cv2
import numpy as np


def summary(rows,args,dynamics,root):
    successes=sum(bool(r.get('success')) for r in rows)
    finite=[r for r in rows if r.get('position_error_m') is not None]
    result=dict(version='v2',status='completed' if len(rows)==args.episodes else 'running',
                requested_episodes=args.episodes,completed_episodes=len(rows),successes=successes,
                success_rate=successes/len(rows) if rows else None,settings=vars(args),checkpoint=dynamics.info,
                mean_final_coverage=float(np.mean([r['coverage'] for r in finite])) if finite else None,
                mean_position_error_m=float(np.mean([r['position_error_m'] for r in finite])) if finite else None,
                mean_yaw_error_deg=float(np.mean([r['yaw_error_deg'] for r in finite])) if finite else None,
                model_candidate_evaluations=dynamics.evaluations,model_forward_calls=dynamics.forward_calls,
                model_inference_seconds=dynamics.inference_seconds,episodes=rows,
                protocol=dict(environment='same v1 RoboTwin custom T, physical parameters, goal sampling and success test',
                              perception='two RGB-D views; dense visible-surface pose fit; 1.5 cm model voxels',
                              objective='robust point-flow SE(2), linear position/yaw and full-template coverage; optional quasi-static auxiliary weight='+str(args.contact_weight),
                              optimizer='adaptive cost std, elite importance weights, scored best candidate, warm start',
                              contacts='geometric contact/lift proposals; candidates scored by pretrained PointWorld',
                              dynamics='neural 10-step chunks; planar rigid T projection between chunks',
                              control='preflight IK; 3 mm interpolation; closed-loop waypoint tracking; fixed 0.1 s observation settling',
                              oracle='simulator object state used only for scoring, auditing and success termination',
                              success='unchanged: coverage >= 0.90 and tabletop height within 1 cm'))
    from pointworld_robotwin.run import write_json
    write_json(root/'summary.json',result)
    if rows:
        fields=['seed','success','status','coverage','iou','position_error_m','yaw_error_deg','replans','success_replan',
                'mean_planning_seconds','wall_seconds','ik_failures','tracking_error_m','ik_rejections','video']
        with (root/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as out:
            writer=csv.DictWriter(out,fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)


def main():
    root=Path.home()/'pointworld-robotwin'
    parser=argparse.ArgumentParser()
    parser.add_argument('--robotwin-root',default=str(Path.home()/'RoboTwin'))
    parser.add_argument('--pointworld-root',default=str(root/'PointWorld-runtime'))
    parser.add_argument('--checkpoint',default=str(root/'checkpoints/small-droid/model-best.pt'))
    parser.add_argument('--domain',default='auto',choices=['auto','droid','behavior'])
    parser.add_argument('--output',required=True)
    parser.add_argument('--seed',type=int,default=1000)
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--samples',type=int,default=24)
    parser.add_argument('--iterations',type=int,default=3)
    parser.add_argument('--horizon',type=int,default=20)
    parser.add_argument('--max-replans',type=int,default=60)
    parser.add_argument('--execute',type=int,default=2)
    parser.add_argument('--approach-execute',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--max-scene-points',type=int,default=1800)
    parser.add_argument('--contact-weight',type=float,default=0.,help='Optional quasi-static auxiliary cost; zero is PointWorld only')
    parser.add_argument('--precision',action='store_true',help='Conservative 4 mm pushing and lower neural trust near the goal')
    args=parser.parse_args()
    if (args.samples<4 or args.iterations<1 or args.horizon<10 or args.horizon%10
            or not 1<=args.execute<=10 or not 1<=args.approach_execute<=10
            or not np.isfinite(args.contact_weight) or args.contact_weight<0):
        parser.error('Invalid MPPI settings')
    sys.path.insert(0,args.robotwin_root)
    os.chdir(args.robotwin_root)
    from pointworld_robotwin.run import Video,write_json
    from pointworld_robotwin.perception import GripperSurface
    from pointworld_robotwin_v2.task import PushTTask
    from pointworld_robotwin_v2.geometry import Pose,PoseEstimator,template,coverage,wrap
    from pointworld_robotwin_v2.observation import observe
    from pointworld_robotwin_v2.dynamics import Dynamics
    from pointworld_robotwin_v2.mppi import MPPI
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    snapshot=output/'source'; snapshot.mkdir(exist_ok=True)
    hashes={}
    for package in ['pointworld_robotwin','pointworld_robotwin_v2']:
        package_root=Path(__file__).resolve().parent.parent/package
        for file in package_root.glob('*.py'):
            dest=snapshot/package/file.name; dest.parent.mkdir(exist_ok=True)
            shutil.copy2(file,dest)
            hashes[f'{package}/{file.name}']=hashlib.sha256(file.read_bytes()).hexdigest()
    write_json(output/'source-sha256.json',hashes)
    write_json(output/'settings.json',vars(args))
    dynamics=Dynamics(args.pointworld_root,args.checkpoint,output,args.batch_size,domain=args.domain)
    gripper=GripperSurface(Path(args.robotwin_root)/'assets/embodiments/franka-panda/panda.urdf')
    rows=[]
    summary(rows,args,dynamics,output)
    for trial in range(args.episodes):
        seed=args.seed+trial
        started=time.monotonic()
        folder=output/f'seed-{seed}'; folder.mkdir(exist_ok=True)
        video=Video(folder/'rollout.mp4',seed)
        env=None; times=[]
        row=dict(seed=seed,status='started',success=False,replans=0,success_replan=None)
        try:
            env=PushTTask().setup(args.robotwin_root,seed,video)
            raw=env.capture_multi()
            row['initial_metrics']=env.metrics()
            scene=observe(raw,args.max_scene_points)
            estimator=PoseEstimator()
            pose=estimator.estimate(scene['top_points'],scene['cameras'])
            np.savez_compressed(folder/'initial-rgbd.npz',**raw[0])
            np.savez_compressed(folder/'initial-side-rgbd.npz',**raw[1])
            cv2.imwrite(str(folder/'initial.png'),cv2.cvtColor(raw[0]['rgb'],cv2.COLOR_RGB2BGR))
            obj=scene['points'][scene['object_mask']]
            env.position_pusher([float(np.median(obj[:,0])),float(obj[:,1].min()-.055)])
            print('PUSHER_READY',env.tip_position().tolist(),'dense_pose',pose.json(),flush=True)
            goal=Pose(env.goal_xy.copy(),env.goal_yaw)
            target=np.column_stack([goal.world(template()),np.full(len(template()),.77)])
            planner=MPPI(dynamics,goal,seed,env.path_costs,args.samples,args.iterations,args.horizon,
                         contact_weight=args.contact_weight,precision=args.precision)
            with (folder/'steps.jsonl').open('w',encoding='utf-8') as log:
                for step in range(args.max_replans):
                    video.plan=step
                    raw=env.capture_multi()
                    scene=observe(raw,args.max_scene_points)
                    pose=estimator.estimate(scene['top_points'],scene['cameras'])
                    scene['pose']=pose
                    rp,rn=gripper.world_points(env.articulation)
                    dynamics.observe(scene,rp,rn,env.articulation.get_root_pose().to_transformation_matrix())
                    tip=env.tip_position()
                    obj=scene['points'][scene['object_mask']]
                    path,predicted,info=planner.plan(tip,obj,pose)
                    times.append(info['planning_seconds'])
                    if step<3 or step%15==0:
                        np.savez_compressed(folder/f'prediction-{step:03d}.npz',observed=scene['points'],object_mask=scene['object_mask'],
                                            robot=rp,selected_path=path,predicted_object=predicted,target=target,
                                            observed_pose_xy=pose.xy,observed_pose_yaw=pose.yaw)
                    executed=0
                    commands=args.execute
                    if info['contact_mode']=='committed_approach':
                        commands=min(args.approach_execute,info['remaining_approach_steps'])
                    for command in path[1:commands+1]:
                        if not env.move_tip(command,.1): break
                        executed+=1
                    settling=env.settle()
                    planner.advance(executed)
                    metrics=env.metrics()
                    record=dict(step=step,metrics=metrics,planning=info,executed=executed,settling_steps=settling,
                                observed_pose=pose.json(),estimated_coverage=coverage(pose,goal),tip_world=tip.tolist(),
                                selected_path=path.tolist(),scene_points=len(scene['points']),object_points=int(scene['object_mask'].sum()),
                                visible_top_points=len(scene['top_points']),robot_points=len(rp),ik_rejections=env.ik_rejections,
                                last_tracking_error_m=env.tracking_errors[-1] if env.tracking_errors else None)
                    log.write(json.dumps(record)+'\n'); log.flush()
                    row['replans']=step+1
                    print('TRIAL',seed,'STEP',step+1,'coverage',round(metrics['coverage'],4),
                          'pos_cm',round(metrics['position_error_m']*100,2),'yaw_deg',round(metrics['yaw_error_deg'],2),
                          'plan_s',round(info['planning_seconds'],2),'track_mm',round(metrics['tracking_error_m']*1000,2),flush=True)
                    if metrics['success']:
                        row.update(status='success',success_replan=step+1); break
                    if executed==0:
                        row['status']='tracking_or_ik_failure'; break
                else:
                    row['status']='time_limit'
            row.update(env.metrics())
            row['ik_rejections']=env.ik_rejections
            cv2.imwrite(str(folder/'final.png'),cv2.cvtColor(env.capture()['rgb'],cv2.COLOR_RGB2BGR))
        except Exception as error:
            traceback.print_exc()
            row.update(status='error',error=f'{type(error).__name__}: {error}')
            if env is not None: row.update(env.metrics())
        finally:
            video.close()
            row.update(wall_seconds=time.monotonic()-started,mean_planning_seconds=float(np.mean(times)) if times else None,
                       video=str(folder/'rollout.mp4'))
            write_json(folder/'result.json',row)
            rows.append(row)
            summary(rows,args,dynamics,output)
            print('EPISODE_RESULT',json.dumps(row),flush=True)
            if env is not None: env.close()
    print('V2_EVALUATION_COMPLETED',output,flush=True)
    if any(r['status']=='error' for r in rows): raise SystemExit(2)


if __name__=='__main__':
    main()
