"""Reproducible closed-loop evaluation; each candidate is scored by PointWorld."""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import norm


def write_json(path,value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    temporary.replace(path)


class Video:
    def __init__(self,path,seed):
        self.path = path
        self.writer = None
        self.seed = seed
        self.plan = -1

    def __call__(self,env):
        rgb = env.capture()['rgb']
        frame = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'mp4v'),25,(frame.shape[1],frame.shape[0]))
            if not self.writer.isOpened():
                raise RuntimeError('Video writer could not be opened')
        cv2.putText(frame,f'PointWorld + MPPI | RoboTwin Push-T | seed {self.seed}',(10,22),cv2.FONT_HERSHEY_SIMPLEX,0.42,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(frame,f'replan {max(0,self.plan)}',(10,44),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1,cv2.LINE_AA)
        self.writer.write(frame)

    def close(self):
        if self.writer:
            self.writer.release()


def summarize(rows,args,dynamics,root):
    n = len(rows)
    successful = sum(int(row['success']) for row in rows)
    p = successful/n if n else 0
    z = float(norm.ppf(0.975))
    center = (p+z*z/(2*n))/(1+z*z/n) if n else None
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n) if n else None
    result = dict(status='completed' if n==args.episodes else 'running',
                  environment='RoboTwin 2.0; custom Push-T task',checkpoint=dynamics.info,
                  requested_episodes=args.episodes,completed_episodes=n,successes=successful,
                  success_rate=p,success_rate_wilson95=[max(0,center-half),min(1,center+half)] if n else None,
                  mean_final_coverage=float(np.mean([r['coverage'] for r in rows])) if rows else None,
                  mean_final_iou=float(np.mean([r['iou'] for r in rows])) if rows else None,
                  mean_position_error_m=float(np.mean([r['position_error_m'] for r in rows])) if rows else None,
                  mean_yaw_error_deg=float(np.mean([r['yaw_error_deg'] for r in rows])) if rows else None,
                  model_candidate_evaluations=dynamics.evaluations,model_forward_calls=dynamics.forward_calls,
                  model_inference_seconds=dynamics.inference_seconds,settings=vars(args),episodes=rows,
                  protocol=dict(observation='320x180 RGB-D, depth in meters, 1.5 cm voxel downsampling',
                                object_selection='red RGB mask on observed point cloud',
                                control='single Franka; closed fingers; planar Cartesian MPPI; physical SAPIEN joint drives',
                                dynamics='official pretrained PointWorld, strict state_dict restore; no fine-tuning',
                                success='goal area coverage >= 0.90 with T resting on tabletop',
                                ground_truth_use='final evaluation metrics only; never used for model rollout or action costs',
                                target='known task goal geometry and pose',
                                prediction_window='10 future samples at 10 Hz',
                                nonstandard='custom RoboTwin extension; not an official benchmark or paper reproduction'))
    write_json(root/'summary.json',result)
    if rows:
        fields=['seed','success','status','coverage','iou','position_error_m','yaw_error_deg','replans',
                'wall_seconds','mean_planning_seconds','ik_failures','tracking_error_m','video']
        with (root/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    root = Path.home()/'pointworld-robotwin'
    parser.add_argument('--robotwin-root',default=str(Path.home()/'RoboTwin'))
    parser.add_argument('--pointworld-root',default=str(root/'PointWorld-runtime'))
    parser.add_argument('--checkpoint',default=str(root/'checkpoints/small-droid/model-best.pt'))
    parser.add_argument('--output',default=str(root/'results/small-droid-seeds1000-1009'))
    parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--seed',type=int,default=1000)
    parser.add_argument('--samples',type=int,default=32)
    parser.add_argument('--iterations',type=int,default=3)
    parser.add_argument('--max-replans',type=int,default=30)
    parser.add_argument('--execute',type=int,default=2)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--max-scene-points',type=int,default=1600)
    args = parser.parse_args()
    if args.samples<2 or args.iterations<1 or args.episodes<1 or not 1<=args.execute<=10:
        parser.error('Invalid MPPI sample/iteration/episode/execution settings')
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'settings.json',vars(args))
    sys.path.insert(0,args.robotwin_root)
    os.chdir(args.robotwin_root)
    from pointworld_robotwin.task import PushTPointWorld, t_surface_points, rotation2
    from pointworld_robotwin.perception import rgbd_cloud, GripperSurface
    from pointworld_robotwin.dynamics import PointWorldDynamics
    from pointworld_robotwin.mppi import MPPI
    dynamics = PointWorldDynamics(args.pointworld_root,args.checkpoint,output,args.batch_size)
    gripper = GripperSurface(Path(args.robotwin_root)/'assets/embodiments/franka-panda/panda.urdf')
    rows = []
    summarize(rows,args,dynamics,output)
    for trial in range(args.episodes):
        seed = args.seed + trial
        started = time.monotonic()
        trial_dir = output/f'seed-{seed}'
        trial_dir.mkdir(exist_ok=True)
        video = Video(trial_dir/'rollout.mp4',seed)
        env = None
        row = dict(seed=seed,success=False,status='started',replans=0)
        plans = []
        try:
            env = PushTPointWorld().setup(args.robotwin_root,seed,frame_callback=video)
            observation = env.capture()
            scene = rgbd_cloud(observation,args.max_scene_points)
            initial = env.metrics()
            row['initial_metrics'] = initial
            cv2.imwrite(str(trial_dir/'initial.png'),cv2.cvtColor(observation['rgb'],cv2.COLOR_RGB2BGR))
            np.savez_compressed(trial_dir/'initial-rgbd.npz',**observation)
            obj = scene['points'][scene['object_mask']]
            pusher_xy = [float(np.median(obj[:,0])),float(obj[:,1].min()-0.055)]
            env.position_pusher(pusher_xy)
            goal_xy = t_surface_points() @ rotation2(env.goal_yaw).T + env.goal_xy
            target = np.column_stack([goal_xy,np.full(len(goal_xy),0.77)]).astype(np.float32)
            planner = MPPI(dynamics,target,seed,samples=args.samples,iterations=args.iterations)
            with (trial_dir/'steps.jsonl').open('w',encoding='utf-8') as log:
                for step in range(args.max_replans):
                    video.plan = step
                    observation = env.capture()
                    scene = rgbd_cloud(observation,args.max_scene_points)
                    robot_points,robot_normals = gripper.world_points(env.articulation)
                    dynamics.observe(scene,robot_points,robot_normals,env.articulation.get_root_pose().to_transformation_matrix())
                    tip = env.tip_position()
                    obj = scene['points'][scene['object_mask']]
                    path,prediction,info = planner.plan(tip,obj)
                    plans.append(info['planning_seconds'])
                    if step < 3:
                        np.savez_compressed(trial_dir/f'prediction-{step:03d}.npz',observed=scene['points'],object_mask=scene['object_mask'],
                                            robot=robot_points,selected_path=path,predicted_object=prediction,target=target)
                    executed = 0
                    for position in path[1:args.execute+1]:
                        target_tip = np.array([position[0],position[1],0.755])
                        if not env.move_tip(target_tip,duration=0.1):
                            break
                        executed += 1
                    env._physics(25)
                    planner.advance(executed)
                    metrics = env.metrics()
                    record = dict(step=step,scene_points=len(scene['points']),object_points=int(scene['object_mask'].sum()),
                                  robot_points=len(robot_points),tip_world=tip.tolist(),selected_path=path.tolist(),executed=executed,
                                  planning=info,metrics=metrics)
                    log.write(json.dumps(record)+'\n')
                    log.flush()
                    row['replans'] = step+1
                    print('TRIAL',seed,'STEP',step+1,'coverage',round(metrics['coverage'],4),
                          'position_m',round(metrics['position_error_m'],4),'plan_s',round(info['planning_seconds'],3),
                          'pred_action_effect_m',round(info['refinements'][-1]['action_effect_mean_m'],6),flush=True)
                    if metrics['success']:
                        row['status'] = 'success'
                        break
                    if executed==0:
                        row['status'] = 'ik_failure'
                        break
                else:
                    row['status'] = 'time_limit'
            row.update(env.metrics())
            observation = env.capture()
            cv2.imwrite(str(trial_dir/'final.png'),cv2.cvtColor(observation['rgb'],cv2.COLOR_RGB2BGR))
        except Exception as error:
            import traceback
            traceback.print_exc()
            row.update(status='error',error=f'{type(error).__name__}: {error}')
            if env is not None:
                row.update(env.metrics())
            else:
                row.update(coverage=0.,iou=0.,position_error_m=float('nan'),yaw_error_deg=float('nan'),
                           ik_failures=0,tracking_error_m=None)
        finally:
            video.close()
            row.update(wall_seconds=time.monotonic()-started,
                       mean_planning_seconds=float(np.mean(plans)) if plans else None,
                       video=str(trial_dir/'rollout.mp4'))
            write_json(trial_dir/'result.json',row)
            rows.append(row)
            summarize(rows,args,dynamics,output)
            print('EPISODE_RESULT',json.dumps(row),flush=True)
            if env is not None:
                env.close()
    print('EVALUATION_COMPLETED',output/'summary.json',flush=True)
    if any(row['status']=='error' for row in rows):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
