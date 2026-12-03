"""Collect privileged long-budget pushing episodes for affordance and value training."""
import argparse
import json
from pathlib import Path

import numpy as np

from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.scale_collect import create_layout, observe, task_factory
from pointworld_robotwin_train.shape_spectrum import HOLDOUT, register_shapes
from pointworld_robotwin_train.warmstart import route_target
from pointworld_robotwin_v2.contact import contact_rollout
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI


def action_score(path, pose, planner, obstacles):
    for geometry,obstacle in obstacles:
        low = path[1:,2]<.795
        if low.any() and (geometry.distance(obstacle.local(path[1:,:2][low]))<.016).any():
            return 1e3
    future = contact_rollout(path,pose,geometry=planner.geometry)
    end,_ = planner.pose_cost(future[-1])
    progress = .22*min(planner.pose_cost(item)[0] for item in future[5::5])
    distance = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    return end+progress+.025*distance


def state_pose(matrix):
    return Pose(matrix[:2,3],float(np.arctan2(matrix[1,0],matrix[0,0])))


def select_points(xyz,normal,limit=160):
    order = np.lexsort((xyz[:,1],xyz[:,0]))
    take = order[np.linspace(0,len(order)-1,limit,dtype=int)]
    return np.column_stack([xyz[take],normal[take]]).astype(np.float32)


def run(make_task,robotwin,gripper,shape,seed,budget,slot,pool):
    rng = np.random.default_rng(seed)
    geometry = Geometry(shape)
    env = make_task()
    trajectory = []
    success = False
    try:
        for _ in range(20):
            try:
                layout,regions,start_xy,goal = create_layout(rng,shape,slot,pool,near_goal=False)
                break
            except ValueError:
                continue
        else:
            raise ValueError('Could not generate a valid long-budget scene')
        env.layout,env.rng,env.views = layout,rng,2
        env.has_targets = len(layout)>1
        env.target_layout = regions if env.has_targets else []
        env.setup(robotwin,seed)
        env.position_pusher(start_xy)
        planner = MPPI(None,goal,seed,env.path_costs,horizon=30,geometry=geometry,precision=True)
        for step in range(budget):
            matrices = env.poses()
            pose = state_pose(matrices[0])
            if planner.pose_cost(pose)[1]>=.90 and abs(float(matrices[0,2,3])-.755)<.01:
                success = True
                break
            planner.fine = np.linalg.norm(pose.xy-goal.xy)<.035 and abs(planner.angle_difference(pose.yaw-goal.yaw))<.35
            tip = env.tip_position()
            obstacles = [(Geometry(spec[0]),state_pose(matrix)) for spec,matrix in zip(layout[1:],matrices[1:])]
            candidates = planner.contact_routes(tip,pose)
            if not candidates:
                break
            candidates = candidates[:16]
            costs = np.asarray([action_score(path,pose,planner,obstacles) for path in candidates])
            chosen = None
            for index in np.argsort(costs)[:5]:
                if costs[index]<500 and env.path_costs(candidates[index][None])[0]<500:
                    chosen = candidates[index]; break
            if chosen is None:
                break
            target = route_target(chosen,pose,geometry)
            observation = observe(env,gripper,rng)
            mask = observation['labels']==0
            cloud = select_points(observation['points'][mask],observation['normals'][mask])
            goal_cloud = goal.world(geometry.samples[::max(1,len(geometry.samples)//128)])
            goal_cloud = goal_cloud[np.linspace(0,len(goal_cloud)-1,128,dtype=int)]
            contact = np.zeros(4,dtype=np.float32) if target is None else target
            moves = np.linalg.norm(np.diff(chosen,axis=0),axis=1)
            last = int(np.flatnonzero(moves>1e-5)[-1]+1) if (moves>1e-5).any() else 1
            # Finish the approach before counting the contact-phase execution cap.
            # Fine routes use 4 mm spacing, so four moves may still end in free space.
            touch = (chosen[1:,2]<.775)&(moves>1e-3)&(geometry.distance(pose.local(chosen[1:,:2]))<.017)
            first_touch = np.flatnonzero(touch)
            execute = min(last,int(first_touch[0])+(4 if planner.fine else 5)) if len(first_touch) else min(last,16)
            executed = 0
            for waypoint in chosen[1:execute+1]:
                if not env.move_tip(waypoint,.1):
                    break
                executed+=1
            env.settle()
            if not executed:
                break
            trajectory.append(dict(cloud=cloud,goal_cloud=goal_cloud.astype(np.float32),tip=tip.astype(np.float32),
                                   current_pose=np.r_[pose.xy,pose.yaw].astype(np.float32),
                                   goal_pose=np.r_[goal.xy,goal.yaw].astype(np.float32),contact=contact,
                                   contact_valid=target is not None,path=chosen.astype(np.float32),executed=executed))
        final_matrix = env.poses()[0]
        final_pose = state_pose(final_matrix)
        coverage = planner.pose_cost(final_pose)[1]
        success = bool(coverage>=.90 and abs(float(final_matrix[2,3])-.755)<.01)
        return trajectory,success,coverage
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shard',type=int,required=True)
    p.add_argument('--target',type=int,required=True)
    p.add_argument('--budget',type=int,default=70)
    p.add_argument('--max-attempts',type=int,default=20000)
    p.add_argument('--fixed-shape')
    args = p.parse_args()
    pool = register_shapes()
    root = Path.home()/'RoboTwin'
    args.output.mkdir(parents=True,exist_ok=True)
    maker = task_factory(root,args.root/'assets',pool+list(HOLDOUT))
    gripper = GripperSurface(root/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
    successes = len(list(args.output.glob('success-*.npz')))
    for index in range(args.max_attempts):
        if successes>=args.target:
            break
        if any(args.output.glob(f'*-{index:05d}.npz')):
            continue
        seed = 3000000+args.shard*50000+index
        shape = args.fixed_shape or pool[(index*13+args.shard)%len(pool)]
        coverage = 0.
        try:
            trace,success,coverage = run(maker,root,gripper,shape,seed,args.budget,index,pool)
        except (ValueError,RuntimeError) as exc:
            print('EXPERT_SETUP_FAILURE',seed,str(exc),flush=True)
            trace,success=[],False
        arrays = {key:np.asarray([row[key] for row in trace]) for key in trace[0]} if trace else {}
        name = 'success' if success else 'failure'
        out = args.output/f'{name}-{index:05d}.npz'
        temporary = out.with_suffix('.tmp.npz')
        np.savez_compressed(temporary,**arrays,seed=seed,shape=shape,success=success,coverage=coverage,budget=args.budget)
        temporary.replace(out)
        successes += int(success)
        print('EXPERT',json.dumps(dict(seed=seed,shape=shape,success=success,coverage=coverage,steps=len(trace),successes=successes)),flush=True)
    if successes<args.target:
        raise RuntimeError(f'Only {successes} verified successes from {args.max_attempts} attempts')


if __name__=='__main__':
    main()
