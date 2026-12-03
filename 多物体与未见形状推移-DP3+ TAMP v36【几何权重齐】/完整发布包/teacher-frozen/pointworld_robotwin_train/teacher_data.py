"""Evaluate PPO teachers and collect RGB-D transitions with physical outcomes."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from pointworld_robotwin_train.teacher_ppo import BUDGET, Selector, Simulation


def plan(model,observation):
    features,mask = observation
    with torch.inference_mode():
        policy,_ = model(torch.from_numpy(features[None]),torch.from_numpy(mask[None]))
    return policy.probs[0].numpy()


def capture(sim):
    from pointworld_robotwin_train.scale_collect import observe
    if not hasattr(sim,'gripper'):
        from pointworld_robotwin.perception import GripperSurface
        sim.gripper = GripperSurface(sim.robotwin/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
        sim.sensor_rng = np.random.default_rng(sim.seed+812)
    cloud = observe(sim.env,sim.gripper,sim.sensor_rng)
    fields = ('points','colors','normals','labels','robot0','robot_normals','base','view_rgb','view_depth','view_k','view_e')
    record = {field:cloud[field] for field in fields}
    record.update(pose=np.r_[sim.pose.xy,sim.pose.yaw],tip=sim.env.tip_position(),coverage=np.float32(sim.coverage))
    return record


def save_episode(file,sim,history,reward,actions,routes,final,info,preferences):
    temporary = file.with_suffix('.tmp.npz')
    # Background point counts can differ after occlusion. Use a joint length
    # and retain valid-point counts separately if downstream views need padding.
    arrays = {}
    point_fields = {'points','colors','normals','labels'}
    counts = np.array([len(row['points']) for row in history],np.int16)
    robot_counts = np.array([len(row['robot0']) for row in history],np.int16)
    for key in history[0]:
        values = [row[key] for row in history]
        if key in point_fields or key in {'robot0','robot_normals'}:
            count = counts if key in point_fields else robot_counts
            padded = np.full((len(values),max(count),*values[0].shape[1:]),-1 if key=='labels' else 0,
                             dtype=values[0].dtype)
            for index,value in enumerate(values):
                padded[index,:len(value)] = value
            arrays[key] = padded
        else:
            arrays[key] = np.stack(values)
    np.savez_compressed(temporary,**arrays,point_count=counts,robot_count=robot_counts,seed=sim.seed+sim.index,shape=sim.shape,
                        goal=np.r_[sim.goal.xy,sim.goal.yaw],reward=reward,action=actions,path=routes,
                        final_pose=final,success=info['success'],budget=BUDGET,preferences=np.asarray(preferences).reshape(-1,11))
    temporary.replace(file)


def rollout(sim,model,rng,collect=False,perturb=False,branch=False):
    observation = sim.reset()
    history,actions,rewards,routes,preferences = [],[],[],[],[]
    for step in range(BUDGET):
        probs = plan(model,observation)
        preferred = int(probs.argmax())
        choices = np.flatnonzero(observation[1])
        action = int(rng.choice(choices)) if perturb and rng.random()<.40 else preferred
        if collect:
            history.append(capture(sim))
            routes.append(sim.routes[action].copy())
        if branch and step==4 and len(choices)>1:
            from pointworld_robotwin_train.counterfactual import Snapshot
            snapshot = Snapshot(sim.env)
            tracking,servo = len(sim.env.tracking_errors),len(sim.env.servo_steps)
            failures,frames,ik = sim.env.ik_failures,sim.env.physics_frames,sim.env.ik_rejections
            alternative = int(rng.choice(choices[choices!=action]))
            _,other_reward,_,_ = sim.step(alternative)
            other_pose = np.r_[sim.pose.xy,sim.pose.yaw]
            snapshot.restore()
            del sim.env.tracking_errors[tracking:]
            del sim.env.servo_steps[servo:]
            sim.env.ik_failures,sim.env.physics_frames,sim.env.ik_rejections = failures,frames,ik
            sim.step_index -= 1
            sim.observe()
        observation,reward,done,info = sim.step(action)
        if branch and step==4 and len(choices)>1:
            preferences.append([step,action,alternative,reward,other_reward,*sim.pose.xy,
                                sim.pose.yaw,*other_pose])
        actions.append(action)
        rewards.append(reward)
        if done:
            break
    if collect:
        history.append(capture(sim))
    return info,history,rewards,actions,routes,np.r_[sim.pose.xy,sim.pose.yaw],preferences


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--success-target',type=int,default=0)
    p.add_argument('--negative-target',type=int,default=0)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    model = Selector().eval()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model'])
    sim = Simulation(0,args.seed,args.base,wide_yaw=True)
    rng = np.random.default_rng(args.seed)
    collect = bool(args.success_target or args.negative_target)
    rows = []
    good = len(list(args.output.glob('success-*.npz')))
    bad = len(list(args.output.glob('negative-*.npz')))
    for index in range(args.episodes):
        if collect and good>=args.success_target and bad>=args.negative_target:
            break
        if collect and any(args.output.glob(f'*-{index:06d}.npz')):
            sim.index = index
            continue
        info,history,reward,actions,routes,final,preferences = rollout(
            sim,model,rng,collect,perturb=collect and bad<args.negative_target and index%3==0,
            branch=collect and index%4==0)
        if collect:
            if info['success']:
                label = 'success'
                good += 1
            else:
                label = 'negative'
                bad += 1
            save_episode(args.output/f'{label}-{index:06d}.npz',sim,history,reward,actions,routes,final,info,preferences)
        rows.append(info)
        print('TEACHER',json.dumps(dict(seed=args.seed+index,**info,success_count=good,negative_count=bad)),flush=True)
    if collect:
        assert good>=args.success_target and bad>=args.negative_target,(good,bad)
    successes = [row for row in rows if row['success']]
    stats = dict(rows=rows,total=len(rows),successes=len(successes),
                 mean_successful_steps=mean(row['steps'] for row in successes) if successes else None,
                 collected_success=good,collected_negative=bad)
    temporary = args.output/'summary.tmp'
    temporary.write_text(json.dumps(stats,indent=2))
    temporary.replace(args.output/'summary.json')


if __name__=='__main__':
    main()
