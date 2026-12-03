"""Train a privileged contact-route selector with PPO in parallel RoboTwin scenes."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


BUDGET = 20
ROUTES = 16
FEATURES = 28


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(FEATURES,96),nn.Tanh(),nn.Linear(96,96),nn.Tanh())
        self.logits = nn.Linear(96,1)
        self.value = nn.Sequential(nn.Linear(96,64),nn.Tanh(),nn.Linear(64,1))

    def forward(self,inputs,mask):
        latent = self.encode(inputs)
        actor = self.logits(latent).squeeze(-1).masked_fill(~mask,-1e9)
        critic = self.value(latent.masked_fill(~mask[...,None],-1e4).amax(1)).squeeze(-1)
        return Categorical(logits=actor),critic


class Simulation:
    def __init__(self,index,seed,root,wide_yaw=False):
        from pointworld_robotwin_train.scale_collect import task_factory
        from pointworld_robotwin_train.shape_spectrum import HOLDOUT, register_shapes
        self.pool = register_shapes()
        self.robotwin = Path.home()/'RoboTwin'
        self.make = task_factory(self.robotwin,root/'assets',self.pool+list(HOLDOUT))
        self.seed = seed+100000*index
        self.wide_yaw = wide_yaw
        self.index = -1
        self.env = None

    def reset(self):
        from pointworld_robotwin_train.geometry import Geometry
        from pointworld_robotwin_train.scale_collect import create_layout
        from pointworld_robotwin_v2.geometry import Pose
        from pointworld_robotwin_v2.mppi import MPPI
        if self.env is not None:
            self.env.close()
        self.index += 1
        seed = self.seed+self.index
        rng = np.random.default_rng(seed)
        self.shape = 'T' if self.index%2==0 else self.pool[int(rng.integers(len(self.pool)))]
        layout, _, tip, goal = create_layout(rng,self.shape,4,self.pool,near_goal=False)
        # Mix the matched small-yaw task with progressively harder rotations.
        extent = .35 if self.index%3==0 else min(np.pi,.85+self.index*.007)
        if self.wide_yaw and self.index%3==2:
            deviation = rng.uniform(2*np.pi/3,np.pi)*rng.choice([-1,1])
        else:
            deviation = rng.uniform(-extent,extent)
        self.initial_yaw_deg = float(np.degrees(abs(deviation)))
        goal = Pose(goal.xy,layout[0][2]+deviation)
        self.geometry = Geometry(self.shape)
        self.goal = goal
        self.step_index = 0
        self.env = self.make()
        self.env.layout,self.env.rng,self.env.views = layout,rng,2
        self.env.has_targets,self.env.target_layout = False,[]
        self.env.setup(self.robotwin,seed)
        self.env.position_pusher(tip)
        self.planner = MPPI(None,goal,seed,self.env.path_costs,horizon=30,geometry=self.geometry,precision=True)
        return self.observe()

    def observe(self):
        from pointworld_robotwin_train.scale_expert import state_pose
        matrix = self.env.poses()[0]
        pose = state_pose(matrix)
        tip = self.env.tip_position()
        distance = np.linalg.norm(pose.xy-self.goal.xy)
        yaw = self.planner.angle_difference(self.goal.yaw-pose.yaw)
        self.planner.fine = distance<.035 and abs(yaw)<.35
        self.coverage = self.planner.pose_cost(pose)[1]
        self.pose = pose
        self.height = float(matrix[2,3])
        self.routes = [np.repeat(tip[None],31,axis=0),*self.planner.contact_routes(tip,pose)[:ROUTES-1]]
        local_tip = pose.local(tip[:2])/.18
        goal = pose.local(self.goal.xy)/.18
        dimensions = np.ptp(self.geometry.polygon,axis=0)/.18
        features = np.zeros((ROUTES,FEATURES),np.float32)
        for i,path in enumerate(self.routes):
            local = pose.local(path[[3,6,10,16,22,30],:2])/.18
            features[i] = np.r_[goal,local_tip,(tip[2]-.755)/.08,
                                np.sin(yaw),np.cos(yaw),self.coverage,self.step_index/BUDGET,
                                dimensions,len(self.geometry.polygon)/16.,local.ravel(),
                                (path[[3,10,22,30],2]-.755)/.08]
        return features,np.arange(ROUTES)<len(self.routes)

    def step(self,action):
        path = self.routes[action]
        old_pose, old_coverage = self.pose,self.coverage
        goal = self.goal
        motion = np.linalg.norm(np.diff(path,axis=0),axis=1)
        hits = np.flatnonzero((path[1:,2]<.775)&(motion>.001)&
                             (self.geometry.distance(self.pose.local(path[1:,:2]))<.017))
        last = int(np.flatnonzero(motion>1e-5)[-1]+1) if (motion>1e-5).any() else 1
        limit = min(last,int(hits[0])+(3 if self.planner.fine else 5)) if len(hits) else min(last,16)
        reached = self.env.path_costs(path[None])[0]<500
        if reached:
            for waypoint in path[1:limit+1]:
                if not self.env.move_tip(waypoint,.1):
                    reached = False
                    break
        self.env.settle()
        self.step_index += 1
        new = self.observe()
        dropped = abs(self.height-.755)>=.015
        success = self.coverage>=.9 and abs(self.height-.755)<.01
        done = success or dropped or self.step_index>=BUDGET
        old_error = np.linalg.norm(old_pose.xy-goal.xy)+.035*abs(self.planner.angle_difference(old_pose.yaw-goal.yaw))
        error = np.linalg.norm(self.pose.xy-goal.xy)+.035*abs(self.planner.angle_difference(self.pose.yaw-goal.yaw))
        reward = 2.5*(self.coverage-old_coverage)+6*(old_error-error)-.07-.15*(not reached)
        reward += 3.*success-1.*dropped-.4*(done and not success)
        info = dict(success=bool(success),shape=self.shape,steps=self.step_index,coverage=self.coverage,
                    initial_yaw_deg=self.initial_yaw_deg)
        return new,float(reward),done,info


def worker(connection,index,seed,root):
    try:
        sim = Simulation(index,seed,root)
        connection.send(sim.reset())
        while True:
            action = connection.recv()
            if action is None:
                break
            observation,reward,done,info = sim.step(action)
            connection.send((sim.reset() if done else observation,reward,done,info))
    except Exception:
        import traceback
        connection.send(('worker_error',traceback.format_exc()))
    finally:
        connection.close()


def receive(connection):
    reply = connection.recv()
    if isinstance(reply[0],str) and reply[0]=='worker_error':
        raise RuntimeError(reply[1])
    return reply


def save(path,payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload,temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--updates',type=int,default=150)
    parser.add_argument('--rollout',type=int,default=48)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    net = Selector().to(device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=3e-4)
    checkpoint = args.output/'latest.pt'
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location=device,weights_only=True)
        start = int(state['update'])
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
    context = mp.get_context('spawn')
    children,links = [],[]
    for index in range(args.workers):
        parent,child = context.Pipe()
        process = context.Process(target=worker,args=(child,index,args.seed+start*2000,args.root),daemon=True)
        process.start()
        child.close()
        links.append(parent)
        children.append(process)

    def tensor(data):
        features,masks = zip(*data)
        return torch.as_tensor(np.stack(features),device=device),torch.as_tensor(np.stack(masks),device=device)

    try:
        observation = tensor([receive(link) for link in links])
        for update in range(start+1,args.updates+1):
            samples,finished = [],[]
            for _ in range(args.rollout):
                with torch.no_grad():
                    distribution,value = net(*observation)
                    action = distribution.sample()
                    old = distribution.log_prob(action)
                for link,item in zip(links,action.tolist()):
                    link.send(item)
                next_obs,reward,done,info = zip(*(receive(link) for link in links))
                samples.append((*observation,action,old,value,torch.tensor(reward,dtype=torch.float32,device=device),
                                torch.tensor(done,dtype=torch.bool,device=device)))
                finished.extend(item for item,terminal in zip(info,done) if terminal)
                observation = tensor(next_obs)
            features,masks,actions,old,values,rewards,done = map(torch.stack,zip(*samples))
            with torch.no_grad():
                future = net(*observation)[1]
                gae = torch.zeros_like(future)
                advantages = torch.zeros_like(values)
                for index in reversed(range(len(values))):
                    live = ~done[index]
                    residual = rewards[index]+.98*future*live-values[index]
                    gae = residual+.98*.95*live*gae
                    advantages[index] = gae
                    future = values[index]
                targets = (values+advantages).flatten()
                advantages = advantages.flatten()
                advantages = (advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(.001)
            features,masks,actions,old = (item.flatten(0,1) for item in (features,masks,actions,old))
            for _ in range(4):
                for batch in torch.randperm(len(actions),device=device).split(128):
                    policy,value = net(features[batch],masks[batch])
                    ratio = (policy.log_prob(actions[batch])-old[batch]).exp()
                    adv = advantages[batch]
                    loss = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                    loss += .5*(value-targets[batch]).square().mean()-.012*policy.entropy().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),.7,error_if_nonfinite=True)
                    optimizer.step()
            successes = [item for item in finished if item['success']]
            print('PPO',json.dumps(dict(update=update,episodes=len(finished),successes=len(successes),
                  successful_mean=float(np.mean([item['steps'] for item in successes])) if successes else None,
                  steps_per_update=args.workers*args.rollout)),flush=True)
            if update%5==0 or update in {1,args.updates}:
                save(checkpoint,dict(update=update,model=net.state_dict(),optimizer=optimizer.state_dict()))
    finally:
        for link,process in zip(links,children):
            if process.is_alive():
                try:
                    link.send(None)
                except (BrokenPipeError,EOFError):
                    pass
            link.close()
        for process in children:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__=='__main__':
    main()
