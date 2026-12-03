"""Privileged SE(2) contact planning and local physics MPPI in RoboTwin."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from pointworld_robotwin_train.counterfactual import Snapshot
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.scale_collect import create_layout, task_factory
from pointworld_robotwin_train.scale_expert import state_pose
from pointworld_robotwin_train.shape_spectrum import HOLDOUT, register_shapes
from pointworld_robotwin_v2.geometry import Pose, rotation, wrap


MAX_REPLANS = 20
MAX_COMMANDS = 16
LIFT = .825
PUSH = .755


def other_angles(angle,order):
    return wrap(angle*order)/order


def interpolate(points,spacing):
    route = [np.asarray(points[0])]
    for goal,delta in zip(points[1:],spacing):
        start = route[-1]
        count = max(1,int(np.ceil(np.linalg.norm(goal-start)/delta)))
        route.extend(np.linspace(start,goal,count+1)[1:])
    return np.asarray(route)


class TorquePlanner:
    def __init__(self,env,shape,goal,rng,branches,precision_recovery=False,rotation_first=False):
        self.env = env
        self.geometry = Geometry(shape)
        self.goal = goal
        self.rng = rng
        self.branches = branches
        self.precision_recovery = precision_recovery
        self.rotation_first = rotation_first
        self.rotation_phase = False
        self.target_points = goal.world(self.geometry.samples)
        edges = self.geometry.edges
        self.normals = np.column_stack([-edges[:,1],edges[:,0]])/np.linalg.norm(edges,axis=1)[:,None]
        self.reference = env.poses()
        self.obstacles = [Geometry(spec[0]) for spec in env.layout[1:]] if precision_recovery else []
        self.recent = []

    def coverage(self,pose):
        return float(self.geometry.contains(pose.local(self.target_points)).mean())

    def bystander_motion(self,matrices):
        if len(matrices)==1:
            return 0.
        return float(np.linalg.norm(matrices[1:,:3,3]-self.reference[1:,:3,3],axis=1).max())

    def clean_success(self,matrices,drift):
        return (abs(float(matrices[0,2,3])-.755)<.01 and self.coverage(state_pose(matrices[0]))>=.90
                and drift<=.005)

    def predicted(self,pose,params):
        index,fraction,length,angle = params.T
        index = index.astype(int)
        basis = rotation(pose.yaw)
        normal = self.normals[index]
        point = self.geometry.polygon[index]+self.geometry.edges[index]*fraction[:,None]
        tangent = np.column_stack([-normal[:,1],normal[:,0]])
        direction = -normal*np.cos(angle[:,None])+tangent*np.sin(angle[:,None])
        lever = point-self.geometry.center
        torque = lever[:,0]*direction[:,1]-lever[:,1]*direction[:,0]
        # First-order planar limit-surface estimate. The real PhysX trajectories
        # resolve friction, contact breakage, tracking and concave edge effects.
        stroke = length/(1+torque**2/self.geometry.radius2)
        yaw = pose.yaw+stroke*torque/self.geometry.radius2
        center = pose.world(self.geometry.center)+stroke[:,None]*(direction@basis.T)
        offset = np.column_stack([self.geometry.center[0]*np.cos(yaw)-self.geometry.center[1]*np.sin(yaw),
                                 self.geometry.center[0]*np.sin(yaw)+self.geometry.center[1]*np.cos(yaw)])
        return center-offset,yaw

    def pose_cost(self,xy,yaw):
        distance = np.linalg.norm(xy-self.goal.xy,axis=-1)
        error = np.abs(other_angles(self.goal.yaw-yaw,self.geometry.symmetry))
        # Maintain workspace room for the next pusher approach.
        bound = np.maximum(np.abs(xy[...,0])-.185,0.)+np.maximum(np.abs(xy[...,1])-.145,0.)
        xy_weight, yaw_weight = (2.8,.75) if self.rotation_phase else (5.5,.28)
        return xy_weight*distance+yaw_weight*error+12*bound

    def proposal_grid(self,fine):
        lengths = [.004,.010,.019,.028] if fine else [.024,.046,.070]
        angles = (-.24,0.,.24)
        if self.rotation_phase:
            lengths = [.029,.053,.078,.097]
            angles = (-.42,-.21,0.,.21,.42)
        return np.asarray([(edge,fraction,length,angle) for edge in range(len(self.normals))
                           for fraction in (.17,.38,.62,.83) for length in lengths for angle in angles])

    def order(self,pose,params,tip,fine):
        xy,yaw = self.predicted(pose,params)
        score = self.pose_cost(xy,yaw)
        index = params[:,0].astype(int)
        anchor = pose.world(self.geometry.polygon[index]+params[:,1,None]*self.geometry.edges[index]+.038*self.normals[index])
        score += .22*np.linalg.norm(anchor-tip[:2],axis=1)
        if not fine:
            # One lookahead push allows a lever-arm rotation that initially
            # moves the centroid farther from the target.
            second = params[::7 if self.rotation_phase else 5]
            for item in np.argsort(score)[:18]:
                following = self.predicted(Pose(xy[item],yaw[item]),second)
                score[item] = .40*score[item]+.60*float(self.pose_cost(*following).min())
        return np.argsort(score)

    def route(self,pose,tip,param,clearance=.036,contact_gap=.012):
        edge,fraction,length,angle = param
        edge = int(edge)
        normal = self.normals[edge]
        tangent = np.array([-normal[1],normal[0]])
        local = self.geometry.polygon[edge]+fraction*self.geometry.edges[edge]
        normal = rotation(pose.yaw)@normal
        tangent = rotation(pose.yaw)@tangent
        contact = pose.world(local)
        pre = contact+clearance*normal
        low = contact+contact_gap*normal
        stroke = -normal*np.cos(angle)+tangent*np.sin(angle)
        end = low+length*stroke
        if self.geometry.distance(pose.local(pre))<(.019 if self.precision_recovery else .023):
            return None
        travel = np.linspace(tip[:2],pre,21)
        collide = self.geometry.distance(pose.local(travel))[2:].min()<.019
        # Check observed rigid obstacle shapes approximately with their XY radius;
        # below, actual PhysX bystander motion is also part of every score.
        matrices = self.env.poses()
        if self.obstacles:
            for geometry, matrix in zip(self.obstacles,matrices[1:]):
                obstacle = state_pose(matrix)
                collide |= geometry.distance(obstacle.local(travel)).min()<.022
                low_path = np.linspace(pre,end,14)
                if geometry.distance(obstacle.local(low_path)).min()<.015:
                    return None
        elif len(matrices)>1:
            center = matrices[1:,:2,3]
            collide |= (np.linalg.norm(travel[:,None]-center,axis=-1)<.085).any()
            if (np.linalg.norm(pre-center,axis=-1)<.048).any():
                return None
        if collide or tip[2]>.778:
            points = [tip,np.r_[tip[:2],LIFT],np.r_[pre,LIFT],np.r_[pre,PUSH]]
            spacing = [.035,.04,.035]
        else:
            points = [tip,np.r_[pre,PUSH]]
            spacing = [.034]
        points.extend([np.r_[low,PUSH],np.r_[end,PUSH]])
        spacing.extend([.012,.009 if length<.03 else .016])
        candidate = interpolate(points,spacing)
        if len(candidate)>MAX_COMMANDS+1 or (np.abs(candidate[:,0])>.28).any() or (candidate[:,1]>.22).any() or (candidate[:,1]<-.32).any():
            return None
        return candidate

    def evaluate(self,path):
        executed,drift = 0,0.
        for waypoint in path[1:]:
            if not self.env.move_tip(waypoint,.1):
                break
            executed += 1
            if len(self.reference)>1:
                drift = max(drift,self.bystander_motion(self.env.poses()))
        self.env.settle()
        matrices = self.env.poses()
        drift = max(drift,self.bystander_motion(matrices))
        pose = state_pose(matrices[0])
        overlap = self.coverage(pose)
        dropped = abs(float(matrices[0,2,3])-.755)>.014
        coverage_weight = .95 if self.precision_recovery and self.precision else .30
        cost = float(self.pose_cost(pose.xy,pose.yaw))+coverage_weight*(1-overlap)+.0015*executed+30*max(0.,drift-.002)
        if self.recent:
            repeats = [np.linalg.norm(pose.xy-past.xy)<.002 and abs(float(wrap(pose.yaw-past.yaw)))<.045
                       for past in self.recent]
            cost += .055*sum(repeats)
        failed = executed!=len(path)-1 or dropped or drift>.005
        if failed:
            cost += 3.
        if not failed and self.clean_success(matrices,drift):
            cost -= 2.
        return dict(cost=cost,executed=executed,drift=drift,coverage=overlap,valid=not failed,
                    pose=np.r_[pose.xy,pose.yaw],tip=self.env.tip_position(),matrices=matrices)

    def plan(self,pose,tip):
        yaw_error = abs(other_angles(pose.yaw-self.goal.yaw,self.geometry.symmetry))
        fine = np.linalg.norm(pose.xy-self.goal.xy)<.045 and yaw_error<.42
        self.rotation_phase = bool(self.rotation_first and yaw_error>(.45 if self.rotation_phase else .78))
        initial_coverage = self.coverage(pose) if self.precision_recovery else 0.
        self.precision = fine or initial_coverage>=.72
        params = self.proposal_grid(fine)
        order = self.order(pose,params,tip,fine)
        tested = []
        snapshot = Snapshot(self.env)
        errors, steps = len(self.env.tracking_errors),len(self.env.servo_steps)
        counters = {key:getattr(self.env,key) for key in ('ik_failures','ik_rejections','physics_frames')}

        def restore():
            snapshot.restore()
            del self.env.tracking_errors[errors:]
            del self.env.servo_steps[steps:]
            for key,value in counters.items():
                setattr(self.env,key,value)

        def branch(param,path=None):
            if path is None:
                path = self.route(pose,tip,param)
            if path is None:
                return
            result = self.evaluate(path)
            tested.append((param,path,result))
            restore()

        seen = set()
        try:
            for index in order:
                p = params[index]
                group = (int(p[0]),int(p[1]*2))
                if group in seen:
                    continue
                before = len(tested)
                branch(p)
                if len(tested)>before:
                    seen.add(group)
                if len(tested)>=self.branches:
                    break
            if not tested:
                return None,tested
            winner = min(tested,key=lambda entry:entry[2]['cost'])
            if self.rotation_phase and yaw_error-min(abs(other_angles(entry[2]['pose'][2]-self.goal.yaw,
                       self.geometry.symmetry)) for entry in tested if entry[2]['valid'] or entry is winner)<.10:
                # If contact slips, physically test alternative lever arms and
                # oblique strokes from the best analytically rotated outcomes.
                _,headings = self.predicted(pose,params)
                torque_order = np.argsort(np.abs(other_angles(headings-self.goal.yaw,self.geometry.symmetry)))
                used_edges = set()
                for index in torque_order:
                    proposal = params[index]
                    edge = int(proposal[0])
                    alternate = self.route(pose,tip,proposal,clearance=.045,contact_gap=.008)
                    if edge not in used_edges and alternate is not None:
                        branch(proposal,alternate)
                        used_edges.add(edge)
                    if len(used_edges)>=4:
                        break
                winner = min(tested,key=lambda entry:entry[2]['cost'])
            p = winner[0]
            start = len(tested)
            for delta in self.rng.normal(size=(4,3))*[.085,.006 if fine else .014,.15]:
                estimate = p.copy()
                estimate[1:] += delta
                estimate[1:] = np.clip(estimate[1:],[.10,.003,-.4],[.90,.082,.4])
                branch(estimate)
            neighbors = [winner,*tested[start:]]
            neighbors = [entry for entry in neighbors if entry[2]['valid']]
            if len(neighbors)>1:
                costs = np.asarray([entry[2]['cost'] for entry in neighbors])
                weight = np.exp(-(costs-costs.min())/.035)
                mean_param = np.average([entry[0] for entry in neighbors],axis=0,weights=weight)
                branch(mean_param)
            if (self.precision_recovery and self.precision and
                    max(entry[2]['coverage'] for entry in tested)<=initial_coverage+.045):
                # Probe millimetre pushes at the current contact, then vary where
                # contact begins on the next approach. All probes are scored
                # by PhysX; overlapping left/right modes are never averaged.
                if tip[2]<.768 and self.geometry.distance(pose.local(tip[:2]))<.037:
                    direction = self.goal.xy-pose.xy
                    direction /= max(np.linalg.norm(direction),1e-7)
                    for angle in (0.,-.56,.56,1.57,-1.57):
                        delta = (rotation(angle)@direction)*(.007 if angle==0. else .0045)
                        if np.linalg.norm(delta)>1e-5:
                            branch(p,np.asarray([tip,tip+np.r_[delta,0.]]))
                for entry in sorted(tested[:start],key=lambda value:value[2]['cost'])[:4]:
                    for stroke,gap in ((.0045,.006),(.011,.023)):
                        alternate = entry[0].copy()
                        alternate[2] = stroke
                        proposed = self.route(pose,tip,alternate,clearance=.026,contact_gap=gap)
                        if proposed is not None:
                            branch(alternate,proposed)
        finally:
            restore()
        return min(tested,key=lambda entry:entry[2]['cost']),tested


def scene(pool,shape,seed,hard,clutter):
    rng = np.random.default_rng(seed)
    for _ in range(30):
        try:
            slot = seed%3 if clutter else 4
            layout,regions,tip,goal = create_layout(rng,shape,slot,pool,near_goal=False)
            deviation = rng.uniform(2*np.pi/3,np.pi)*rng.choice([-1,1]) if hard else rng.uniform(-1.2,1.2)
            goal = Pose(goal.xy,layout[0][2]+deviation)
            if clutter:
                from pointworld_robotwin_train.shapes import footprint
                target = footprint(shape,goal.xy,goal.yaw)
                if any(target.distance(footprint(*actor))<.012 for actor in layout[1:]):
                    continue
            return layout,[(shape,goal),*regions[1:]],tip,goal,rng,float(np.degrees(abs(deviation)))
        except ValueError:
            continue
    raise ValueError('Cannot construct a clear goal and initial pose')


def run(factory,robotwin,shape,seed,pool,hard,clutter,branches,collect=None,precision_recovery=False,rotation_first=False):
    layout,regions,tip,goal,rng,deviation = scene(pool,shape,seed,hard,clutter)
    env = factory()
    env.layout,env.rng,env.views = layout,rng,2
    env.has_targets,env.target_layout = bool(clutter),regions
    result = dict(seed=seed,shape=shape,hard=hard,clutter=clutter,initial_yaw_deg=deviation,success=False,
                  steps=0,commands=0,status='time_limit',coverage=0.,drift_mm=0.,trace=[])
    try:
        env.setup(robotwin,seed)
        env.position_pusher(tip)
        planner = TorquePlanner(env,shape,goal,rng,branches,precision_recovery,rotation_first)
        result['goal'] = goal.json()
        before = env.poses()
        if np.linalg.norm(before[0,:2,3]-layout[0][1])>.008:
            raise ValueError('Initialization moved the target block')
        peak = 0.
        captured = []
        for _ in range(MAX_REPLANS):
            pose = state_pose(env.poses()[0])
            winner,tested = planner.plan(pose,env.tip_position())
            if winner is None or not winner[2]['valid']:
                result['status'] = 'no_feasible_push'
                break
            if collect:
                captured.append(collect.observe(env,tested,winner))
            actual = planner.evaluate(winner[1])
            peak = max(peak,actual['drift'])
            planner.recent = (planner.recent+[pose])[-4:]
            result['steps']+=1
            result['commands']+=actual['executed']
            result['coverage']=actual['coverage']
            result['drift_mm']=peak*1000
            result['trace'].append(dict(pose=actual['pose'].tolist(),coverage=actual['coverage'],
                drift_mm=actual['drift']*1000,branches=len(tested),commands=actual['executed'],
                rotation_phase=planner.rotation_phase,
                predicted_replay_delta_mm=1000*float(np.linalg.norm(actual['pose'][:2]-winner[2]['pose'][:2]))))
            if planner.clean_success(actual['matrices'],peak):
                result.update(success=True,status='success')
                break
            if not actual['valid']:
                result['status']='execution_failed'
                break
        if collect and captured:
            collect.save(seed,shape,goal,captured,env,result)
    finally:
        env.close()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--branches',type=int,default=8)
    p.add_argument('--hard',action='store_true')
    p.add_argument('--clutter',action='store_true')
    p.add_argument('--precision-recovery',action='store_true')
    p.add_argument('--rotation-first',action='store_true')
    p.add_argument('--shape',default='T')
    args = p.parse_args()
    pool = register_shapes()
    robotwin = Path.home()/'RoboTwin'
    maker = task_factory(robotwin,args.assets,pool+list(HOLDOUT))
    args.output.mkdir(parents=True,exist_ok=True)
    rows = []
    for index in range(args.episodes):
        seed = args.seed+index
        path = args.output/f'{seed}.json'
        if path.is_file():
            rows.append(json.loads(path.read_text()))
            continue
        shape = args.shape if args.shape!='mixed' else pool[seed%len(pool)]
        try:
            row = run(maker,robotwin,shape,seed,pool,args.hard,args.clutter,args.branches,
                      precision_recovery=args.precision_recovery,rotation_first=args.rotation_first)
        except (RuntimeError,ValueError) as exc:
            row = dict(seed=seed,shape=shape,hard=args.hard,clutter=args.clutter,success=False,status='error',error=str(exc))
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(row,indent=2))
        temporary.replace(path)
        rows.append(row)
        print('TORQUE',json.dumps({key:value for key,value in row.items() if key!='trace'}),flush=True)
    success = [row for row in rows if row['success']]
    print('TOTAL',len(success),len(rows),mean(row['steps'] for row in success) if success else None,flush=True)


if __name__=='__main__':
    main()
