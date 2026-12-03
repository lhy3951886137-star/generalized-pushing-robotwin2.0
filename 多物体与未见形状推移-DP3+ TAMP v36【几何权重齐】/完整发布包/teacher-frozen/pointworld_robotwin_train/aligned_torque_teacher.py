"""Privileged torque proposals with the student's exact physical command contract.

Runs only after same-version physics passes. Validation and pilot recording use
identical per-command RGB-D capture cadence. GT is teacher-only proposal/physics
information; policy data exposes present RGB-D, the tip and a goal cloud.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.aligned_pilot_gate import require_phase1, require_teacher
from pointworld_robotwin_train.benchmark import rgbd_scene, score
from pointworld_robotwin_train.command_episode import PROTECTED, audit_episode
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.oracle import PhysicsOracle
from pointworld_robotwin_train.scale_collect import task_factory
from pointworld_robotwin_train.scale_expert import state_pose
from pointworld_robotwin_train.shape_spectrum import HOLDOUT, register_shapes
from pointworld_robotwin_train.torque_teacher import TorquePlanner, scene, other_angles
from pointworld_robotwin_v2.control_contract import contract
from pointworld_robotwin_v2.mppi import MPPI
from pointworld_robotwin_v2.geometry import rotation,Pose


class AlignedTeacher(MPPI):
    def __init__(self, env, goal, seed, geometry, profile):
        model = PhysicsOracle(exact_pose_scores=True)
        model.env = env
        super().__init__(model, goal, seed, env.path_costs, samples=48, iterations=2,
                         horizon=30, contact_weight=0., precision=True,
                         geometry=geometry, control_profile=profile)
        self.env = env
        self.torque = TorquePlanner(env, 'T', goal, np.random.default_rng(seed), 12,
                                    precision_recovery=True, rotation_first=True)
        self.teacher_recent=[]

    def costs(self,predicted,paths,controls,observed,pose,reachability,pose_rollouts=None):
        values,records=super().costs(predicted,paths,controls,observed,pose,reachability,pose_rollouts=pose_rollouts)
        if not getattr(self.dynamics,'exact_pose_scores',False):return values,records
        ids=np.flatnonzero(np.asarray(reachability)<500.)
        heights=self.dynamics.oracle_height_rollouts
        tracked=self.dynamics.oracle_tracking_rollouts
        states=self.dynamics.oracle_pose_rollouts
        assert len(ids)==len(heights)==len(tracked)==len(states)
        prefix=self.execution_commands
        for local,index in enumerate(ids):
            record=records[index]
            endpoint=record['predicted_pose']
            repeats=sum(np.linalg.norm(np.asarray(endpoint['xy'])-past.xy)<.002 and
                        abs(self.angle_difference(endpoint['yaw']-past.yaw))<.045 for past in self.teacher_recent)
            penalty=.055*repeats
            values[index]+=penalty
            prefix_valid=bool(tracked[local,prefix] and abs(heights[local,prefix]-.755)<.01)
            immediate=prefix_valid and record['predicted_execution_prefix_coverage']>=.90
            horizon_valid=bool(tracked[local,-1] and abs(heights[local,-1]-.755)<.01)
            bonus=0.
            if immediate:
                state=states[local,prefix]
                # Task is finished at the actually executed prefix; an unexecuted
                # remainder must not veto this physical success.
                prefix_cost=self.pose_cost(Pose(state[:2],float(state[2])))[0]
                values[index]=-2.+prefix_cost
                bonus=-2.
            elif not prefix_valid:
                values[index]+=3.
            elif horizon_valid and record['predicted_coverage']>=.90:
                moving=np.flatnonzero(np.linalg.norm(controls[index],axis=-1)>1e-5)
                length=int(moving[-1]+1) if len(moving) else 0
                bonus=-.8*(.98**length)
                values[index]+=bonus+.0015*length
            record.update(teacher_revisit_penalty=penalty,teacher_goal_bonus=bonus,
                          teacher_prefix_valid=prefix_valid,teacher_prefix_is_terminal=immediate)
        return values,records

    def plan(self, current, observed, control_observation):
        self.control_observation=control_observation
        actual=state_pose(self.env.poses()[0])
        self.teacher_recent=(self.teacher_recent+[actual])[-4:]
        path,future,info=super().plan(current,observed,actual)
        info['teacher_planning_pose']=info['observed_pose']
        info['observed_pose']=control_observation.json()
        info['teacher_planning_uses_current_GT']=True
        info['execution_phase_uses_student_RGBD']=True
        info['selected_max_tip_z_m']=float(path[:,2].max())
        info['current_tip']=np.asarray(current).tolist()
        info['contact_landing_guard']='free_to_contact_only_low_height_corrections_allowed'
        return path,future,info

    def legal_paths(self, paths, pose):
        paths=super().legal_paths(paths,pose)
        control=getattr(self,'control_observation',pose)
        return super().legal_paths(paths,control)

    def compact_route(self, pose, current, parameter):
        edge,fraction,length,angle=parameter;edge=int(edge)
        normal=rotation(pose.yaw)@self.torque.normals[edge]
        tangent=np.array([-normal[1],normal[0]])
        contact=pose.world(self.geometry.polygon[edge]+fraction*self.geometry.edges[edge])
        pre=contact+.028*normal;low=contact+.011*normal
        end=low+length*(-normal*np.cos(angle)+tangent*np.sin(angle))
        if self.geometry.distance(pose.local(pre))<.022:return None
        waypoints=[]
        travel=np.linspace(current[:2],low,25)[1:-2]
        direct=(current[2]<.775 and np.linalg.norm(current[:2]-low)<.045 and
                not (self.geometry.distance(pose.local(travel))<.010).any())
        if direct:
            waypoints=[np.r_[low,.755],np.r_[end,.755]]
        else:
            travel=np.linspace(current[:2],pre,25)[1:]
            blocked=(self.geometry.distance(pose.local(travel))<.014).any()
            if blocked or current[2]>.778:
                if current[2]<.780:waypoints.append(np.r_[current[:2],.805])
                waypoints.append(np.r_[pre,.805])
            waypoints.extend([np.r_[pre,.755],np.r_[low,.755],np.r_[end,.755]])
        compact=[];previous=np.asarray(current)
        for point in waypoints:
            if np.linalg.norm(point-previous)>1e-5:compact.append(point);previous=point
        path=self.route(current,compact,self.max_delta)
        if (np.abs(path[:,0])>.29).any() or (path[:,1]<-.33).any() or (path[:,1]>.23).any():return None
        return self.legal_paths(path[None],pose)[0]

    def true_local_recovery(self, current, pose):
        if current[2]>=.775 or self.pose_cost(pose)[1]<.72:return []
        gap=float(self.geometry.distance(pose.local(current[:2])))
        if not .002<=gap<=.045:return []
        direction=self.goal.xy-pose.xy
        if np.linalg.norm(direction)<1e-6:direction=pose.xy-current[:2]
        direction=direction/max(float(np.linalg.norm(direction)),1e-9)
        paths=[]
        for stroke in (.007,.014):
            length=float(np.clip(gap-.010+stroke,.006,.035))
            for angle in (0.,-.56,.56,1.57):
                endpoint=np.asarray(current).copy();endpoint[:2]+=length*(rotation(angle)@direction)
                if abs(endpoint[0])>.29 or not -.33<=endpoint[1]<=.23:continue
                path=self.route(current,[endpoint],self.max_delta)
                paths.append(self.legal_paths(path[None],pose)[0])
        return paths

    def contact_routes(self, current, observed_pose):
        observed = super().contact_routes(current, observed_pose)
        actual = state_pose(self.env.poses()[0])
        yaw = abs(other_angles(actual.yaw-self.goal.yaw, self.geometry.symmetry))
        self.torque.rotation_phase = bool(yaw > (.45 if self.torque.rotation_phase else .78))
        fine = np.linalg.norm(actual.xy-self.goal.xy) < .045 and yaw < .42
        params = self.torque.proposal_grid(fine)
        order = self.torque.order(actual, params, current, fine)
        paths, used = [], set()
        for index in order:
            parameter = params[index]
            key = (int(parameter[0]), int(parameter[1]*2))
            if key in used:
                continue
            path = self.compact_route(actual, current, parameter)
            if path is None:
                continue
            path = np.concatenate([path, np.repeat(path[-1:], max(0, self.horizon+1-len(path)), 0)])
            path = self.legal_paths(path[None, :self.horizon+1].astype(np.float32), observed_pose)[0]
            used.add(key)
            paths.append(path)
            if len(paths) == 12:
                break
        return self.true_local_recovery(current,actual)+paths+observed


def capture(env, gripper, rng):
    robot, normals = gripper.world_points(env.articulation)
    observation = rgbd_scene(env.capture_clip(False), robot, rng)
    xyz = observation['points'][observation['object_mask']]
    valid = min(len(xyz), 512)
    indices = rng.choice(len(xyz), valid, replace=False)
    cloud = np.zeros((512, 3), np.float32)
    cloud[:valid] = xyz[indices]
    mask = np.arange(512) < valid
    return observation, robot, normals, cloud, mask


def run(factory, robotwin, pool, gripper, seed, hard, profile, output, save_success=False):
    if seed in PROTECTED:
        raise ValueError('Protected evaluation seed cannot be a teacher-data seed')
    layout, _, tip, goal, rng, deviation = scene(pool, 'T', seed, hard, False)
    env = factory(); env.layout, env.rng, env.views = layout, rng, 2; env.has_targets = False
    geometry = Geometry('T')
    row = dict(seed=seed, hard=hard, initial_yaw_degrees=deviation, success=False,
               status='time_limit', steps=0, commands=0, control_profile=profile,
               teacher_privilege='current_GT_planning_and_physics_scores_RGBD_execution_phase_caps', samples=48, iterations=2, horizon=30)
    fields = {k: [] for k in ('points', 'point_mask', 'tips', 'poses', 'coverage', 'commands',
                              'planned_origins', 'command_step_limits', 'executed_frames',
                              'settle_frames', 'prefix_end', 'prefix_observed_coverage')}
    try:
        env.setup(robotwin, seed); env.position_pusher(tip)
        planner = AlignedTeacher(env, goal, seed, geometry, profile)
        base = env.articulation.get_root_pose().to_transformation_matrix()
        observed_pose = None
        observation, robot, normals, cloud, mask = capture(env, gripper, rng)
        def factual(cloud, mask):
            fields['points'].append(cloud); fields['point_mask'].append(mask)
            fields['tips'].append(env.tip_position().copy()); fields['poses'].append(env.poses().copy())
            fields['coverage'].append(score(env, geometry, goal)['coverage'])
        factual(cloud, mask)
        with (output/f'{seed}-steps.jsonl').open('w') as stream:
            for step in range(1, 21):
                observed_pose = geometry.fit(observation['top_points'], observed_pose)
                planner.dynamics.observe(observation, robot, normals, base)
                path, _, info = planner.plan(env.tip_position(), observation['points'][observation['object_mask']], observed_pose)
                length = info['execution_commands']; executed = 0; tracking_failed = False
                fields['prefix_observed_coverage'].append(info['observed_coverage'])
                for index in range(1, length+1):
                    before = env.physics_frames
                    tracked = env.move_tip(path[index], .1)
                    command_frames = env.physics_frames-before
                    settled = 0
                    if index == length or not tracked:
                        before = env.physics_frames; env.settle(); settled = env.physics_frames-before
                    low = min(path[index-1, 2], path[index, 2]) < .775
                    near = min(geometry.distance(observed_pose.local(path[index-1, :2])),
                               geometry.distance(observed_pose.local(path[index, :2]))) < .025
                    limit = planner.fine_step if planner.fine and low and near else planner.max_delta
                    fields['commands'].append(path[index].copy())
                    fields['planned_origins'].append(path[index-1].copy())
                    fields['command_step_limits'].append(limit)
                    fields['executed_frames'].append(command_frames)
                    fields['settle_frames'].append(settled)
                    fields['prefix_end'].append(index == length or not tracked)
                    observation, robot, normals, cloud, mask = capture(env, gripper, rng)
                    factual(cloud, mask)
                    executed += 1
                    if not tracked:
                        tracking_failed = True; break
                planner.advance(executed)
                metrics = score(env, geometry, goal)
                row.update(metrics, steps=step, commands=len(fields['commands']))
                stream.write(json.dumps(dict(step=step, metrics=metrics, executed=executed, plan=info))+'\n');stream.flush()
                print('ALIGNED_TEACHER', seed, step, round(metrics['coverage'], 4), flush=True)
                if tracking_failed:
                    row.update(success=False, status='tracking_failure'); break
                if row['success']:
                    row['status'] = 'success'; break
        if save_success and row['success']:
            resolved = contract(profile).json()
            meta = dict(schema='live_command_episode_v1', label_source='live_simulator',
                        interpolated_labels=False, contract=resolved, teacher_privilege=row['teacher_privilege'],
                        samples=48, iterations=2, horizon=30, settle_frames_per_prefix=25,
                        points_source='actual_RGBD_object_surface_without_replacement',
                        goal_source='known_target_CAD_top_surface', physical_command_discount=.98)
            goal_xy = goal.world(geometry.samples[np.linspace(0, len(geometry.samples)-1, 256, dtype=int)])
            goal_cloud = np.column_stack([goal_xy, np.full(256, .771)]).astype(np.float32)
            arrays = {k: np.asarray(v) for k, v in fields.items()}
            arrays.update(seed=np.array(seed), hard=np.array(hard), success=np.array(True),
                          goal_points=goal_cloud, metadata_json=np.array(json.dumps(meta)))
            tmp = output/f'{seed}.tmp.npz'; final = output/f'success-{seed}.npz'
            np.savez_compressed(tmp, **arrays)
            audit = audit_episode(tmp, resolved)
            tmp.replace(final); row['trajectory'] = str(final); row['trajectory_sha256'] = audit['sha256']
    except (RuntimeError, ValueError, AssertionError) as exc:
        row.update(success=False, status='error', error=str(exc))
    finally:
        env.close()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase1-root', type=Path, required=True)
    p.add_argument('--baseline-root', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--profile', default='adaptive-v6')
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=4)
    p.add_argument('--mode', choices=['validate', 'pilot'], default='validate')
    p.add_argument('--teacher-validation', type=Path)
    p.add_argument('--quota', type=int, default=625)
    p.add_argument('--max-new-scenes', type=int, default=16)
    a = p.parse_args(); assert 0 <= a.shard < a.shards
    resolved = contract(a.profile).json()
    require_phase1(a.phase1_root, resolved, baseline_root=a.baseline_root)
    if a.mode == 'pilot':
        if not a.teacher_validation:
            p.error('Pilot requires completed matched teacher validation')
        require_teacher(a.teacher_validation, resolved)
        if a.quota*a.shards not in range(2500, 3001):
            p.error('Pilot must contain2500–3000 successful episodes')
    a.root.mkdir(parents=True, exist_ok=True)
    output = a.root/f'{a.mode}-{a.shard}'; output.mkdir(exist_ok=True)
    pool = register_shapes(); base = Path.home()/'pointworld-robotwin'; robotwin = Path.home()/'RoboTwin'
    factory = task_factory(robotwin, base/'scale-4a-v1/assets', pool+list(HOLDOUT))
    gripper = GripperSurface(robotwin/'assets/embodiments/franka-panda/panda.urdf', points_per_link=95)
    if a.mode == 'validate':
        tasks = [(74804000+i, False) for i in range(20)]+[(74805000+i, True) for i in range(20)]
        tasks = tasks[a.shard::a.shards]
    else:
        tasks = [(76000000+a.shard*100000+i, bool(i % 2)) for i in range(a.quota*3)]
    completed = 0
    for seed, hard in tasks:
        dest = output/f'{seed}.json'
        if dest.exists():
            continue
        if a.mode == 'pilot':
            rows = [json.loads(path.read_text()) for path in output.glob('[0-9]*.json')]
            successes = sum(row['success'] for row in rows)
            if successes >= a.quota:
                return
        row = run(factory, robotwin, pool, gripper, seed, hard, a.profile, output, save_success=a.mode == 'pilot')
        tmp = dest.with_suffix('.tmp'); tmp.write_text(json.dumps(row, indent=2)); tmp.replace(dest)
        print('ALIGNED_TEACHER_RESULT', json.dumps(row), flush=True)
        completed += 1
        if row['status'] == 'error':
            raise SystemExit(2)
        if completed >= a.max_new_scenes:
            raise SystemExit(75)
    if a.mode == 'pilot':
        raise SystemExit('Pilot exhausted bounded attempts before success quota')


if __name__ == '__main__':
    main()
