"""Resumable simulated collection of 20-step branches from one physical state."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.collect import scene_sample, vertices_mesh
from pointworld_robotwin_train.counterfactual import Snapshot, factory, pose_cost
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.shape_spectrum import HOLDOUT, register_shapes
from pointworld_robotwin_train.shapes import SHAPES, TABLE_REGION, footprint
from pointworld_robotwin_v2.geometry import Pose, rotation
from pointworld_robotwin_v2.mppi import MPPI


def task_factory(robotwin, folder, shapes):
    base = factory(robotwin,folder,shapes)

    class ShapeTask(base):
        def load_actors(self):
            super().load_actors()
            if not self.has_targets:
                return
            import sapien
            self.target_actors = []
            for index,(shape,pose) in enumerate(self.target_layout):
                builder = self.scene.create_actor_builder()
                color = np.r_[self.rng.uniform([.06,.40,.16],[.26,.78,.47]),1.]
                for part in range(len(SHAPES[shape])):
                    mesh = folder/'goals'/f'{shape}-{part}.obj'
                    builder.add_visual_from_file(str(mesh),material=sapien.render.RenderMaterial(base_color=color))
                region = builder.build_static(name=f'target_{index}_{shape}')
                region.set_pose(sapien.Pose([*pose.xy,.741+self.table_z_bias],
                                           [np.cos(pose.yaw/2),0,0,np.sin(pose.yaw/2)]))
                self.target_actors.append(region)

    return ShapeTask


def setup_meshes(robotwin, root, shapes):
    factory(robotwin,root,shapes)
    goals = root/'goals'
    goals.mkdir(exist_ok=True)
    for name in shapes:
        for index,part in enumerate(SHAPES[name]):
            file = goals/f'{name}-{index}.obj'
            if not file.exists():
                vertices_mesh(part,file,half_thickness=.00035)


@lru_cache(maxsize=1)
def compact_shapes(pool):
    return [shape for shape in pool if max(np.ptp(np.concatenate(SHAPES[shape]),axis=0))<.14]


def create_layout(rng, shape, slot, pool, near_goal=None):
    xy = np.array([rng.uniform(-.06,.06),rng.uniform(-.115,-.045)])
    yaw = float(rng.uniform(-1.25,1.25))
    if near_goal is None:
        near_goal = slot%3==0
    span = rng.uniform(.008,.03) if near_goal else rng.uniform(.075,.16)
    goal = Pose(xy+[-.6*span+rng.uniform(0,1.2*span),span],yaw+float(rng.uniform(-.75,.75)))
    layout = [(shape,xy,yaw)]
    regions = [(shape,goal)]
    primary = footprint(shape,xy,yaw)
    occupied = [primary,footprint(shape,goal.xy,goal.yaw)]
    left,front,right,_ = primary.bounds
    # Start close enough to include light contact, but outside the block.
    tip_xy = [rng.uniform(left+.2*(right-left),right-.2*(right-left)), front-rng.uniform(.025,.057)]
    if slot%10<3:
        for _ in range(2+slot%3):
            other = str(rng.choice(compact_shapes(tuple(pool))))
            for attempt in range(250):
                point = rng.uniform([-.21,-.20],[.21,.175])
                angle = float(rng.uniform(-np.pi,np.pi))
                poly = footprint(other,point,angle)
                if (TABLE_REGION.contains(poly) and min(poly.distance(part) for part in occupied)>.012
                        and poly.distance(primary)>.018 and np.linalg.norm(point-tip_xy)>.105):
                    layout.append((other,point,angle)); occupied.append(poly)
                    break
            else:
                raise ValueError('Crowded layout could not fit bystanders')
        for other,_,_ in layout[1:]:
            # Place target regions after physical objects so they do not consume
            # room needed for the required number of bystanders.
            for attempt in range(80):
                target = rng.uniform([-.205,-.13],[.205,.17])
                target_yaw = float(rng.uniform(-np.pi,np.pi))
                polygon = footprint(other,target,target_yaw)
                if TABLE_REGION.contains(polygon) and min(polygon.distance(part) for part in occupied)>.006:
                    regions.append((other,Pose(target,target_yaw))); occupied.append(polygon)
                    break
            else:
                # Objects need not all have a visible target in this single-goal stage.
                continue
    return layout,regions,tip_xy,goal


def actions(tip,pose,geometry,goal,rng,count):
    planner = MPPI(None,goal,0,None,horizon=20,max_delta=.025,geometry=geometry,precision=True)
    near = np.linalg.norm(pose.xy-goal.xy)<.03
    planner.fine = near
    candidates = [np.tile(tip,(21,1))]
    base = (pose.xy-tip[:2]); base /= max(np.linalg.norm(base),1e-6)
    length = float(rng.uniform(.012,.041) if near else rng.uniform(.065,.155))
    for degrees in (0.,-3.,3.,-15.,15.,-42.,42.,-90.,90.):
        direction = rotation(np.deg2rad(degrees))@base
        end = np.r_[tip[:2]+length*direction,tip[2]]
        candidates.append(tip+(end-tip)*np.minimum(np.arange(21)/12.,1.)[:,None])
    candidates.extend(planner.contact_routes(tip,pose)[:10])
    # Keep diversity when the available contact sides have similar normals.
    while len(candidates)<count:
        lmbda = rng.uniform(-1.5,1.5)
        direction = rotation(lmbda)@base
        target = np.r_[tip[:2]+rng.uniform(.022,.10)*direction,.755]
        if len(candidates)%3==0:
            way = [np.r_[tip[:2],.826],np.r_[target[:2],.826],target]
        else:
            way = [target]
        candidates.append(planner.route(tip,way,.023))
    result = np.asarray(candidates[:count],dtype=np.float32)
    result[:,1:,0] = result[:,1:,0].clip(-.28,.28)
    result[:,1:,1] = result[:,1:,1].clip(-.32,.22)
    result[:,1:,2] = result[:,1:,2].clip(.755,.84)
    return result


def observe(env,gripper,rng):
    cameras = env.capture_clip()
    actor_ids = [actor.per_scene_id for actor in env.actors]
    target_ids = [actor.per_scene_id for actor in getattr(env,'target_actors',[])]
    robot_ids = tuple(link.entity.per_scene_id for link in env.articulation.get_links())
    points,rgb,normal,labels = scene_sample(cameras,actor_ids,rng,1800 if len(actor_ids)>1 else 1300,excluded_ids=robot_ids)
    robot,robot_normals = gripper.world_points(env.articulation)
    instance = []
    for *_,ids in cameras:
        targets = [ids==entity for entity in actor_ids+target_ids]
        instance.append(np.select(targets,np.arange(1,len(targets)+1),0).astype(np.uint8))
    kwargs = dict(points=points,colors=rgb,normals=normal,labels=labels,robot0=robot,robot_normals=robot_normals,
                  base=env.articulation.get_root_pose().to_transformation_matrix(),
                  view_rgb=np.stack([c[0] for c in cameras]),view_depth=np.stack([c[1] for c in cameras]),
                  view_k=np.stack([c[2] for c in cameras]),view_e=np.stack([c[3] for c in cameras]),
                  view_instances=np.asarray(instance),target_shape_ids=np.asarray([r[0] for r in env.target_layout]))
    return kwargs


def collect(env, gripper, geometry, goal, rng, count):
    initial = env.poses()
    start = initial[0]
    pose = Pose(start[:2,3],float(np.arctan2(start[1,0],start[0,0])))
    fields = observe(env,gripper,rng)
    candidates = actions(env.tip_position(),pose,geometry,goal,rng,min(32,count+10))
    snapshot = Snapshot(env)
    trajectories,poses,terminal_errors = [],[],[]
    for path in candidates:
        snapshot.restore()
        trajectory = [env.poses()]
        for target in path[1:]:
            if not env.move_tip(target,.10):
                break
            trajectory.append(env.poses())
        if len(trajectory)==21:
            trajectories.append(path)
            poses.append(trajectory)
            terminal_errors.append(np.linalg.norm(env.tip_position()-path[-1]))
            if len(trajectories)==count:
                break
    if len(trajectories)<min(20,count):
        raise ValueError(f'Only {len(trajectories)} complete 20-step branches')
    poses = np.asarray(poses,dtype=np.float32)
    costs = np.stack([pose_cost(geometry,poses[:,index,0],goal) for index in [10,20]],axis=1)
    return dict(**fields,paths=np.asarray(trajectories),body_poses=poses,base_pose=start,goal_xy=goal.xy,goal_yaw=goal.yaw,
                costs=costs[:,-1],costs_by_chunk=costs,shape=geometry.shape,snapshot_error=snapshot.error,
                terminal_tracking_error_m=np.asarray(terminal_errors,dtype=np.float32),
                shape_ids=np.asarray([item[0] for item in env.layout]),target_count=len(getattr(env,'target_actors',[])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--split',choices=['train','validation','test'],default='train')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--end',type=int,default=1)
    parser.add_argument('--branches',type=int,choices=range(16,33),default=22)
    parser.add_argument('--prepare',action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    robotwin = Path.home()/'RoboTwin'
    pool = register_shapes()
    meshes = root/'assets'
    shapes = pool+list(HOLDOUT)
    if args.prepare:
        setup_meshes(robotwin,meshes,shapes)
        print('SHAPES',len(shapes),flush=True)
        return
    make_task = task_factory(robotwin,meshes,shapes)
    gripper = GripperSurface(robotwin/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
    data = root/'banks'/args.split
    data.mkdir(parents=True,exist_ok=True)
    offset = {'train':600000,'validation':800000,'test':900000}[args.split]
    for slot in range(args.start,args.end):
        path = data/f'bank-{slot:05d}.npz'
        if path.exists():
            continue
        if args.split=='test':
            shape = ('T',*HOLDOUT)[slot%3] if slot%2==0 else pool[slot%len(pool)]
        else:
            shape = 'T' if slot%11==0 else pool[slot%len(pool)]
        geometry = Geometry(shape)
        for attempt in range(32):
            # Keep the earlier seeds for continuity. Give extended retries a
            # separate range so they cannot overlap neighboring slot seeds.
            seed = offset+slot*16+attempt if attempt<16 else offset+1000000+slot*16+attempt-16
            rng = np.random.default_rng(seed)
            env = make_task()
            try:
                layout,regions,tip,goal = create_layout(rng,shape,slot,pool)
                env.layout,env.rng,env.views = layout,rng,2+int(slot%4==0)
                env.has_targets = slot%10<3
                env.target_layout = regions if env.has_targets else []
                env.setup(robotwin,seed)
                env.position_pusher(tip)
                fields = collect(env,gripper,geometry,goal,rng,args.branches)
                temp = path.with_suffix('.tmp.npz')
                np.savez_compressed(temp,**fields,seed=seed,split=args.split)
                temp.replace(path)
                print('BANK',json.dumps(dict(slot=slot,shape=shape,branches=len(fields['paths']),actors=len(layout),
                                              targets=fields['target_count'],seed=seed)),flush=True)
                break
            except (ValueError,RuntimeError) as error:
                print('RETRY',slot,attempt,str(error),flush=True)
            finally:
                env.close()
        else:
            print('UNFILLED',args.split,slot,shape,flush=True)


if __name__=='__main__':
    main()
