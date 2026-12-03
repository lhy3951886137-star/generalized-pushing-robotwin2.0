"""Execute different action sequences from a verified common PhysX state."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.collect import configure_task, scene_sample, vertices_mesh
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.shapes import SHAPES
from pointworld_robotwin_v2.geometry import Pose, rotation, wrap


TRAIN_SHAPES = ('T','L','cross')
UNSEEN_SHAPE = 'trapezoid'


def factory(root,output,shapes):
    sys.path.insert(0,str(root))
    os.chdir(root)
    folder = output/'meshes'
    folder.mkdir(parents=True,exist_ok=True)
    for shape in set(shapes):
        for i,part in enumerate(SHAPES[shape]):
            path = folder/f'{shape}-{i}.obj'
            if not path.exists():
                vertices_mesh(part,path)
    return configure_task(folder)


def pose_cost(geometry,poses,goal):
    rows = []
    target = goal.world(geometry.samples)
    for matrix in poses:
        angle = float(np.arctan2(matrix[1,0],matrix[0,0]))
        xy = matrix[:2,3]
        yaw_error = abs(float(wrap((angle-goal.yaw)*geometry.symmetry)))/geometry.symmetry
        position = np.linalg.norm(xy-goal.xy)
        overlap = geometry.contains(Pose(xy,angle).local(target)).mean()
        rows.append(5*position+.60*yaw_error+.70*(1-overlap))
    return np.asarray(rows,dtype=np.float32)


def observe_training(env,gripper,rng):
    cameras = env.capture_clip()
    actor = env.actors[0].per_scene_id
    robot_ids = tuple(link.entity.per_scene_id for link in env.articulation.get_links())
    points,colors,normals,labels = scene_sample(cameras,[actor],rng,1100,excluded_ids=robot_ids)
    robot,robot_normal = gripper.world_points(env.articulation)
    return dict(points=points,colors=colors,normals=normals,labels=labels,robot0=robot,robot_normals=robot_normal,
                base=env.articulation.get_root_pose().to_transformation_matrix(),
                view_rgb=np.stack([c[0] for c in cameras]),view_depth=np.stack([c[1] for c in cameras]),
                view_k=np.stack([c[2] for c in cameras]),view_e=np.stack([c[3] for c in cameras]))


class Snapshot:
    def __init__(self,env):
        self.env = env
        self.physics = env.scene.get_physx_system()
        self.blob = self.physics.pack()
        self.joints = env.articulation.get_active_joints()
        self.targets = [float(np.asarray(joint.get_drive_target()).ravel()[0]) for joint in self.joints]
        self.velocities = [float(np.asarray(joint.get_drive_velocity_target()).ravel()[0]) for joint in self.joints]
        self.reference = self.state()
        self.error = 0.

    def state(self):
        from sapien.physx import PhysxRigidDynamicComponent
        velocity = []
        for actor in self.env.actors:
            body = actor.find_component_by_type(PhysxRigidDynamicComponent)
            velocity.extend([body.linear_velocity,body.angular_velocity])
        return np.r_[self.env.poses().ravel(),self.env.articulation.get_qpos(),self.env.articulation.get_qvel(),
                     self.env.tip_position(),np.asarray(velocity).ravel()]

    def restore(self):
        self.physics.unpack(self.blob)
        for joint,target,velocity in zip(self.joints,self.targets,self.velocities):
            joint.set_drive_target(target)
            joint.set_drive_velocity_target(velocity)
        error = float(np.max(np.abs(self.state()-self.reference)))
        self.error = max(self.error,error)
        if error>1e-5:
            raise RuntimeError(f'PhysX snapshot restore differs by {error:.3g}')


def branches(env,gripper,geometry,paths,goal,output,seed,split,origin,rng,check_repeat=False):
    snapshot = Snapshot(env)
    observation = observe_training(env,gripper,rng)
    initial = env.poses()[0]
    actions,ends,patterns = [],[],[]

    def execute(path):
        history = [env.poses()[0]]
        for waypoint in path[1:11]:
            if not env.move_tip(waypoint,.1):
                return None
            history.append(env.poses()[0])
        return np.stack(history)

    tracking_count = len(env.tracking_errors)
    servo_count = len(env.servo_steps)
    failures = env.ik_failures
    frames = env.physics_frames
    repeated = None
    try:
        for index,path in enumerate(paths):
            snapshot.restore()
            history = execute(path)
            if history is None:
                continue
            actions.append(path[:11]); ends.append(history); patterns.append(index)
        if check_repeat and actions:
            snapshot.restore()
            replay = execute(actions[0])
            if replay is None:
                raise RuntimeError('Duplicated branch failed execution')
            repeated = float(np.max(np.linalg.norm(ends[0][:,:3,3]-replay[:,:3,3],axis=-1)))
            if repeated>.001:
                raise RuntimeError(f'Repeated branch drift {repeated:.6f} m exceeds 1 mm')
    finally:
        snapshot.restore()
        del env.tracking_errors[tracking_count:]
        del env.servo_steps[servo_count:]
        env.ik_failures,env.physics_frames = failures,frames
    if len(actions)<3:
        raise ValueError('Fewer than three executable action branches')
    costs = pose_cost(geometry,np.asarray(ends)[:,-1],goal)
    temporary = output.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,**observation,paths=np.asarray(actions,dtype=np.float32),poses=np.asarray(ends),
                        base_pose=initial,goal_xy=goal.xy,goal_yaw=goal.yaw,shape=geometry.shape,seed=seed,split=split,
                        origin=origin,scenario_order=np.asarray(patterns),costs=costs,restore_error=snapshot.error,
                        repeat_m=np.nan if repeated is None else repeated)
    temporary.replace(output)
    return dict(file=output.name,shape=geometry.shape,seed=seed,split=split,origin=origin,branches=len(actions),
                spread=float(np.ptp(costs)),restore_error=snapshot.error,repeat_m=repeated)


def local_actions(tip,length):
    n = np.arange(11)[:,None]/10
    paths = []
    for degrees,scale in [(-15.,1.),(0.,1.),(15.,1.),(-3.,1.),(3.,1.),(0.,.65)]:
        angle = np.deg2rad(degrees)
        paths.append(tip+n*length*np.array([np.sin(angle),np.cos(angle),0.])*scale)
    paths.append(np.tile(tip,(11,1)))
    paths.append(tip+n*np.array([.05,0.,.045]))
    return np.asarray(paths,dtype=np.float32)


def random_case(make_task,robotwin,gripper,output,shape,seed,split):
    rng = np.random.default_rng(seed)
    geom = Geometry(shape)
    xy = rng.uniform([-.075,-.13],[.075,.08])
    yaw = float(rng.uniform(-1.,1.))
    goal = Pose(xy+rng.uniform([-.05,.018],[.05,.13]),yaw+float(rng.uniform(-.6,.6)))
    env = make_task()
    env.layout,env.rng,env.views = [(shape,xy,yaw)],rng,2+int(seed%4==0)
    try:
        env.setup(robotwin,seed)
        world = Pose(xy,yaw).world(geom.polygon)
        x = float(rng.uniform(*np.quantile(world[:,0],[.23,.77])))
        from shapely.geometry import LineString, Polygon
        contact = Polygon(world).intersection(LineString([(x,-.45),(x,.45)])).bounds[1]
        env.position_pusher([x,contact-rng.uniform(.022,.048)])
        return branches(env,gripper,geom,local_actions(env.tip_position(),rng.uniform(.028,.115)),goal,output,seed,split,
                        'engineered',rng,check_repeat=seed%25==0)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,required=True)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--split',choices=['train','validation','test'],default='train')
    p.add_argument('--shapes',nargs='+',choices=SHAPES,default=list(TRAIN_SHAPES))
    args = p.parse_args()
    root = Path.home()/'RoboTwin'
    args.output = args.output.resolve()
    make_task = factory(root,args.output,args.shapes)
    gripper = GripperSurface(root/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
    for index in range(args.count):
        seed = args.start+index*10
        shape = args.shapes[index%len(args.shapes)]
        path = args.output/f'bank-{seed}.npz'
        if path.exists():
            continue
        for attempt in range(5):
            try:
                row = random_case(make_task,root,gripper,path,shape,seed+attempt,args.split)
                print('BANK',json.dumps(row),flush=True)
                break
            except (ValueError,RuntimeError) as error:
                print('RETRY',seed+attempt,str(error),flush=True)
        else:
            print('UNFILLED',seed,shape,flush=True)


if __name__=='__main__':
    main()
