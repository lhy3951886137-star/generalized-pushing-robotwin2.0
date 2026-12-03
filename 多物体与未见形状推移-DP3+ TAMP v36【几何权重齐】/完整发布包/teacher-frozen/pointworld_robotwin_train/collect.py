"""Capture RGB-D once per clip, then track its pixels by SAPIEN rigid transforms."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import LineString
import trimesh

from pointworld_robotwin_train.shapes import HELD_OUT, SHAPES, TABLE_REGION, footprint


def transform_points(points, pose):
    return points @ pose[:3,:3].T + pose[:3,3]


def rigid_labels(points, actor_ids, poses):
    future = np.broadcast_to(points, (len(poses), *points.shape)).copy()
    for index in range(poses.shape[1]):
        mask = actor_ids == index
        origin = poses[0,index]
        local = (points[mask] - origin[:3,3]) @ origin[:3,:3]
        for frame, pose in enumerate(poses[1:,index], start=1):
            future[frame,mask] = transform_points(local, pose)
    return future


def vertices_mesh(part, file, half_thickness=.015):
    vertices = np.concatenate([np.column_stack([part, np.full(len(part), z)]) for z in [-half_thickness,half_thickness]])
    faces = ConvexHull(vertices).simplices.copy()
    normal = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]], vertices[faces[:,2]]-vertices[faces[:,0]])
    flipped = np.sum(normal * (vertices[faces[:,0]]-vertices.mean(0)), axis=1) < 0
    faces[flipped] = faces[flipped][:,::-1]
    trimesh.Trimesh(vertices, faces, process=False).export(file)


def scene_sample(cameras, ids, rng, max_points, excluded_ids=()):
    point_sets = []
    for rgb, depth, intrinsic, extrinsic, segmentation in cameras:
        v,u = np.indices(depth.shape)
        rays = np.stack([(u-intrinsic[0,2])/intrinsic[0,0],
                         (v-intrinsic[1,2])/intrinsic[1,1], np.ones_like(u)], axis=-1)
        camera_world = np.linalg.inv(np.vstack([extrinsic,[0,0,0,1]]))
        world = transform_points(rays*depth[...,None], camera_world)
        normal = np.cross(np.gradient(world,axis=1),np.gradient(world,axis=0))
        normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-8)
        normal[np.sum(normal*(camera_world[:3,3]-world),axis=-1)<0] *= -1
        labels = np.full(depth.shape,-1,dtype=np.int16)
        for index, actor in enumerate(ids):
            labels[segmentation==actor] = index
        valid = ((depth>.1)&(depth<3)&(np.abs(world[:,:,0])<.31)&
                 (world[:,:,1]>-.32)&(world[:,:,1]<.25)&(world[:,:,2]>.735)&(world[:,:,2]<.96))
        if excluded_ids:
            valid &= ~np.isin(segmentation,excluded_ids)
        point_sets.append((world[valid],rgb[valid],normal[valid],labels[valid]))
    xyz,rgb,normals,labels = [np.concatenate(items) for items in zip(*point_sets)]
    chosen = []
    for label in [-1,*range(len(ids))]:
        group = np.flatnonzero(labels==label)
        grid = .015 if label==-1 else .009
        _, indices = np.unique(np.floor(xyz[group]/grid).astype(int),axis=0,return_index=True)
        chosen.append(group[indices])
    objects = np.concatenate(chosen[1:])
    if min(map(len,chosen[1:]))<12 or len(objects)>max_points:
        raise ValueError(f'Objects outside sampling budget or occluded: {[len(x) for x in chosen[1:]]}')
    background = rng.choice(chosen[0],min(len(chosen[0]),max_points-len(objects)),replace=False)
    keep = np.r_[objects,background]
    return xyz[keep].astype(np.float32), rgb[keep], normals[keep].astype(np.float32), labels[keep]


def configure_task(mesh_dir):
    import sapien
    from pointworld_robotwin_v2.task import PushTTask

    class CollectionTask(PushTTask):
        def _physics(self, count):
            if not hasattr(self,'clip_contacts'):
                return super()._physics(count)
            for _ in range(count):
                super()._physics(1)
                for contact in self.scene.get_contacts():
                    names = [body.entity.name for body in contact.bodies]
                    if not contact.points:
                        continue
                    a,b = [self.contact_ids.get(name) for name in names]
                    if a is not None and b is not None:
                        self.clip_contacts[a,b] = self.clip_contacts[b,a] = True
                    elif a is not None and names[1] in self.robot_links:
                        self.clip_contacts[a,-1] = True
                    elif b is not None and names[0] in self.robot_links:
                        self.clip_contacts[b,-1] = True

        def load_actors(self):
            self.actors = []
            for index,(shape,xy,yaw) in enumerate(self.layout):
                builder = self.scene.create_actor_builder()
                friction = float(self.rng.uniform(.35,.55))
                material = self.scene.create_physical_material(friction,friction*.8,0.)
                color = self.rng.uniform(.15,.85,3)
                for part_index, part in enumerate(SHAPES[shape]):
                    name = str(mesh_dir/f'{shape}-{part_index}.obj')
                    builder.add_convex_collision_from_file(name,material=material,density=500)
                    builder.add_visual_from_file(name,material=sapien.render.RenderMaterial(base_color=[*color,1.]))
                actor = builder.build(name=f'object_{index}_{shape}')
                actor.set_pose(sapien.Pose([*xy,.7555+self.table_z_bias],[np.cos(yaw/2),0,0,np.sin(yaw/2)]))
                body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                body.mass = float(self.rng.uniform(.11,.19))
                self.actors.append(actor)

        def load_camera(self, **kwargs):
            self.cameras_rgbd = []
            for index, position in enumerate([[.44,-.13,1.54],[-.45,-.04,1.54],[.03,.56,1.52]][:self.views]):
                position = np.asarray(position) + self.rng.uniform(-.018,.018,3)
                forward = np.array([0.,-.015,.755])-position
                forward /= np.linalg.norm(forward)
                left = np.cross([0.,0.,1.],forward)
                left /= np.linalg.norm(left)
                matrix = np.eye(4)
                matrix[:3,:3] = np.column_stack([forward,left,np.cross(forward,left)])
                matrix[:3,3] = position
                camera = self.scene.add_camera(name=f'collect_{index}',width=320,height=180,
                                               fovy=np.deg2rad(45),near=.1,far=3.)
                camera.entity.set_pose(sapien.Pose(matrix))
                self.cameras_rgbd.append(camera)

        def capture_clip(self,instance_masks=True):
            self.scene.update_render()
            result = []
            for camera in self.cameras_rgbd:
                camera.take_picture()
                color = camera.get_picture('Color')
                depth = -camera.get_picture('Position')[:,:,2].copy()
                depth[color[:,:,3]<.5] = 0.
                rgb = np.clip(color[:,:,:3]*255,0,255).astype(np.uint8)
                segmentation = camera.get_picture('Segmentation')[:,:,1].copy() if instance_masks else None
                result.append((rgb,depth,camera.get_intrinsic_matrix(),camera.get_extrinsic_matrix()[:3],segmentation))
            return result

        def poses(self):
            return np.stack([actor.get_pose().to_transformation_matrix() for actor in self.actors])

    return CollectionTask


def make_layout(rng, shape, kind, count, shape_pool):
    yaw = float(rng.uniform(-.48,.48))
    xy = np.array([rng.uniform(-.05,.05),rng.uniform(-.10,-.065)])
    primary = footprint(shape,xy,yaw)
    layout = [(shape,xy,yaw)]
    occupied = [primary]
    corridor = None
    if kind=='bypass':
        start,path = trajectory(primary,kind,rng)
        corridor = LineString(np.vstack([start,path])[:,:2]).buffer(.035)
    if kind=='chain':
        other = str(rng.choice(shape_pool))
        angle = float(rng.uniform(-.25,.25))
        other_min = footprint(other,[0,0],angle).bounds[1]
        center = np.array([xy[0],primary.bounds[3]-other_min+rng.uniform(.009,.018)])
        layout.append((other,center,angle))
        occupied.append(footprint(other,center,angle))
    while len(layout)<count:
        for _ in range(180):
            other = str(rng.choice(shape_pool))
            center = rng.uniform([-.18,-.14],[.18,.14])
            angle = float(rng.uniform(-np.pi,np.pi))
            polygon = footprint(other,center,angle)
            gap = min(polygon.distance(item) for item in occupied)
            if TABLE_REGION.contains(polygon) and .03<=gap<=.08 and (corridor is None or not corridor.intersects(polygon)):
                layout.append((other,center,angle))
                occupied.append(polygon)
                break
        else:
            raise ValueError('Could not place clutter with 3–8 cm clearance')
    return layout


def trajectory(polygon, kind, rng):
    if kind in {'bypass','detach'}:
        y = polygon.bounds[1]-(.049 if kind=='bypass' else .038)
        start = np.array([polygon.bounds[0]-.045,y,.755])
        if kind=='bypass':
            waypoints = [[x,y,.755] for x in np.linspace(start[0],min(.23,polygon.bounds[2]+.039),11)[1:]]
        else:
            x = np.mean(polygon.bounds[::2])
            start = np.array([x,y,.755])
            waypoints = [[x,y+dy,.755+dz] for dy,dz in [( .008,0),(.016,0),(.024,0),(.033,0),(.039,0),(.030,0),(.020,.014),(.013,.029),(.006,.044),(0,.055)]]
        return start,np.asarray(waypoints)
    low,_,high,_ = polygon.bounds
    if kind=='eccentric':
        fraction = float(rng.choice([.22,.78]))
    else:
        fraction = float(rng.uniform(.40,.60))
    x = low+fraction*(high-low)
    cross = polygon.intersection(LineString([(x,-.4),(x,.4)]))
    entry = cross.bounds[1]
    start = np.array([x,entry-(.024 if kind=='gentle' else .045),.755])
    increment = .0025 if kind=='gentle' else .010 if kind=='eccentric' else .020
    return start,start+np.arange(1,11)[:,None]*np.array([0,increment,0])


def collect_one(factory, root, args, seed, split, shape, kind, shape_pool, output):
    from pointworld_robotwin.perception import GripperSurface
    rng = np.random.default_rng(seed)
    count = int(rng.integers(2,6)) if kind in {'bypass','chain'} else 1
    layout = make_layout(rng,shape,kind,count,shape_pool)
    env = factory()
    env.layout,env.rng,env.views = layout,rng,args.views
    try:
        env.setup(root,seed)
        start,commands = trajectory(footprint(*layout[0]),kind,rng)
        env.position_pusher(start[:2])
        grip = GripperSurface(root/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
        samples,normals = grip.world_points(env.articulation)
        hand0 = env.hand.get_pose().to_transformation_matrix()
        local_robot = transform_points(samples,np.linalg.inv(hand0))
        poses = [env.poses()]
        robot = [samples]
        cameras = env.capture_clip()
        entity_ids = [actor.per_scene_id for actor in env.actors]
        for _,_,_,_,segmentation in cameras:
            if not any(np.any(segmentation==actor) for actor in entity_ids):
                raise RuntimeError('Segmentation channel contains no recorded object entity IDs')
        points,rgb,normal,labels = scene_sample(cameras,entity_ids,rng,args.points)
        masks = np.stack([np.select([camera[-1]==actor for actor in entity_ids],range(1,count+1),0) for camera in cameras])
        contact_frames = np.zeros((10,count,count+1),dtype=bool)
        env.contact_ids = {actor.name:index for index,actor in enumerate(env.actors)}
        env.robot_links = {link.name for link in env.articulation.get_links()}
        for frame, command in enumerate(commands):
            env.clip_contacts = contact_frames[frame]
            if not env.move_tip(command,.1):
                raise ValueError(f'Tracking failed at frame {frame+1}')
            env.settle()
            poses.append(env.poses())
            robot.append(transform_points(local_robot,env.hand.get_pose().to_transformation_matrix()))
        poses = np.asarray(poses)
        future = rigid_labels(points,labels,poses)
        flow = future-points
        movement = [float(np.linalg.norm(flow[:,labels==i],axis=-1).max()) for i in range(count)]
        if kind=='chain' and (movement[0]<.012 or movement[1]<.005 or not contact_frames[:,0,1].any()
                              or contact_frames[:,1,-1].any()):
            raise ValueError(f'No observed collision transfer: {movement[:2]}')
        if kind=='bypass' and (max(movement)>.002 or contact_frames[:,:,-1].any()):
            raise ValueError(f'Bypass moved a rigid object: {movement}')
        if kind in {'gentle','eccentric','detach'} and movement[0]<.001:
            raise ValueError(f'No useful contact in {kind}: {movement}')
        base = env.articulation.get_root_pose().to_transformation_matrix()
        arrays = dict(points=points,colors=rgb,normals=normal,labels=labels,point_flow=flow,
                      rigid_world_from_local=poses,robot=np.asarray(robot,dtype=np.float32),robot_normals=normals,
                      base=base,view_rgb=np.stack([c[0] for c in cameras]),view_depth=np.stack([c[1] for c in cameras]),
                      view_k=np.stack([c[2] for c in cameras]),view_e=np.stack([c[3] for c in cameras]),
                      view_instances=masks.astype(np.uint8),commands=commands,shape_ids=np.asarray([item[0] for item in layout]),
                      seed=seed,split=split,kind=kind,object_motion_m=np.asarray(movement),contacts=contact_frames)
        temp = output.with_suffix('.tmp.npz')
        np.savez_compressed(temp,**arrays)
        temp.replace(output)
        return dict(seed=seed,split=split,shape=shape,kind=kind,objects=count,points=len(points),motion_m=movement)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--robotwin',type=Path,default=Path.home()/'RoboTwin')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=24,help='accepted clips per shard')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--views',type=int,choices=[2,3],default=2)
    p.add_argument('--points',type=int,default=1400)
    p.add_argument('--multi',action='store_true')
    args = p.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    args.robotwin = args.robotwin.resolve()
    sys.path.insert(0,str(args.robotwin))
    os.chdir(args.robotwin)
    mesh_dir = args.output/f'meshes-{args.shard}'
    mesh_dir.mkdir(exist_ok=True)
    for shape,parts in SHAPES.items():
        for i,part in enumerate(parts):
            vertices_mesh(part,mesh_dir/f'{shape}-{i}.obj')
    factory = configure_task(mesh_dir)
    train_shapes = [shape for shape in SHAPES if shape not in HELD_OUT]
    started = time.monotonic()
    for index in range(args.count):
        slot = index + args.shard*args.count
        split = 'unseen' if slot%10 in (8,9) else 'validation' if slot%10==7 else 'train'
        shape_pool = HELD_OUT if split=='unseen' else train_shapes
        shape = shape_pool[(slot+slot//10)%len(shape_pool)]
        kind = (('bypass','chain') if args.multi else ('gentle','eccentric','detach'))[slot%(2 if args.multi else 3)]
        file = args.output/f'clip-{args.shard:02d}-{index:04d}.npz'
        if file.exists():
            print('EXISTS',file.name,flush=True)
            continue
        for attempt in range(8):
            seed = 80000+slot*10+attempt+100000*args.multi
            try:
                record = collect_one(factory,args.robotwin,args,seed,split,shape,kind,shape_pool,file)
                print('CLIP',json.dumps(record),round(time.monotonic()-started,1),flush=True)
                break
            except ValueError as exc:
                print('RETRY',seed,kind,str(exc),flush=True)
        else:
            print('UNFILLED',slot,shape,kind,flush=True)


if __name__=='__main__':
    main()
