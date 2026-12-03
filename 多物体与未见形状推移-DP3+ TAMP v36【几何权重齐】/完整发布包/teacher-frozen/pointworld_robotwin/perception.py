"""RGB-D-only scene measurements and geometry from the robot's own URDF."""
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def rgbd_cloud(observation, max_points=1600, grid=0.015):
    rgb_full = observation['rgb']
    h, w = rgb_full.shape[:2]
    rgb = cv2.resize(rgb_full, (320, 180), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(observation['depth'].astype(np.float32), (320, 180), interpolation=cv2.INTER_NEAREST) / 1000.
    intrinsic = observation['intrinsic_cv'].copy().astype(np.float32)
    intrinsic[0] *= 320 / w
    intrinsic[1] *= 180 / h
    extrinsic = observation['extrinsic_cv'].copy().astype(np.float32)
    if extrinsic.shape == (3,4):
        extrinsic = np.vstack([extrinsic,np.array([0,0,0,1],np.float32)])
    camera_to_world = np.linalg.inv(extrinsic)
    v, u = np.mgrid[:180, :320]
    rays = np.stack([(u-intrinsic[0,2])/intrinsic[0,0],
                     (v-intrinsic[1,2])/intrinsic[1,1], np.ones_like(u)], axis=-1)
    camera_points = rays * depth[..., None]
    points = camera_points @ camera_to_world[:3,:3].T + camera_to_world[:3,3]
    normals = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    normals /= np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True), 1e-8)
    facing_camera = camera_to_world[:3,3] - points
    normals[np.sum(normals*facing_camera,axis=-1)<0] *= -1
    valid = ((depth > 0.1) & (depth < 3) & (points[:,:,0] > -0.36) & (points[:,:,0] < 0.36)
             & (points[:,:,1] > -0.36) & (points[:,:,1] < 0.31)
             & (points[:,:,2] > 0.735) & (points[:,:,2] < 0.96))
    points, colors, normals = points[valid], rgb[valid], normals[valid]
    # One deterministic point per voxel, in metric coordinates.
    _, chosen = np.unique(np.floor(points / grid).astype(np.int64), axis=0, return_index=True)
    points, colors, normals = points[chosen], colors[chosen], normals[chosen]
    red = ((colors[:,0] > 100) & (colors[:,0].astype(float) > 1.7*colors[:,1])
           & (colors[:,0].astype(float) > 1.7*colors[:,2]))
    if len(points) > max_points:
        # Uniform scene sampling; retain observed task pixels for a stable cost.
        task_ids = np.flatnonzero(red)
        rest_ids = np.flatnonzero(~red)
        keep_rest = np.linspace(0,len(rest_ids)-1,max_points-len(task_ids),dtype=int)
        chosen = np.r_[task_ids,rest_ids[keep_rest]]
        points, colors, normals, red = points[chosen],colors[chosen],normals[chosen],red[chosen]
    if red.sum() < 12:
        raise RuntimeError(f'T block is not sufficiently visible in RGB-D ({red.sum()} points)')
    return dict(points=points.astype(np.float32), colors=colors.astype(np.float32)/255,
                normals=normals.astype(np.float32), object_mask=red, rgb=rgb, depth=depth,
                intrinsic=intrinsic, extrinsic=extrinsic)


class GripperSurface:
    def __init__(self, urdf, seed=0, points_per_link=150):
        urdf = Path(urdf)
        self.parts = []
        rng_state = np.random.get_state()
        np.random.seed(seed)
        tree = ET.parse(urdf)
        for link in tree.getroot().findall('link'):
            name = link.attrib['name']
            if name not in ['panda_hand','panda_leftfinger','panda_rightfinger']:
                continue
            for visual in link.findall('visual'):
                mesh_spec = visual.find('geometry/mesh')
                if mesh_spec is None:
                    continue
                mesh = trimesh.load(urdf.parent/mesh_spec.attrib['filename'],force='mesh')
                mesh.apply_scale(np.fromstring(mesh_spec.attrib.get('scale','1 1 1'),sep=' '))
                origin = visual.find('origin')
                matrix = np.eye(4)
                if origin is not None:
                    matrix[:3,3] = np.fromstring(origin.attrib.get('xyz','0 0 0'),sep=' ')
                    matrix[:3,:3] = Rotation.from_euler('xyz',np.fromstring(origin.attrib.get('rpy','0 0 0'),sep=' ')).as_matrix()
                points, faces = trimesh.sample.sample_surface(mesh, points_per_link)
                points = points @ matrix[:3,:3].T + matrix[:3,3]
                normals = mesh.face_normals[faces] @ matrix[:3,:3].T
                self.parts.append((name,points,normals))
        np.random.set_state(rng_state)
        if not self.parts:
            raise RuntimeError('No Franka hand/finger surface meshes found in URDF')

    def world_points(self, articulation):
        links = {link.name:link for link in articulation.get_links()}
        points, normals = [], []
        for name, local, normal in self.parts:
            matrix = links[name].get_pose().to_transformation_matrix()
            points.append(local @ matrix[:3,:3].T + matrix[:3,3])
            normals.append(normal @ matrix[:3,:3].T)
        points, normals = np.concatenate(points), np.concatenate(normals)
        _, chosen = np.unique(np.floor(points/0.015).astype(np.int64),axis=0,return_index=True)
        return points[chosen].astype(np.float32),normals[chosen].astype(np.float32)
