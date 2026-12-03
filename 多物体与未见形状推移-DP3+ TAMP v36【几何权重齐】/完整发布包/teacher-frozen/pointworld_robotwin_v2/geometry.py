"""Metric T geometry and robust SE(2) fitting; no simulator state is used."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares


BOXES = ((np.array([.09,.025]),np.array([0.,.04])),
         (np.array([.025,.055]),np.array([0.,-.04])))
POLYGON = np.array([[-.09,.065],[.09,.065],[.09,.015],[.025,.015],
                    [.025,-.095],[-.025,-.095],[-.025,.015],[-.09,.015]])


def wrap(angle):
    return (np.asarray(angle)+np.pi)%(2*np.pi)-np.pi


def rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s],[s,c]])


def template(spacing=.004):
    points=[]
    for half,center in BOXES:
        x,y=np.meshgrid(np.arange(-half[0],half[0]+spacing/2,spacing),
                        np.arange(-half[1],half[1]+spacing/2,spacing))
        points.append(np.stack([x.ravel(),y.ravel()],axis=1)+center)
    return np.unique(np.round(np.concatenate(points),6),axis=0)


def inside(points):
    result=np.zeros(np.asarray(points).shape[:-1],bool)
    for half,center in BOXES:
        result |= np.all(np.abs(points-center)<=half+1e-9,axis=-1)
    return result


def signed_distance(points):
    distances=[]
    for half,center in BOXES:
        q=np.abs(np.asarray(points)-center)-half
        distances.append(np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(np.max(q,axis=-1),0))
    return np.minimum(*distances)


@dataclass
class Pose:
    xy: np.ndarray
    yaw: float
    fit_error: float=0.

    def world(self,points):
        return np.asarray(points)@rotation(self.yaw).T+self.xy

    def local(self,points):
        return (np.asarray(points)-self.xy)@rotation(self.yaw)

    def json(self):
        return dict(xy=self.xy.tolist(),yaw=float(self.yaw),fit_error_m=float(self.fit_error))


def rigid_fit(source,target,trim=.85,iterations=3):
    """Fit corresponding points, rejecting nonrigid/outlier predictions."""
    source,target=np.asarray(source)[:,:2],np.asarray(target)[:,:2]
    if len(source)<4 or source.shape!=target.shape:
        raise ValueError('SE(2) fitting requires corresponding point arrays')
    selected=np.arange(len(source))
    for _ in range(iterations):
        a,b=source[selected].mean(0),target[selected].mean(0)
        u,_,vt=np.linalg.svd((source[selected]-a).T@(target[selected]-b))
        r=vt.T@u.T
        if np.linalg.det(r)<0:
            vt[-1]*=-1
            r=vt.T@u.T
        translation=b-r@a
        residual=np.linalg.norm(source@r.T+translation-target,axis=1)
        selected=np.argsort(residual)[:max(4,int(len(source)*trim))]
    return r,translation,float(np.sqrt(np.mean(residual[selected]**2)))


def predicted_pose(observed,predicted,initial_pose):
    r,t,residual=rigid_fit(observed,predicted)
    return Pose(r@initial_pose.xy+t,float(wrap(initial_pose.yaw+np.arctan2(r[1,0],r[0,0]))),residual)


def coverage(pose,goal,goal_samples=None):
    samples=template(.002) if goal_samples is None else goal_samples
    return float(inside(pose.local(goal.world(samples))).mean())


class PoseEstimator:
    """Visible-surface ICP on dense RGB-D, separate from model voxel sampling."""
    def __init__(self):
        self.points=template(.003)
        self.boundary=np.concatenate([a+(b-a)*np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/.002))),endpoint=False)[:,None]
                                      for a,b in zip(POLYGON,np.roll(POLYGON,-1,axis=0))])
        self.previous=None

    def refine_boundary(self,pose,cameras):
        """Fit CAD top edges to measured silhouettes, masking robot occlusions."""
        usable=[c for c in cameras if 'boundary_distance' in c]
        if not usable:
            return pose
        start=np.r_[pose.xy,pose.yaw]
        def residual(parameters):
            world=Pose(parameters[:2],parameters[2]).world(self.boundary)
            errors=[]
            for camera in usable:
                xyz=np.column_stack([world,np.full(len(world),camera.get('top_height',.77)),np.ones(len(world))])
                cam=xyz@camera['extrinsic'].T
                pixels=cam[:,:3]@camera['intrinsic'].T
                uv=pixels[:,:2]/np.maximum(pixels[:,2:3],1e-6)
                h,w=camera['depth'].shape
                valid=(cam[:,2]>.1)&(uv[:,0]>1)&(uv[:,0]<w-2)&(uv[:,1]>1)&(uv[:,1]<h-2)
                measured=map_coordinates(camera['depth'],[uv[:,1],uv[:,0]],order=1,mode='nearest')
                valid &= (measured>0)&(measured>=cam[:,2]-.004)
                distance=map_coordinates(camera['boundary_distance'],[uv[:,1],uv[:,0]],order=1,mode='nearest')
                errors.append(np.where(valid,distance*cam[:,2]/camera['intrinsic'][0,0],0.))
            return np.r_[np.concatenate(errors),.05*(parameters-start)*[1,1,.1]]
        fit=least_squares(residual,start,bounds=(start-[.015,.015,.25],start+[.015,.015,.25]),
                          loss='soft_l1',f_scale=.002,max_nfev=30,diff_step=1e-3)
        return Pose(fit.x[:2],float(wrap(fit.x[2])),pose.fit_error)

    @staticmethod
    def visible(points,cameras):
        xyz=np.column_stack([points,np.full(len(points),.77),np.ones(len(points))])
        visible=np.zeros(len(points),bool)
        for camera in cameras:
            cam=xyz@camera['extrinsic'].T
            pixels=cam[:,:3]@camera['intrinsic'].T
            uv=np.rint(pixels[:,:2]/np.maximum(pixels[:,2:3],1e-6)).astype(int)
            h,w=camera['depth'].shape
            valid=(cam[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
            ids=np.flatnonzero(valid)
            measured=camera['depth'][uv[ids,1],uv[ids,0]]
            visible[ids] |= (measured>0)&(measured>=cam[ids,2]-.006)
        return visible

    def estimate(self,observed,cameras):
        observed=np.asarray(observed)[:,:2]
        if len(observed)<30:
            raise RuntimeError('Insufficient visible T top surface for pose estimation')
        # Grid selection avoids perspective-density and duplicate-camera bias.
        _,ids=np.unique(np.round(observed/.002).astype(int),axis=0,return_index=True)
        observed=observed[ids]
        tree=cKDTree(observed)
        if self.previous is None:
            angles=np.linspace(-np.pi,np.pi,32,endpoint=False)
        else:
            angles=self.previous.yaw+np.array([-.35,-.15,0,.15,.35,np.pi/2,-np.pi/2,np.pi])
        center=observed.mean(0)
        starts=[Pose(center-self.points.mean(0)@rotation(a).T,float(wrap(a))) for a in angles]
        if self.previous is not None:
            starts.insert(0,self.previous)
        ranked=[]
        for pose in starts:
            world=pose.world(self.points)
            vis=self.visible(world,cameras)
            distances=tree.query(world[vis])[0]
            score=np.mean(np.minimum(distances,.03)) if len(distances) else 1.
            outside=np.maximum(signed_distance(pose.local(observed)),0).mean()
            ranked.append((score+outside,pose))
        candidates=[]
        for _,start in sorted(ranked,key=lambda item:item[0])[:4]:
            pose=Pose(start.xy.copy(),start.yaw)
            for _ in range(18):
                world=pose.world(self.points)
                vis=self.visible(world,cameras)
                if vis.sum()<30: break
                distance,nearest=tree.query(world[vis])
                keep=distance<max(.008,float(np.quantile(distance,.90)))
                r,t,_=rigid_fit(world[vis][keep],observed[nearest[keep]],trim=.95,iterations=2)
                new=Pose(r@pose.xy+t,float(wrap(pose.yaw+np.arctan2(r[1,0],r[0,0]))))
                change=np.linalg.norm(new.xy-pose.xy)+.05*abs(float(wrap(new.yaw-pose.yaw)))
                pose=new
                if change<1e-5: break
            world=pose.world(self.points)
            vis=self.visible(world,cameras)
            distances=tree.query(world[vis])[0]
            outside=np.maximum(signed_distance(pose.local(observed)),0).mean()
            pose.fit_error=float(np.mean(np.minimum(distances,.03))+outside) if len(distances) else 1.
            candidates.append(pose)
        best=min(candidates,key=lambda item:item.fit_error)
        if best.fit_error>.012:
            raise RuntimeError(f'RGB-D T pose fit inconsistent ({best.fit_error:.4f} m)')
        best=self.refine_boundary(best,cameras)
        self.previous=best
        return best
