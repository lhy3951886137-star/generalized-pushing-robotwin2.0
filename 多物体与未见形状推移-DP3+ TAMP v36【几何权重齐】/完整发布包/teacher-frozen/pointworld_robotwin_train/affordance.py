"""Local surface policies and a learned estimate of remaining teacher cost."""
import numpy as np
import torch
from torch import nn

from pointworld_robotwin_train.contact_skip import contact_possible
from pointworld_robotwin_v2.geometry import rotation, wrap


def local_features(cloud,goal_cloud,tip,pose,goal):
    xyz = cloud[:,:3]
    xy = pose.local(xyz[:,:2])
    goal_xy = pose.local(goal_cloud[:,:2])
    target = pose.local(goal.xy)
    displacement = pose.local(tip[:2])
    delta_yaw = float(wrap(goal.yaw-pose.yaw))
    normal = cloud[:,3:6].copy() if cloud.shape[1]>=6 else np.zeros_like(xyz)
    normal[:,:2] = normal[:,:2]@rotation(pose.yaw)
    radial = xy-xy.mean(0)
    radius = np.linalg.norm(radial,axis=1)
    # Short-range curvature from the covariance of local 2-D neighborhoods.
    distances = np.sum((xy[:,None]-xy[None])**2,axis=-1)
    k = min(10,len(xy)-1)
    neighbors = np.argpartition(distances,k,axis=1)[:,:k+1]
    local = xy[neighbors]-xy[neighbors].mean(1,keepdims=True)
    spectrum = np.linalg.eigvalsh(local.transpose(0,2,1)@local)
    curvature = spectrum[:,0]/np.maximum(spectrum.sum(-1),1e-7)
    normalized = np.column_stack([xy/.10,(xyz[:,2]-np.median(xyz[:,2]))/.03,normal,
                                  radial/.10,radius/.10,curvature])
    condition = np.r_[target/.15,displacement/.15,(tip[2]-.755)/.08,np.sin(delta_yaw),np.cos(delta_yaw)]
    return normalized.astype(np.float32),(goal_xy/.15).astype(np.float32),condition.astype(np.float32)


class SurfacePolicy(nn.Module):
    def __init__(self,gaussian=False):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(10,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.goal = nn.Sequential(nn.Linear(2,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(119,128),nn.SiLU(),nn.Linear(128,96))
        self.points = nn.Sequential(nn.Linear(160,128),nn.SiLU(),nn.Linear(128,43 if gaussian else 23))
        self.value = nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,cloud,goal,condition):
        per_point = self.encode(cloud)
        target = self.goal(goal).amax(dim=1)
        features = self.context(torch.cat([per_point.amax(1),target,condition],dim=-1))
        output = self.points(torch.cat([per_point,features[:,None].expand(-1,len(per_point[0]),-1)],dim=-1))
        return output,self.value(features)[:,0].sigmoid()


def action_sigma(logits):
    return .015+.285*logits.sigmoid()


class PolicyGuidance:
    def __init__(self,checkpoint,geometry,gaussian=False):
        self.model = SurfacePolicy(gaussian).eval()
        self.model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state'])
        self.geometry = geometry
        self.cloud = None
        self.robot = None
        self.observed_pose = None
        self.stationary = True
        count = min(len(geometry.samples),128)
        self.samples = geometry.samples[np.linspace(0,len(geometry.samples)-1,count,dtype=int)]

    def observe(self,cloud,robot,pose):
        if self.observed_pose is not None:
            self.stationary = (np.linalg.norm(pose.xy-self.observed_pose.xy)<=.002 and
                               abs(float(wrap(pose.yaw-self.observed_pose.yaw)))<.025)
        order = np.lexsort((cloud[:,1],cloud[:,0]))
        keep = order[np.linspace(0,len(order)-1,160,dtype=int)]
        self.cloud = np.asarray(cloud[keep])
        self.robot = np.asarray(robot)
        self.observed_pose = pose

    def contact_culling(self,paths,tip,observed,pose):
        if not self.stationary:
            return np.ones(len(paths),dtype=bool)
        footprint = pose.world(self.geometry.polygon)
        top = np.max(observed[:,2]); bottom = min(np.min(observed[:,2]),top-.031)
        target = np.concatenate([np.column_stack([footprint,np.full(len(footprint),z)]) for z in [top,bottom]])
        return contact_possible(paths,self.robot,tip,target)

    @torch.inference_mode()
    def estimate(self,cloud,tip,pose,goal):
        conditions = local_features(cloud,goal.world(self.samples),tip,pose,goal)
        tensor = [torch.from_numpy(field[None]) for field in conditions]
        logits,remaining = self.model(*tensor)
        return logits[0].numpy(),float(remaining[0])

    @torch.inference_mode()
    def terminal_value(self,cloud,tip,pose,goal):
        # Reattach current visible normals by point identity when the same set
        # is propagated. For other samplings, zero unknown normal components.
        if len(cloud)>160:
            order = np.linspace(0,len(cloud)-1,160,dtype=int)
            cloud = cloud[order]
        _,value = self.estimate(cloud,tip,pose,goal)
        return .75*value

    def proposals(self,routes,tip,pose,goal):
        output,_ = self.estimate(self.cloud,tip,pose,goal)
        return [path for path,_,_ in self.surface_routes(output,tip,pose)]+routes

    def surface_routes(self,output,tip,pose):
        local = pose.local(self.cloud[:,:2])
        boundary = np.abs(self.geometry.distance(local))<.011
        selected = []
        active = []
        for index in np.argsort(-output[:,0]):
            if not boundary[index] or any(np.linalg.norm(local[index]-local[j])<.022 for j in active):
                continue
            here = self.cloud[index,:2]
            direction = output[index,1:3]@rotation(pose.yaw).T
            norm = np.linalg.norm(direction)
            if norm<.05:
                continue
            direction /= norm
            pre = here-.026*direction
            if self.geometry.distance(pose.local(pre))<.008:
                continue
            # Use the learned 10-step push as an offset sequence after reaching
            # the pre-push location. The search still checks IK and landing.
            offsets = output[index,3:23].reshape(10,2)@rotation(pose.yaw).T*.10
            baseline = here-.011*direction
            xy = baseline+np.cumsum(np.clip(offsets,-.016,.016),axis=0)
            start = np.r_[pre,.755]
            lifted = tip[2]>.781 or (self.geometry.distance(pose.local(np.linspace(tip[:2],pre,14)[3:]))<.011).any()
            waypoints = ([np.r_[tip[:2],.805],np.r_[pre,.805]] if lifted else [])+[start,np.r_[baseline,.755]]
            waypoints.extend(np.column_stack([xy,np.full(10,.755)]))
            selected.append((self.route(tip,waypoints),index,baseline))
            active.append(index)
            if len(selected)>=5:
                break
        return selected

    def gaussian_routes(self,routes,tip,pose,goal):
        if not routes:
            return []
        output,_ = self.estimate(self.cloud,tip,pose,goal)
        fusion = []
        for path,index,baseline in self.surface_routes(output,tip,pose):
            reached = np.flatnonzero(np.linalg.norm(path-np.r_[baseline,.755],axis=1)<1e-5)
            if not len(reached) or reached[0]>=20:
                continue
            first = reached[0]
            count = min(10,20-first)
            # Match the planner's push phase to the prior's start rather than
            # mixing a planar push with a lift or the opposite approach.
            matches = []
            for route in routes:
                steps = np.diff(route,axis=0)
                low = np.flatnonzero((route[:-1,2]<.77)&(np.linalg.norm(steps[:,:2],axis=1)>.001)
                      &(np.abs(self.geometry.distance(pose.local(route[:-1,:2])))<.02))
                if len(low):
                    matches.append((np.linalg.norm(route[low[0],:2]-baseline),steps[low[0]:,:2]))
            if not matches:
                continue
            distance,steps = min(matches,key=lambda pair:pair[0])
            if distance>.045:
                continue
            count = min(count,len(steps))
            noise = np.full((20,2),np.inf)
            local_sigma = action_sigma(torch.from_numpy(output[index,23:])).numpy().reshape(10,2)*.10
            global_sigma = np.sqrt(local_sigma**2@(rotation(pose.yaw)**2).T)
            noise[first:first+count] = np.maximum(global_sigma[:count],distance*.12)
            anchor = np.diff(path,axis=0)
            anchor[first:first+count,:2] = steps[:count]
            anchor = np.vstack([path[0],path[0]+np.cumsum(anchor,axis=0)])
            fusion.append((path,anchor,noise))
            if len(fusion)==3:
                break
        return fusion

    def route(self,tip,waypoints):
        points = [np.asarray(tip)]
        for goal in waypoints:
            start = points[-1]
            count = max(1,int(np.ceil(np.linalg.norm(goal-start)/.02)))
            points.extend(np.linspace(start,goal,count+1)[1:])
        while len(points)<21: points.append(points[-1])
        return np.asarray(points[:21])
