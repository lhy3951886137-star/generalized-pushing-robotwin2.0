"""Optional quasi-static contact prior, separate from the pretrained world model."""
import numpy as np
from pointworld_robotwin_v2.geometry import POLYGON,Pose,rotation,inside,wrap


COM=np.array([0.,(.009*.04-.0055*.04)/.0145])
RADIUS2=.00396


def contact_rollout(path,initial,radius=.012,geometry=None):
    pose=Pose(initial.xy.copy(),initial.yaw)
    poses=[pose]
    polygon=POLYGON if geometry is None else geometry.polygon
    com=COM if geometry is None else geometry.center
    radius2=RADIUS2 if geometry is None else geometry.radius2
    edges=np.roll(polygon,-1,axis=0)-polygon
    normals=np.column_stack([-edges[:,1],edges[:,0]])/np.linalg.norm(edges,axis=1)[:,None]
    for start,end in zip(path[:-1],path[1:]):
        motion=end[:2]-start[:2]
        if min(start[2],end[2])<.775 and np.linalg.norm(motion)>1e-7:
            # Small steps avoid jumping through the narrow stem or a corner.
            steps=max(1,int(np.ceil(np.linalg.norm(motion)/.003)))
            for i in range(1,steps+1):
                point=start[:2]+motion*i/steps
                local=pose.local(point)
                fraction=np.clip(((local-polygon)*edges).sum(-1)/(edges*edges).sum(-1),0,1)
                nearest=polygon+fraction[:,None]*edges
                distances=np.linalg.norm(local-nearest,axis=1)
                edge=int(np.argmin(distances))
                inward=-rotation(pose.yaw)@normals[edge]
                in_shape=inside(local) if geometry is None else geometry.contains(local)
                distance=float(distances[edge])*(-1 if in_shape else 1)
                depth=radius-distance
                if depth<=0 or np.dot(motion,inward)<=0:
                    continue
                center=pose.world(com)
                lever=pose.world(nearest[edge])-center
                torque=float(lever[0]*inward[1]-lever[1]*inward[0])
                displacement=min(depth,.004)
                scale=displacement/(1+torque*torque/radius2)
                yaw=float(wrap(pose.yaw+scale*torque/radius2))
                center=center+scale*inward
                pose=Pose(center-rotation(yaw)@com,yaw)
        poses.append(pose)
    return poses
