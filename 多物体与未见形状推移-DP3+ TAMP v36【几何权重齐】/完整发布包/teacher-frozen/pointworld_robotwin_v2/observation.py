"""Two-view RGB-D fusion with a dense pose mask and training-scale model voxels."""
import cv2
import numpy as np


def camera_cloud(observation):
    h,w=observation['rgb'].shape[:2]
    rgb=cv2.resize(observation['rgb'],(320,180),interpolation=cv2.INTER_AREA)
    depth=cv2.resize(observation['depth'].astype(np.float32),(320,180),interpolation=cv2.INTER_NEAREST_EXACT)/1000.
    intrinsic=observation['intrinsic_cv'].astype(np.float32).copy()
    intrinsic[0]*=320/w
    intrinsic[1]*=180/h
    intrinsic[0,2]+=.5*(320/w-1)
    intrinsic[1,2]+=.5*(180/h-1)
    extrinsic=np.eye(4,dtype=np.float32)
    extrinsic[:3]=observation['extrinsic_cv'][:3]
    inverse=np.linalg.inv(extrinsic)
    v,u=np.mgrid[:180,:320]
    xyz=np.stack([(u-intrinsic[0,2])/intrinsic[0,0],(v-intrinsic[1,2])/intrinsic[1,1],np.ones_like(u)],-1)*depth[...,None]
    world=xyz@inverse[:3,:3].T+inverse[:3,3]
    normal=np.cross(np.gradient(world,axis=1),np.gradient(world,axis=0))
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-8)
    normal[np.sum(normal*(inverse[:3,3]-world),axis=-1)<0]*=-1
    red=(rgb[:,:,0]>100)&(rgb[:,:,0].astype(float)>1.8*rgb[:,:,1])&(rgb[:,:,0].astype(float)>1.8*rgb[:,:,2])
    count,labels,stats,_=cv2.connectedComponentsWithStats(red.astype(np.uint8),8)
    if count>1:
        red=labels==(1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])))
    valid=(depth>.1)&(depth<3)&(np.abs(world[:,:,0])<.36)&(world[:,:,1]>-.36)&(world[:,:,1]<.31)&(world[:,:,2]>.735)&(world[:,:,2]<.96)
    task=red&(world[:,:,2]>.742)&(world[:,:,2]<.778)&valid
    # Rendered depth has a small camera-dependent surface offset. Estimate the
    # top plane from measured red points rather than clipping around ideal CAD Z.
    top_height=float(np.percentile(world[task,2],70)) if task.any() else .77
    top=task&(np.abs(world[:,:,2]-top_height)<.001)
    mask=top.astype(np.uint8)
    boundary_distance=(cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
                       -cv2.distanceTransform(mask,cv2.DIST_L2,5))
    camera=dict(rgb=rgb,depth=depth,intrinsic=intrinsic,extrinsic=extrinsic,
                top_mask=mask,top_height=top_height,boundary_distance=boundary_distance)
    return camera,world[valid],rgb[valid]/255.,normal[valid],task[valid],world[top]


def observe(observations,max_points=1800):
    cameras,points,colors,normals,masks,tops=[],[],[],[],[],[]
    for observation in observations:
        camera,p,c,n,m,top=camera_cloud(observation)
        cameras.append(camera)
        points.append(p); colors.append(c); normals.append(n); masks.append(m); tops.append(top)
    points,colors,normals,masks=map(np.concatenate,(points,colors,normals,masks))
    _,ids=np.unique(np.floor(points/.015).astype(np.int64),axis=0,return_index=True)
    points,colors,normals,masks=points[ids],colors[ids],normals[ids],masks[ids]
    if len(points)>max_points:
        obj=np.flatnonzero(masks)
        background=np.flatnonzero(~masks)
        budget=max_points-len(obj)
        if budget<0:
            obj=obj[np.linspace(0,len(obj)-1,max_points,dtype=int)]
            ids=obj
        else:
            ids=np.r_[obj,background[np.linspace(0,len(background)-1,budget,dtype=int)]]
        points,colors,normals,masks=points[ids],colors[ids],normals[ids],masks[ids]
    if masks.sum()<12:
        raise RuntimeError('T RGB-D mask has insufficient model points')
    return dict(points=points.astype(np.float32),colors=colors.astype(np.float32),normals=normals.astype(np.float32),
                object_mask=masks,top_points=np.concatenate(tops).astype(np.float32),cameras=cameras,**cameras[0])
