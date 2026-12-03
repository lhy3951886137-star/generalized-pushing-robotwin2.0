"""Keep distinct routes and fuse local Gaussian priors in control space."""
import numpy as np

from pointworld_robotwin_v2.geometry import rotation, wrap


def stalled(previous,current):
    return (previous is not None and np.linalg.norm(current[:3]-previous[:3])<.004
            and np.linalg.norm(current[3:5]-previous[3:5])<.002
            and abs(float(wrap(current[5]-previous[5])))<.03)


def elite_modes(paths,costs,controls):
    labels=np.full(len(paths),-1)
    modes=[]
    representatives=[]
    feature=paths[:,np.linspace(0,paths.shape[1]-1,7,dtype=int),:2]
    for index in np.argsort(costs):
        if costs[index]>=500:
            break
        distances=[np.linalg.norm(feature[index]-feature[rep],axis=1).max() for rep in representatives]
        if len(modes)<3 and (not distances or min(distances)>.035):
            labels[index]=len(modes)
            representatives.append(index)
            modes.append(controls[index].copy())
        else:
            labels[index]=int(np.argmin(distances))
    return labels,modes


def arc_routes(planner,tip,pose,routes):
    if not routes or planner.samples<7:
        return []
    route=routes[0]
    low=np.flatnonzero((route[1:,2]<.77)&(planner.distance(pose.local(route[1:,:2]))<.016))
    if not len(low):
        return []
    hit=int(low[0])+1
    direction=route[hit,:2]-pose.xy
    direction/=max(1e-8,np.linalg.norm(direction))
    pre=route[hit,:2]+direction*.030
    height=.813
    span=max(.065,np.linalg.norm(planner.polygon,axis=1).max()+.022)
    before=tip[:2]-pose.xy
    start_angle=np.arctan2(before[1],before[0])
    stop_angle=np.arctan2(direction[1],direction[0])
    sweep=(stop_angle-start_angle)%(2*np.pi)
    arcs=[]
    for angle in (sweep,sweep-2*np.pi):
        bends=[np.r_[pose.xy+span*(rotation(theta)@np.array([1.,0.])),height]
               for theta in start_angle+angle*np.array([.35,.72])]
        waypoints=[np.r_[tip[:2],height],*bends,np.r_[pre,height],np.r_[pre,.755],route[-1]]
        arcs.append(planner.route(tip,waypoints))
    return arcs


def fuse_control(path,anchor,sigma,noise,planner_sigma):
    prior=np.diff(path,axis=0)
    search=np.diff(anchor,axis=0)
    planner_variance=max(planner_sigma,.002)**2
    valid=np.isfinite(sigma)
    prior_variance=np.square(np.where(valid,sigma,1.))
    weight=planner_variance/(planner_variance+prior_variance)
    variance=prior_variance*weight
    # The geometric approach stays intact; fuse only aligned planar push steps.
    prior[:,:2]=np.where(valid,weight*prior[:,:2]+(1-weight)*search[:,:2]+
                        np.sqrt(variance)*noise[:,:2],prior[:,:2])
    return prior
