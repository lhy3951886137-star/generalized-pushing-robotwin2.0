"""Short local push candidates from observed geometry, without re-approaching."""
import numpy as np

def local_push_paths(planner,current,pose):
    if not planner.fine or not .750<=current[2]<.768:
        return []
    point=pose.local(np.asarray(current[:2]))
    polygon=planner.polygon
    edges=np.roll(polygon,-1,axis=0)-polygon
    fraction=np.clip(((point-polygon)*edges).sum(-1)/(edges*edges).sum(-1),0,1)
    nearest=polygon+fraction[:,None]*edges
    distances=np.linalg.norm(nearest-point,axis=1)
    edge=int(np.argmin(distances)); gap=float(distances[edge])
    if not .006<=float(planner.distance(point))<=.026:
        return []
    contact=pose.world(nearest[edge])
    inward=(contact-current[:2])/max(gap,1e-8)
    lever=contact-pose.xy
    desired=planner.goal.xy-pose.xy+.8*planner.angle_difference(planner.goal.yaw-pose.yaw)*np.array([-lever[1],lever[0]])
    desired/=max(float(np.linalg.norm(desired)),1e-8)
    steered=.7*inward+.3*desired
    steered/=max(float(np.linalg.norm(steered)),1e-8)
    result=[]
    for direction,extra in ((inward,0.),(steered,.004)):
        length=float(np.clip(gap-.010+extra,.004,.012))
        endpoint=np.asarray(current).copy()
        endpoint[:2]+=direction*length
        path=planner.route(current,[endpoint])
        # The entire micro-stroke fits the precision execution budget of4.
        if (np.max(np.linalg.norm(path[4:]-path[4],axis=1))<1e-7
                and not any(np.allclose(path,previous,rtol=0,atol=1e-6) for previous in result)):
            result.append(path)
    return result
