"""Short SE(2) contact candidates constructed only from observed shape and tip.

The quasi-static prior ranks proposals; the planner's dynamics scores every
feasible proposal before execution. No simulator state is read here.
"""
import numpy as np
from pointworld_robotwin_v2.geometry import rotation
from pointworld_robotwin_v2.contact import contact_rollout


def servo_paths(planner, current, pose, count=8):
    cov=planner.pose_cost(pose)[1]
    if (cov<planner.control.servo_coverage or
            abs(planner.angle_difference(pose.yaw-planner.goal.yaw))>planner.control.servo_yaw_radians):
        return []
    polygon=planner.polygon
    edges=np.roll(polygon,-1,axis=0)-polygon
    normals=np.column_stack([-edges[:,1],edges[:,0]])/np.linalg.norm(edges,axis=1)[:,None]
    point=pose.local(np.asarray(current[:2]))
    fraction=np.clip(((point-polygon)*edges).sum(-1)/(edges*edges).sum(-1),0,1)
    nearest=polygon+fraction[:,None]*edges
    gap=np.linalg.norm(nearest-point,axis=1)
    result=[]
    for edge in np.argsort(gap)[:4]:
        normal=rotation(pose.yaw)@normals[edge]
        contact=pose.world(nearest[edge])
        lever=contact-pose.xy
        desired=planner.goal.xy-pose.xy+.8*planner.angle_difference(planner.goal.yaw-pose.yaw)*np.array([-lever[1],lever[0]])
        tangent=np.array([-normal[1],normal[0]])
        inward=-normal
        desired=desired/max(float(np.linalg.norm(desired)),1e-9)
        for steer in (-.3,0.,.3):
            direction=inward+steer*tangent+.25*desired
            direction/=max(float(np.linalg.norm(direction)),1e-9)
            for stroke in (.006,.012,.020,.028):
                low=contact+normal*.012
                end=low+direction*stroke
                waypoints=[]
                travel=np.linspace(current[:2],low,17)[1:-2]
                clear=not (planner.distance(pose.local(travel))<.010).any()
                if current[2]<.775 and gap[edge]<.034 and clear:
                    # Use the existing nearby contact rather than retreat40mm
                    # before every correction. Includes both gap closure and push.
                    waypoints=[np.r_[end,.755]]
                else:
                    pre=contact+normal*.028
                    waypoints=[np.r_[current[:2],.805],np.r_[pre,.805],np.r_[pre,.755],np.r_[end,.755]]
                path=planner.route(current,waypoints,planner.max_delta)
                if (np.abs(path[:,0])>.29).any() or (path[:,1]<-.33).any() or (path[:,1]>.23).any():
                    continue
                if planner.control.name in ('adaptive-v5','adaptive-v6'):
                    path=planner.legal_paths(path[None],pose)[0]
                # Evaluate the execution prefix in the approximate model, not
                # just a remote horizon endpoint. Actual dynamics remains judge.
                future=contact_rollout(path,pose,geometry=planner.geometry)
                prefix=min(getattr(planner,'execution_commands',planner.control.fine_commands),len(future)-1)
                score=.7*planner.pose_cost(future[prefix])[0]+.3*planner.pose_cost(future[-1])[0]
                result.append((score,path,edge,stroke))
    result.sort(key=lambda x:x[0])
    chosen=[]; keys=set()
    if planner.control.name in ('adaptive-v5','adaptive-v6'):
        # Keep leading scores, then explicit edge diversity. This
        # prevents eight strokes on one edge crowding out contact switches.
        leading=[]; seen=set()
        for item in result:
            key=(int(item[2]),float(item[3]))
            if key not in seen:
                leading.append(item);seen.add(key)
            if len(leading)==4:break
        edges_used={int(item[2]) for item in leading}
        for item in result:
            if int(item[2]) not in edges_used:
                leading.append(item);edges_used.add(int(item[2]))
        result=leading+result
    for _,path,edge,stroke in result:
        key=(int(edge),float(stroke))
        if key in keys or any(np.allclose(path,other,atol=1e-6,rtol=0) for other in chosen):
            continue
        keys.add(key);chosen.append(path)
        if len(chosen)==count:break
    return chosen


def torque_proposals(planner,current,pose,count=4):
    """Four endpoint contacts whose signed moment agrees with the yaw error."""
    yaw=planner.angle_difference(planner.goal.yaw-pose.yaw)
    if planner.control.name not in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6') or abs(yaw)<=np.pi/3:
        return []
    polygon=planner.polygon
    edges=np.roll(polygon,-1,axis=0)-polygon
    normals=np.column_stack([-edges[:,1],edges[:,0]])/np.linalg.norm(edges,axis=1)[:,None]
    local_center=np.zeros(2) if planner.geometry is None else planner.geometry.center
    center=pose.world(local_center);sign=np.sign(yaw)
    options=[]
    for edge in range(len(edges)):
        normal=rotation(pose.yaw)@normals[edge]
        for fraction in (.12,.88):
            contact=pose.world(polygon[edge]+fraction*edges[edge])
            lever=contact-center
            tangent=sign*np.array([-lever[1],lever[0]])/max(float(np.linalg.norm(lever)),1e-8)
            force=-.70*normal+.65*tangent
            force/=max(float(np.linalg.norm(force)),1e-8)
            moment=float(lever[0]*force[1]-lever[1]*force[0])
            if sign*moment<.025 or np.dot(force,-normal)<.20:
                continue
            pre=contact+normal*.028;low=contact+normal*.011
            if planner.distance(pose.local(pre))<.022:continue
            travel=np.linspace(current[:2],low,21)[1:-2]
            clear=not (planner.distance(pose.local(travel))<.010).any()
            for stroke in (.040,.065):
                end=low+stroke*force
                if current[2]<.775 and np.linalg.norm(current[:2]-low)<.040 and clear:
                    waypoints=[np.r_[end,.755]]
                else:
                    waypoints=[np.r_[current[:2],.805],np.r_[pre,.805],np.r_[pre,.755],np.r_[low,.755],np.r_[end,.755]]
                path=planner.route(current,waypoints,planner.max_delta)
                if (np.abs(path[:,0])>.29).any() or (path[:,1]<-.33).any() or (path[:,1]>.23).any():continue
                future=contact_rollout(path,pose,geometry=planner.geometry)
                predicted_yaw_gain=abs(yaw)-abs(planner.angle_difference(planner.goal.yaw-future[-1].yaw))
                priority=predicted_yaw_gain+2*sign*moment-.08*np.linalg.norm(current[:2]-pre)
                options.append({'path':path,'edge':int(edge),'fraction':fraction,'stroke':stroke,
                                'moment':moment,'force':force.tolist(),'lever':lever.tolist(),'priority':float(priority)})
    options.sort(key=lambda x:x['priority'],reverse=True)
    selected=[];used=set()
    for entry in options:
        key=(entry['edge'],entry['fraction'])
        if key in used:continue
        used.add(key);selected.append(entry)
        if len(selected)==count:break
    return selected


def stalled_contact_paths(planner,current,pose):
    """Four direct local strokes after measured pose AND tip stagnation."""
    if planner.control.name not in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6') or planner.stagnant<2 or current[2]>=.775:
        return []
    if planner.pose_cost(pose)[1]<.72:return []
    gap=float(planner.distance(pose.local(current[:2])))
    if not .002<=gap<=.040:return []
    direction=planner.goal.xy-pose.xy
    if np.linalg.norm(direction)<1e-6:direction=pose.xy-current[:2]
    direction=direction/max(float(np.linalg.norm(direction)),1e-9)
    yaw=planner.angle_difference(planner.goal.yaw-pose.yaw)
    length=float(np.clip(gap-.010+.007,.007,.028))
    paths=[]
    for angle in (0.,-.56,.56,np.copysign(1.57,yaw if yaw else 1.)):
        endpoint=np.asarray(current).copy();endpoint[:2]+=length*(rotation(angle)@direction)
        if abs(endpoint[0])>.29 or not -.33<=endpoint[1]<=.23:continue
        paths.append(planner.route(current,[endpoint]))
    return paths
