"""Adaptive MPPI over neural rigid-pose rollouts and contact-switch candidates."""
import time
import numpy as np
from scipy.interpolate import CubicSpline
from pointworld_robotwin_v2.geometry import Pose,POLYGON,rotation,wrap,template,coverage,predicted_pose,signed_distance
from pointworld_robotwin_v2.contact import contact_rollout


def importance_weights(costs,temperature=.12,elite_fraction=.35):
    costs=np.asarray(costs,float)
    valid=np.isfinite(costs)&(costs<500.)
    if not valid.any():
        raise RuntimeError('All candidate trajectories fail reachability checks')
    ids=np.flatnonzero(valid)
    scale=max(float(np.std(costs[ids])),1e-6)
    elite=ids[np.argsort(costs[ids])[:max(2,int(np.ceil(len(ids)*elite_fraction)))]]
    weights=np.zeros(len(costs))
    weights[elite]=np.exp(-(costs[elite]-costs[elite].min())/(scale*temperature))
    weights/=weights.sum()
    return weights,scale


def landing_collision(paths,pose,distance=signed_distance):
    dropping=(paths[:,:-1,2]-paths[:,1:,2]>.002)&(paths[:,:-1,2]>=.775)&(paths[:,1:,2]<.79)
    clearance=distance(pose.local(paths[:,1:,:2]))
    return np.any(dropping&(clearance<.020),axis=1)


class MPPI:
    def __init__(self,dynamics,goal,seed,feasibility,samples=24,iterations=3,horizon=20,max_delta=.02,contact_weight=0.,
                 precision=False,geometry=None,proposal_ranker=None,record_candidates=False,
                 contact_culling=None,terminal_value=None,multimodal=False,gaussian_prior=None,precision_probes=False,
                 control_profile='legacy'):
        if horizon%10 or horizon<10:
            raise ValueError('Horizon must be a positive multiple of 10')
        self.dynamics=dynamics
        self.goal=goal
        self.rng=np.random.default_rng(seed)
        self.feasibility=feasibility
        self.samples=samples
        self.iterations=iterations
        self.horizon=horizon
        self.max_delta=max_delta
        self.contact_weight=contact_weight
        self.precision=precision
        self.fine=False
        self.nominal=np.zeros((horizon,3))
        self.geometry=geometry
        self.proposal_ranker=proposal_ranker
        self.record_candidates=record_candidates
        self.contact_culling=contact_culling
        self.terminal_value=terminal_value
        self.multimodal=multimodal
        self.gaussian_prior=gaussian_prior
        self.precision_probes=precision_probes
        from pointworld_robotwin_v2.control_contract import contract
        self.control=contract(control_profile)
        self.fine_step=self.control.fine_delta
        self.execution_commands=self.control.coarse_commands
        self.modes=[]
        self.stagnant=0
        self.previous_state=None
        self.candidate_bank=None
        self.candidate_scores=None
        self.candidate_weights=None
        self.polygon=POLYGON if geometry is None else geometry.polygon
        self.distance=signed_distance if geometry is None else geometry.distance
        self.goal_samples=template(.002) if geometry is None else geometry.samples
        self.calls=0
        self.rotation_phase=False
        self.approach=None
        self.approach_pose=None
        self.approach_yaw=None

    def paths(self,controls,current):
        result=np.zeros((len(controls),self.horizon+1,3),np.float32)
        result[:,0]=current
        result[:,1:]=current[None,None]+np.cumsum(controls,axis=1)
        result[:,:,0]=np.clip(result[:,:,0],-.29,.29)
        result[:,:,1]=np.clip(result[:,:,1],-.33,.23)
        result[:,1:,2]=np.clip(result[:,1:,2],.755,.84)
        return result

    def route(self,current,waypoints,step=.02):
        points=[np.asarray(current,float)]
        for index,end in enumerate(waypoints):
            start=points[-1].copy()
            spacing=self.fine_step if self.fine and index==len(waypoints)-1 else step
            count=max(1,int(np.ceil(np.linalg.norm(np.asarray(end)-start)/spacing)))
            points.extend(start+(np.asarray(end)-start)*i/count for i in range(1,count+1))
        points=np.asarray(points)
        if len(points)<self.horizon+1:
            points=np.concatenate([points,np.repeat(points[-1,None],self.horizon+1-len(points),axis=0)])
        return points[:self.horizon+1]

    def legal_paths(self,paths,pose):
        """Retime each polyline under caps; do not shrink its spatial endpoint.

        Routes exceeding the horizon are truncated in time. Within the horizon,
        every original waypoint is reached rather than scaled independently.
        """
        output=np.empty_like(paths)
        for candidate,path in enumerate(paths):
            points=[np.asarray(path[0],dtype=float)]
            for target in path[1:]:
                if len(points)>self.horizon:break
                target=np.asarray(target,dtype=float)
                remaining=target-points[-1];length=float(np.linalg.norm(remaining))
                if length<1e-8:
                    points.append(target.copy());continue
                while length>=1e-8 and len(points)<=self.horizon:
                    start=points[-1];direction=remaining/length
                    trial=start+direction*min(length,self.max_delta)
                    cap=self.max_delta
                    if self.fine and min(start[2],trial[2])<.775 and min(float(self.distance(pose.local(start[:2]))),float(self.distance(pose.local(trial[:2]))))<.025:
                        cap=self.fine_step
                    endpoint=target.copy() if length<=cap+1e-9 else start+direction*cap
                    points.append(endpoint)
                    remaining=target-endpoint;length=float(np.linalg.norm(remaining))
            while len(points)<self.horizon+1:points.append(points[-1].copy())
            output[candidate]=np.asarray(points[:self.horizon+1])
        return output

    def contact_routes(self,current,pose):
        translation=self.goal.xy-pose.xy
        yaw=self.angle_difference(self.goal.yaw-pose.yaw)
        contacts=[]
        for edge,(a,b) in enumerate(zip(self.polygon,np.roll(self.polygon,-1,axis=0))):
            tangent=b-a
            outward=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
            normal=rotation(pose.yaw)@outward
            for fraction in [.2,.5,.8]:
                local=a+(b-a)*fraction
                contact=pose.world(local)
                lever=contact-pose.xy
                desired=translation+.8*yaw*np.array([-lever[1],lever[0]])
                alignment=float(np.dot(desired,-normal))
                if alignment<=0: continue
                pre=contact+normal*.040
                length=float(np.clip(np.linalg.norm(desired),.002 if self.fine else .004,.020 if self.fine else .065))
                push=contact+normal*.011-normal*length
                line=np.linspace(current[:2],pre,14)[3:]
                blocked=(self.distance(pose.local(line))<.008).any()
                waypoints=[]
                if blocked or current[2]>.78:
                    waypoints.extend([[current[0],current[1],.805],[pre[0],pre[1],.805]])
                waypoints.extend([[pre[0],pre[1],.755],[push[0],push[1],.755]])
                if self.control.name in ('adaptive-v4','adaptive-v5','adaptive-v6') and current[2]<.775:
                    low=contact+normal*.011
                    gap=float(self.distance(pose.local(current[:2])))
                    travel=np.linspace(current[:2],low,17)[1:-2]
                    if (.002<=gap<=.035 and np.dot(current[:2]-contact,normal)>0
                            and not (self.distance(pose.local(travel))<.010).any()):
                        waypoints=[np.r_[low,.755],np.r_[push,.755]]
                path=self.route(current,waypoints,self.max_delta)
                # Candidate construction uses observed geometry only; learned
                # dynamics and goal costs decide whether the push is worthwhile.
                contacts.append((alignment-.08*np.linalg.norm(pre-current[:2]),path,edge))
        contacts.sort(key=lambda item:item[0],reverse=True)
        selected=[]
        seen=set()
        for item in contacts:
            if item[2] not in seen:
                selected.append(item[1]); seen.add(item[2])
        selected.extend(item[1] for item in contacts)
        return selected

    def angle_difference(self,angle):
        order=1 if self.geometry is None else self.geometry.symmetry
        return float(wrap(angle*order))/order

    def pose_cost(self,pose):
        distance=float(np.linalg.norm(pose.xy-self.goal.xy))
        angle=abs(self.angle_difference(pose.yaw-self.goal.yaw))
        cov=(coverage(pose,self.goal,self.goal_samples) if self.geometry is None else
             float((self.distance(pose.local(self.goal.world(self.goal_samples)))<=0).mean()))
        if self.control.name in ('adaptive-v5','adaptive-v6') and self.rotation_phase:
            bound=max(abs(float(pose.xy[0]))-.185,0.)+max(abs(float(pose.xy[1]))-.145,0.)
            return 2.8*distance+.90*angle+.15*(1.-cov)+12.*bound,cov
        return 5.*distance+.60*angle+.70*(1.-cov),cov

    def costs(self,predicted,paths,controls,observed,pose,reachability,pose_rollouts=None):
        values=[]
        records=[]
        for candidate,(future,path,control,reach) in enumerate(zip(predicted,paths,controls,reachability)):
            if reach>=500:
                values.append(float(reach)); records.append(dict(reachable=False)); continue
            def pose_at(index):
                if pose_rollouts is not None:
                    state=pose_rollouts[candidate,index]
                    return Pose(state[:2],float(state[2]),0.)
                return predicted_pose(observed,future[index],pose)
            final=pose_at(-1)
            task,cov=self.pose_cost(final)
            middle=[]
            for index in range(10,self.horizon,10):
                middle.append(self.pose_cost(pose_at(index))[0])
            if middle: task+=.2*np.mean(middle)
            prefix_cov=None
            if self.control.name!='legacy':
                length=self.execution_commands
                prefix_pose=pose_at(length)
                prefix_cost,prefix_cov=self.pose_cost(prefix_pose)
                # Value the state actually executed before the next observation.
                task=.6*prefix_cost+.4*task
            auxiliary=None
            if self.contact_weight>0:
                physical=contact_rollout(path,pose,geometry=self.geometry)
                auxiliary=self.pose_cost(physical[-1])[0]
                auxiliary+=.2*np.mean([self.pose_cost(physical[j])[0] for j in range(10,self.horizon,10)]) if self.horizon>10 else 0.
                weight=self.contact_weight*(10 if self.fine else 1)
                task=(task+weight*auxiliary)/(1+weight)
            task_without_terminal=task
            discounted_terminal=0.
            if self.terminal_value is not None:
                discounted_terminal=(.98**self.horizon)*self.terminal_value(future[-1],path[-1],final,self.goal)
                task += discounted_terminal
            z_drift=float(np.mean(np.abs(future[-1,:,2]-observed[:,2])))
            far=max(float(np.linalg.norm(path[-1,:2]-final.xy))-.12,0.)
            energy=float(np.mean(np.linalg.norm(control,axis=1)))/self.max_delta
            smooth=float(np.mean(np.linalg.norm(np.diff(control,axis=0),axis=1)))/self.max_delta
            value=task+4.*final.fit_error+3.*z_drift+.05*far+.0002*energy+.0005*smooth+reach
            values.append(value)
            records.append(dict(reachable=True,predicted_pose=final.json(),predicted_coverage=cov,
                                task_cost_without_terminal=task_without_terminal,
                                discounted_terminal_cost=discounted_terminal,
                                point_rigidity_error_m=final.fit_error,z_drift_m=z_drift,
                                auxiliary_contact_cost=auxiliary,contact_weight=self.contact_weight*(10 if self.fine else 1)))
            if self.control.name!='legacy':
                records[-1]['predicted_execution_prefix_coverage']=prefix_cov
            if self.control.name in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):records[-1]['exact_physics_pose_scores']=pose_rollouts is not None
        return np.asarray(values),records

    def plan(self,current,observed,pose):
        started=time.monotonic()
        control_pose=getattr(self,"control_observation",pose)
        self.fine=bool(self.precision and np.linalg.norm(control_pose.xy-self.goal.xy)<.04
                       and abs(self.angle_difference(control_pose.yaw-self.goal.yaw))<.4)
        if self.control.name in ('adaptive-v5','adaptive-v6'):
            yaw_error=abs(self.angle_difference(pose.yaw-self.goal.yaw))
            self.rotation_phase=bool(yaw_error>(np.pi/6 if self.rotation_phase else np.pi/3))
        observed_coverage=self.pose_cost(control_pose)[1]
        if self.control.name!='legacy':
            self.fine |= bool(self.precision and observed_coverage>=self.control.servo_coverage
                              and abs(self.angle_difference(control_pose.yaw-self.goal.yaw))<self.control.servo_yaw_radians)
        self.fine_step=self.control.fine_limit(observed_coverage)
        if self.control.name in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6') and observed_coverage>=self.control.short_prefix_coverage:
            self.fine=bool(self.precision)
        self.execution_commands=self.control.execution_commands(observed_coverage,self.fine)
        if self.control.name in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
            state=np.r_[current,pose.xy,pose.yaw,observed_coverage]
            if self.previous_state is not None:
                old=self.previous_state
                unchanged=(np.linalg.norm(current-old[:3])<.003 and np.linalg.norm(pose.xy-old[3:5])<.0015
                           and abs(self.angle_difference(pose.yaw-old[5]))<.03 and abs(observed_coverage-old[6])<.005)
                self.stagnant=self.stagnant+1 if unchanged else 0
            self.previous_state=state
        if self.control.name!='legacy' and hasattr(self.dynamics,'configure_prefix'):
            self.dynamics.configure_prefix(self.execution_commands,self.horizon)
        if self.approach is not None and (len(self.approach)==0 or np.linalg.norm(pose.xy-self.approach_pose)>.015
                or (self.approach_yaw is not None and abs(float(wrap(pose.yaw-self.approach_yaw)))>.15)):
            self.approach=None
        if self.multimodal:
            from pointworld_robotwin_v2.modes import arc_routes, elite_modes, stalled
            state=np.r_[current,pose.xy,pose.yaw]
            self.stagnant=self.stagnant+1 if stalled(self.previous_state,state) else 0
            self.previous_state=state
            if self.stagnant>=2:
                self.approach=None
        committed=self.approach is not None
        prefix=None
        if committed:
            # Finish the previously scored lift/reposition before changing
            # contact mode. Otherwise MPC can keep selecting a new lift forever.
            prefix=np.diff(np.vstack([current,self.approach]),axis=0)
            pending=np.zeros((1,self.horizon,3)); pending[0,:len(prefix)]=prefix
            check=self.paths(pending,current)
            if landing_collision(check,pose,self.distance)[0] or self.feasibility(check)[0]>=500:
                # A changed observation can invalidate an old approach. Release
                # the mode before candidate generation, retaining a safe hold.
                self.approach=None; prefix=None; committed=False
                self.nominal[:]=0.
        if self.control.name=='adaptive-v6' and prefix is not None and self.fine:
            # A new RGB-D frame may improve the nearby contact. Keep
            # the previously scored route in nominal slot0, while
            # allowing every other candidate to replan after3 commands.
            self.nominal[:len(prefix)]=prefix
            self.approach=None;prefix=None;committed=False
        routes=self.contact_routes(current,pose)
        if routes and self.proposal_ranker is not None:
            routes=self.proposal_ranker(routes,current,pose,self.goal)
        if self.calls==0 and routes:
            self.nominal=np.diff(routes[0],axis=0)
        arcs=arc_routes(self,current,pose,routes) if self.multimodal else []
        priors=self.gaussian_prior(routes,current,pose,self.goal) if self.gaussian_prior else []
        probes=[]
        if self.precision_probes and prefix is None:
            from pointworld_robotwin_v2.precision_probes import local_push_paths
            probes=local_push_paths(self,current,pose)
        servos=[]
        torques=[]
        jogs=[]
        if self.control.name!='legacy' and prefix is None:
            from pointworld_robotwin_v2.servo_candidates import servo_paths,torque_proposals
            servos=servo_paths(self,current,pose)
            torques=torque_proposals(self,current,pose)
            if self.control.name in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
                from pointworld_robotwin_v2.servo_candidates import stalled_contact_paths
                jogs=stalled_contact_paths(self,current,pose)
        best=None
        trace=[]
        for iteration in range(self.iterations):
            knots=self.rng.normal(size=(self.samples,5,3))
            noise=CubicSpline(np.linspace(0,1,5),knots,axis=1)(np.linspace(0,1,self.horizon))
            noise[:,:,2]=0.  # Z changes only in explicit lift/reposition routes.
            nominal_path=self.paths(self.nominal[None],current)[0]
            lifted=(nominal_path[:-1,2]>.78)|(nominal_path[1:,2]>.78)
            noise[:,lifted]=0.
            near=float(np.linalg.norm(pose.xy-self.goal.xy))<.035
            fine_noise=.0015 if self.control.name=='legacy' else self.fine_step*.35
            amplitude=(fine_noise if self.fine else .004 if near else .012)*(1.-.5*iteration/max(1,self.iterations-1))
            candidates=self.nominal[None]+noise*amplitude
            candidates[0]=self.nominal
            candidates[1]=0.
            available=min(len(routes),max(2,self.samples//2))
            if self.control.name in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
                available=min(available,max(2,self.samples-3-len(servos)-len(torques)-len(priors)))
            for j in range(available):
                route=routes[(j+iteration*3)%len(routes)]
                candidates[2+j]=np.diff(route,axis=0)
            if best is not None:
                candidates[-1]=best[2]
            if self.multimodal:
                for slot,route in enumerate(arcs,start=self.samples-len(arcs)-1):
                    candidates[slot]=np.diff(route,axis=0)
                if len(self.modes)>1:
                    candidates[-1]=self.modes[1]+noise[-1]*amplitude*.5
            if priors:
                from pointworld_robotwin_v2.modes import fuse_control
                end=self.samples-len(arcs)-int(self.multimodal)
                if self.control.name in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):end=self.samples-1-len(servos)-len(torques)
                for slot,(path,anchor,sigma) in enumerate(priors,start=end-len(priors)):
                    candidates[slot]=fuse_control(path,anchor,sigma,noise[slot],amplitude)
            probe_slots=[]
            if probes:
                end=self.samples-len(priors)-len(arcs)-int(self.multimodal)
                for slot,path in zip(range(max(2,end-len(probes)),end),probes):
                    candidates[slot]=np.diff(path,axis=0)
                    probe_slots.append(slot)
            if prefix is not None:
                keep=2 if self.multimodal or priors else len(candidates)
                candidates[:keep,:len(prefix)]=prefix[None]
            servo_slots=[]
            if servos:
                # Reserve hold, nominal, geometric routes and the previous best.
                end=self.samples-1
                if self.control.name in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):end-=len(torques)
                for slot,path in zip(range(max(2,end-len(servos)),end),servos):
                    candidates[slot]=np.diff(path,axis=0);servo_slots.append(slot)
            torque_slots=[]
            if torques:
                end=self.samples-1
                for slot,entry in zip(range(end-len(torques),end),torques):
                    candidates[slot]=np.diff(entry['path'],axis=0);torque_slots.append(slot)
            jog_slots=[]
            if jogs:
                # Replace at most four analytical slots, preserving learned
                # priors and total24 candidates. All strokes still need scoring.
                end=self.samples-1-len(torques)
                for slot,path in zip(range(end-len(jogs),end),jogs):
                    candidates[slot]=np.diff(path,axis=0);jog_slots.append(slot)
                    if slot in servo_slots:servo_slots.remove(slot)
            norms=np.linalg.norm(candidates,axis=-1,keepdims=True)
            if self.control.name not in ('adaptive-v4','adaptive-v5','adaptive-v6'):
                candidates*=np.minimum(1.,self.max_delta/np.maximum(norms,1e-9))
            paths=self.paths(candidates,current)
            if self.control.name in ('adaptive-v4','adaptive-v5','adaptive-v6'):
                paths=self.legal_paths(paths,pose)
                candidates=np.diff(paths,axis=1)
            elif self.fine:
                # Limiting one segment shifts all later cumulative waypoints.
                # Recheck the resulting geometry until newly shifted contact
                # segments also obey the new contract. Legacy stays identical.
                passes=1 if self.control.name=='legacy' else self.horizon+1
                for _ in range(passes):
                    low=np.minimum(paths[:,:-1,2],paths[:,1:,2])<.775
                    contact=np.minimum(self.distance(pose.local(paths[:,:-1,:2])),
                                       self.distance(pose.local(paths[:,1:,:2])))<.025
                    limit=np.where(low&contact,self.fine_step,self.max_delta)
                    norms=np.linalg.norm(candidates,axis=-1)
                    if self.control.name!='legacy' and not (norms>limit+1e-8).any():break
                    candidates*=np.minimum(1.,limit/np.maximum(norms,1e-9))[:,:,None]
                    paths=self.paths(candidates,current)
            candidates=np.diff(paths,axis=1)
            reach=self.feasibility(paths)
            blocked_landing=landing_collision(paths,pose,self.distance)
            reach[blocked_landing]=1000.
            feasible=reach<500.
            predicted=np.repeat(observed[None,None],len(paths),axis=0)
            predicted=np.repeat(predicted,self.horizon+1,axis=1)
            model_needed=feasible.copy()
            if self.contact_culling is not None:
                model_needed &= self.contact_culling(paths,current,observed,pose)
            exact_poses=None
            if model_needed.any():
                predicted[model_needed]=self.dynamics.predict(paths[model_needed],current)
                if self.control.name in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6') and getattr(self.dynamics,'exact_pose_scores',False):
                    exact_poses=np.zeros((len(paths),self.horizon+1,3),dtype=np.float64)
                    exact_poses[model_needed]=self.dynamics.oracle_pose_rollouts
            costs,records=self.costs(predicted,paths,candidates,observed,pose,reach,pose_rollouts=exact_poses)
            if self.control.name!='legacy':
                for index,record in enumerate(records):record['servo_candidate']=index in servo_slots
            if self.control.name in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
                for index,record in enumerate(records):record['torque_candidate']=index in torque_slots
            if self.control.name in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
                for index,record in enumerate(records):record['stalled_contact_candidate']=index in jog_slots
            if self.precision_probes:
                for index,record in enumerate(records):
                    record['precision_probe_candidate']=index in probe_slots
            weights,scale=importance_weights(costs)
            if self.record_candidates and iteration==0:
                self.candidate_bank=paths[feasible].copy()
                self.candidate_scores=costs[feasible].copy()
                self.candidate_weights=weights[feasible].copy()
            winner=int(np.argmin(costs))
            if best is None or costs[winner]<best[0]:
                best=(float(costs[winner]),paths[winner].copy(),candidates[winner].copy(),predicted[winner].copy(),records[winner])
            if self.multimodal:
                labels,self.modes=elite_modes(paths,costs,candidates)
                group=weights*(labels==labels[winner])
                update=np.einsum('k,ktd->td',group/group.sum(),candidates)
            else:
                update=np.einsum('k,ktd->td',weights,candidates)
            self.nominal=.15*self.nominal+.85*update
            trace.append(dict(iteration=iteration,min_cost=float(costs.min()),cost_std=scale,
                              effective_samples=float(1/np.sum(weights**2)),feasible_candidates=int(feasible.sum()),
                              zero_action_cost=float(costs[1]),winner=records[winner]))
            trace[-1]['blocked_landings']=int(blocked_landing.sum())
            trace[-1]['world_model_candidates']=int(model_needed.sum())
            trace[-1]['skipped_clear_candidates']=int((feasible&~model_needed).sum())
            if self.precision_probes:
                trace[-1]['precision_probe_candidates']=len(probes)
                trace[-1]['precision_probe_selected']=winner in probe_slots
            if self.control.name!='legacy':
                trace[-1].update(servo_candidates=len(servos),servo_selected=winner in servo_slots,
                                 fine_step_limit_m=self.fine_step)
            if self.control.name in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
                trace[-1].update(torque_candidates=len(torques),torque_selected=winner in torque_slots,
                                 execution_commands=self.execution_commands,
                                 torque_moments=[x['moment'] for x in torques])
            if self.control.name in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
                trace[-1].update(stalled_contact_candidates=len(jogs),stalled_contact_selected=winner in jog_slots,
                                 stagnation_observations=self.stagnant,exact_physics_pose_scores=exact_poses is not None)
            if self.multimodal or priors:
                trace[-1].update(mode_count=len(self.modes),arc_candidates=len(arcs),prior_candidates=len(priors))
        # Use a trajectory that the learned model actually scored, avoiding the
        # untested average of different contact modes (e.g. left/right routes).
        self.nominal=best[2]
        if self.multimodal or priors:
            self.approach=None
        if not committed or self.multimodal or priors:
            high=np.flatnonzero(best[1][:,2]>.785)
            if len(high):
                lower=np.flatnonzero((np.arange(len(best[1]))>high[0])&(best[1][:,2]<.762))
                if len(lower):
                    self.approach=best[1][1:lower[0]+1].copy()
                    self.approach_pose=pose.xy.copy()
                    self.approach_yaw=pose.yaw
        self.calls+=1
        return best[1],best[3],dict(planning_seconds=time.monotonic()-started,refinements=trace,
                                  selected_is_hold=bool(np.all(np.linalg.norm(best[2],axis=-1)<1e-8)),
                                  selected_first_4_motion_m=float(np.linalg.norm(best[2][:4],axis=-1).sum()),
                                  selected_first_6_motion_m=float(np.linalg.norm(best[2][:6],axis=-1).sum()),
                                  selected_cost=best[0],selected=best[4],observed_pose=pose.json(),
                                  contact_mode='committed_approach' if committed else 'search',
                                  precision_phase=self.fine,
                                  execution_commands=self.execution_commands,
                                  observed_coverage=observed_coverage,
                                  rotation_phase=self.rotation_phase,
                                  control_profile=self.control.name,
                                  remaining_approach_steps=0 if self.approach is None else len(self.approach))

    def advance(self,executed):
        self.nominal=np.concatenate([self.nominal[executed:],np.zeros((executed,3))],axis=0)
        self.modes=[np.concatenate([mode[executed:],np.zeros((executed,3))],axis=0) for mode in self.modes]
        if self.approach is not None:
            self.approach=self.approach[executed:]
