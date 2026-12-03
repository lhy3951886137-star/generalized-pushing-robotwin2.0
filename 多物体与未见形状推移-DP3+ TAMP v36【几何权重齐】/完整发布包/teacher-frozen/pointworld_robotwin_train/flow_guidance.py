"""Sample learned six-command paths; PointWorld evaluates them as candidates.

Only current RGB-D surface points, the live tip and known target geometry enter
the policy. No teacher state or hypothetical future point cloud enters it.
"""
import hashlib
import numpy as np
import torch
from pointworld_robotwin_train.pointcloud_flow import FlowConfig, PointCloudFlow, legal_action_paths
from pointworld_robotwin_train.point_goal_cost import PointGoalCosts,prefer_policy_candidates


FROZEN_4A_SHA256 = '9fe7b0e1a2eaca1408934afe8f8a6c46d98f0b874cc5c337715640e5fe7c2ba3'


class FlowRanker:
    def __init__(self, checkpoint, geometry, dynamics, delta, seed, mode='ranked'):
        if mode not in ('direct','ranked'):
            raise ValueError('Flow comparison mode must be direct or ranked')
        self.mode = mode
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        receipt = checkpoint.parent/'state'
        complete = receipt.exists() and receipt.read_text().strip() == 'trained_requires_original20_closed_loop_evaluation'
        # Validation may select an early checkpoint after the full run finishes.
        if not complete or saved['step'] <= 0 or saved.get('recipe', {}).get('steps') != 20000 or not saved.get('manifest_sha256'):
            raise ValueError('Flow evaluation requires the completed pilot training checkpoint')
        digest = hashlib.sha256()
        with delta.open('rb') as stream:
            for block in iter(lambda: stream.read(1024**2), b''):
                digest.update(block)
        if digest.hexdigest() != FROZEN_4A_SHA256:
            raise ValueError('Candidate verifier differs from the frozen4A baseline')
        self.device = dynamics.device
        self.model = PointCloudFlow(FlowConfig(**saved['config'])).to(self.device).eval().requires_grad_(False)
        self.model.load_state_dict(saved['ema'])
        if self.model.config.integration_steps < 16:
            raise ValueError('Formal policy evaluation requires at least16 ODE steps')
        dynamics.model.requires_grad_(False)
        # Apply the same in-contact correction rule used by the aligned teacher.
        # The validated physical step/prefix limits are unchanged.
        from pointworld_robotwin_v2 import mppi as mppi_module
        from pointworld_robotwin_train.motion_checks import contact_landing_collision
        mppi_module.landing_collision = contact_landing_collision
        self.geometry = geometry
        self.expected_contract = saved['contract']
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed)+1930)
        self.rng = np.random.default_rng(int(seed)+1930)
        self.planner = None
        self.points = self.mask = None
        self.last_count = 0
        self.point_goal_cost = None
        self._cost_iteration = 0
        self._previous_policy_candidate = False
        self.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    def set_observation(self, xyz):
        xyz = np.asarray(xyz)
        count = min(len(xyz), 512)
        if count == 0:
            raise ValueError('Cannot sample a policy from an empty observed cloud')
        selected = self.rng.choice(len(xyz), count, replace=False)
        self.points = np.zeros((512, 3), np.float32)
        self.points[:count] = xyz[selected, :3]
        self.mask = np.arange(512) < count

    def attach(self, planner):
        self.planner=planner
        if planner.samples!=24 or planner.iterations!=2:
            raise ValueError('Flow evaluation requires the validated24x2 template')
        legal=planner.legal_paths
        def actual_prefix_paths(paths,pose):
            result=legal(paths,pose)
            n=planner.execution_commands
            # Only these3/6 commands execute before another observation. A
            # masked/unexecuted action-block remainder cannot veto this prefix.
            result[:,n+1:]=result[:,n:n+1]
            return result
        planner.legal_paths=actual_prefix_paths
        planner.costs=self.costs
        planner.plan=self.plan

    @torch.inference_mode()
    def plan(self, current, observed, pose):
        """Matched24x2 Flow samples; only selection differs between the arms."""
        import time
        from pointworld_robotwin_v2 import mppi as mppi_module
        from pointworld_robotwin_v2.geometry import rigid_fit
        from pointworld_robotwin_train.flow_selection import modal_medoid, diversity
        p=self.planner;started=time.monotonic()
        coverage=p.pose_cost(pose)[1]
        yaw=abs(p.angle_difference(pose.yaw-p.goal.yaw))
        p.fine=bool(p.precision and ((np.linalg.norm(pose.xy-p.goal.xy)<.04 and yaw<.4)
                    or (coverage>=p.control.servo_coverage and yaw<p.control.servo_yaw_radians)
                    or coverage>=p.control.short_prefix_coverage))
        p.fine_step=p.control.fine_limit(coverage)
        p.execution_commands=p.control.execution_commands(coverage,p.fine)
        p.approach=None
        if p.control.json()!=self.expected_contract:
            raise ValueError('Policy/control contract mismatch')
        if getattr(p.dynamics,'exact_pose_scores',False):
            raise ValueError('Flow student cannot use privileged physics dynamics')
        if hasattr(p.dynamics,'configure_prefix'):p.dynamics.configure_prefix(p.execution_commands,p.horizon)
        xy=p.goal.world(self.geometry.samples[np.linspace(0,len(self.geometry.samples)-1,256,dtype=int)])
        goal=np.column_stack([xy,np.full(256,.771)]).astype(np.float32)
        tensor=lambda x,dtype=torch.float32:torch.as_tensor(x,device=self.device,dtype=dtype)[None]
        paths_all=[];predictions=[];records=[];raw_all=[];cost_all=[]
        scorer=PointGoalCosts(p,p.goal.world(self.geometry.samples)) if self.mode=='ranked' else None
        for iteration in range(2):
            raw=self.model.sample(tensor(self.points),tensor(self.mask,torch.bool),tensor(goal),
                tensor(np.ones(256,bool),torch.bool),tensor(np.asarray(current,np.float32)),
                count=24,generator=self.generator)[0].cpu().numpy()
            paths=legal_action_paths(raw,current,p,pose)
            reach=np.asarray(p.feasibility(paths)).copy()
            reach[mppi_module.landing_collision(paths,pose,p.distance)]=1000.
            feasible=np.isfinite(reach)&(reach<500)
            predicted=np.repeat(np.asarray(observed)[None,None],24,0)
            predicted=np.repeat(predicted,p.horizon+1,1)
            if feasible.any():predicted[feasible]=p.dynamics.predict(paths[feasible],current)
            if scorer:
                costs,group=scorer(predicted,paths,np.diff(paths,axis=1),observed,pose,reach)
            else:
                costs=np.zeros(24);group=[{} for _ in range(24)]
            for i,record in enumerate(group):
                future=predicted[i,1:p.execution_commands+1]
                finite=bool(np.isfinite(future).all() and np.isfinite(paths[i]).all())
                height=max((float(np.abs(frame[:,2]-observed[:,2]).mean()) for frame in future),default=float('inf')) if finite else float('inf')
                rigidity=max((float(rigid_fit(observed,frame)[2]) for frame in future),default=float('inf')) if finite else float('inf')
                safe=bool(feasible[i] and finite and height<=.020 and rigidity<=.020)
                record.update(flow_policy_candidate=True,flow_policy_feasible=safe,reachable=bool(feasible[i]),
                    execution_prefix_z_drift_m=height,execution_prefix_rigidity_error_m=rigidity,
                    safety_only=self.mode=='direct',sample_round=iteration,sample_index=i)
                if not safe:costs[i]=np.inf
            paths_all.extend(paths);predictions.extend(predicted);records.extend(group);raw_all.extend(raw);cost_all.extend(costs)
        paths=np.asarray(paths_all);costs=np.asarray(cost_all)
        safe=np.array([r['flow_policy_feasible'] for r in records])
        fallback=not safe.any()
        if fallback:
            hold=np.broadcast_to(current,(1,p.horizon+1,3)).copy()
            if p.feasibility(hold)[0]>=500 or mppi_module.landing_collision(hold,pose,p.distance)[0]:
                raise RuntimeError('No safe Flow sample or reachable hold')
            path=hold[0];prediction=np.repeat(observed[None],p.horizon+1,0)
            selected=dict(safety_fallback_hold=True,safety_only=self.mode=='direct');value=0.
        else:
            winner=(modal_medoid(paths[:,1:p.execution_commands+1],safe,.006 if p.fine else .012)
                    if self.mode=='direct' else int(np.argmin(costs)))
            path=paths[winner];prediction=predictions[winner];selected=records[winner]
            value=0. if self.mode=='direct' else float(costs[winner])
        p.calls+=1;p.nominal=np.diff(path,axis=0);self.last_count=48
        motion=np.linalg.norm(p.nominal,axis=-1)
        self.last_diagnostics=dict(raw=diversity(np.asarray(raw_all)),
            legalized_prefix=diversity(paths[:,1:p.execution_commands+1]),safe_samples=int(safe.sum()),
            ode_steps=self.model.config.integration_steps,selection=self.mode,
            world_model_goal_sorting=self.mode=='ranked',safety_fallback_hold=fallback)
        return path,prediction,dict(planning_seconds=time.monotonic()-started,refinements=[],selected=selected,
            selected_cost=value,selected_is_hold=bool((motion<1e-8).all()),
            selected_first_4_motion_m=float(motion[:4].sum()),selected_first_6_motion_m=float(motion[:6].sum()),
            precision_phase=p.fine,execution_commands=p.execution_commands,observed_coverage=coverage,
            observed_pose=pose.json(),control_profile=p.control.name,remaining_approach_steps=0,
            contact_mode='flow_'+self.mode,flow_diagnostics=self.last_diagnostics)

    @torch.inference_mode()
    def __call__(self, routes, current, pose, goal):
        if self.planner.control.json() != self.expected_contract:
            raise ValueError('Learned policy and execution controller contracts differ')
        xy = goal.world(self.geometry.samples[np.linspace(0, len(self.geometry.samples)-1, 256, dtype=int)])
        goal_cloud = np.column_stack([xy, np.full(256, .771)]).astype(np.float32)
        tensor = lambda value, dtype=torch.float32: torch.as_tensor(value, device=self.device, dtype=dtype)[None]
        targets = self.model.sample(tensor(self.points), tensor(self.mask, torch.bool), tensor(goal_cloud),
                                    tensor(np.ones(256, bool), torch.bool), tensor(np.asarray(current, np.float32)),
                                    count=12, generator=self.generator)[0].cpu().numpy()
        paths = legal_action_paths(targets, current, self.planner, pose)
        self.point_goal_cost = PointGoalCosts(self.planner, goal.world(self.geometry.samples))
        self._cost_iteration=0
        self._previous_policy_candidate=False
        self.last_count = len(paths)
        return list(paths)+routes

    def costs(self, *args, **kwargs):
        if self.point_goal_cost is None:
            raise RuntimeError('Current goal cloud has not been observed by policy')
        values,records=self.point_goal_cost(*args, **kwargs)
        values,records,used=prefer_policy_candidates(values,records,self._cost_iteration,self._previous_policy_candidate)
        self._cost_iteration+=1
        self._previous_policy_candidate=used
        return values,records
