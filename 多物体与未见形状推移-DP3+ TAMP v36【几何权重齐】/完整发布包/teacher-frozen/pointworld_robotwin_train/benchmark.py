"""Paired RGB-D closed-loop runs for pretrained and adapted PointWorld."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.collect import configure_task, scene_sample, transform_points, vertices_mesh
from pointworld_robotwin_train.finetune import load_delta
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_train.shapes import SHAPES
from pointworld_robotwin_v2.dynamics import Dynamics
from pointworld_robotwin_v2.geometry import Pose
from pointworld_robotwin_v2.mppi import MPPI


class ObservedContactDynamics(Dynamics):
    def motion_contact(self,world,p0,p1,tip):
        samples = torch.stack([p0,(p0+p1)/2,p1],dim=1)
        hand = self.robot_world[None,None]+samples[:,:,None]-tip
        differences = hand[:,:,:,None]-world[:,None,None]
        # Track proximity to the actual visible surface in 3D. The point sample
        # spacing is 9 mm and includes multiple views of each side.
        return differences.square().sum(-1).amin((1,2,3)) < .010**2


def rgbd_scene(cameras,gripper,rng,actor_ids=None):
    classified = []
    tree = cKDTree(gripper)
    all_top = []
    for rgb,depth,k,e,instances in cameras:
        v,u = np.indices(depth.shape)
        rays = np.stack([(u-k[0,2])/k[0,0],(v-k[1,2])/k[1,1],np.ones_like(u)],-1)
        world = transform_points(rays*depth[...,None],np.linalg.inv(np.vstack([e,[0,0,0,1]])))
        valid = (depth>.1)&(world[:,:,2]>.746)&(world[:,:,2]<.775)&(np.abs(world[:,:,0])<.3)&(world[:,:,1]>.3*-1)&(world[:,:,1]<.23)
        selected = np.flatnonzero(valid)
        separation = tree.query(world.reshape(-1,3)[selected])[0]
        mask = np.zeros(depth.size,dtype=np.uint8)
        mask[selected[separation>.012]] = 1
        mask = mask.reshape(depth.shape)
        if actor_ids is not None:
            mask = np.select([instances==actor for actor in actor_ids],np.arange(1,len(actor_ids)+1),0)
        top = (mask==1)&(world[:,:,2]>.768)&(world[:,:,2]<.774)
        all_top.append(world[top])
        classified.append((rgb,depth,k,e,mask))
    top = np.concatenate(all_top)
    if len(top)<60:
        raise ValueError(f'Insufficient RGB-D tabletop object surface ({len(top)} pixels)')
    _,indices = np.unique(np.round(top[:,:2]/.002).astype(int),axis=0,return_index=True)
    ids = [1] if actor_ids is None else list(range(1,len(actor_ids)+1))
    points,colors,normals,labels = scene_sample(classified,ids,rng,1400 if actor_ids is None else 2400)
    return dict(points=points,colors=colors.astype(np.float32)/255,normals=normals,object_mask=labels==0,
                bystanders=[points[labels==i] for i in range(1,len(ids))],
                top_points=top[indices],cameras=[dict(rgb=rgb,depth=depth,intrinsic=k,
                extrinsic=np.vstack([e,[0,0,0,1]])) for rgb,depth,k,e,_ in cameras])


def score(env,geometry,goal):
    transform = env.poses()[0]
    actual = Pose(transform[:2,3],float(np.arctan2(transform[1,0],transform[0,0])))
    overlap = float((geometry.contains(actual.local(goal.world(geometry.samples)))).mean())
    return dict(coverage=overlap,success=(overlap>=.90 and abs(float(transform[2,3])-.755)<.01),
                position_mm=float(np.linalg.norm(actual.xy-goal.xy)*1000),actual=actual.json())


def run_trial(factory,args,model,gripper,shape,seed):
    rng = np.random.default_rng(seed)
    geometry = Geometry(shape)
    start_xy = np.array([rng.uniform(-.045,.045),rng.uniform(-.10,-.075)])
    start_yaw = float(rng.uniform(-.30,.30))
    goal = Pose(np.array([start_xy[0]+rng.uniform(-.035,.035),rng.uniform(.058,.09)]),
                float(start_yaw+rng.uniform(-.35,.35)))
    env = factory()
    env.layout,env.rng,env.views = [(shape,start_xy,start_yaw)],rng,args.views
    if args.clutter:
        from pointworld_robotwin_train.scale_collect import create_layout
        for _ in range(20):
            try:
                env.layout,env.target_layout,_,goal = create_layout(rng,shape,seed%3,args.scene_shapes,near_goal=False)
                break
            except ValueError:
                continue
        else:
            raise RuntimeError('Could not place 2–4 bystanders')
        env.has_targets=True
    trial_folder = args.output/f'{shape}-{seed}'
    trial_folder.mkdir(exist_ok=True)
    row = dict(shape=shape,seed=seed,status='time_limit',success=False,steps=0,commands=0)
    try:
        env.setup(args.robotwin,seed)
        if args.oracle:
            model.env = env
        actor_ids = [actor.per_scene_id for actor in env.actors] if args.clutter else None
        base = env.articulation.get_root_pose().to_transformation_matrix()
        robot,normals = gripper.world_points(env.articulation)
        scene = rgbd_scene(env.capture_clip(args.clutter),robot,rng,actor_ids)
        left = np.median(scene['top_points'][:,0])
        front = scene['top_points'][:,1].min()-.055
        env.position_pusher([left,front])
        if args.clutter:
            from pointworld_robotwin_train.contact_skip import contact_possible
            initial_bystanders=env.poses()[1:,:3,3].copy()
            row.update(bystanders=len(initial_bystanders),max_bystander_motion_mm=0.,clean_success=False)

            def feasibility(paths):
                reach=env.path_costs(paths)
                for cloud in scene['bystanders']:
                    reach+=.5*contact_possible(paths,robot,paths[0,0],cloud,margin=.004)
                return reach
        else:
            feasibility=env.path_costs
        ranker = None
        if args.warmstart:
            from pointworld_robotwin_train.warmstart import ProposalRanker
            ranker = ProposalRanker(args.warmstart,geometry)
        if getattr(args,'subgoal',None):
            from pointworld_robotwin_train.subgoal import SubgoalRanker
            ranker = SubgoalRanker(args.subgoal,geometry)
        guidance = None
        if getattr(args,'surface_policy',None):
            from pointworld_robotwin_train.affordance import PolicyGuidance
            guidance = PolicyGuidance(args.surface_policy,geometry,gaussian=args.pog)
            if not args.pog:
                ranker = guidance.proposals
        if args.shared_policy:
            from pointworld_robotwin_train.shared_guidance import SharedGuidance
            guidance = SharedGuidance(args.shared_policy,geometry,model,args.delta,sticky=args.sticky,
                                      value_scale=args.value_scale,uncertainty=args.value_uncertainty,
                                      goal_anchor=args.value_anchor_goal)
        record_branches = getattr(args,'collect_branches',False)
        record_candidates = record_branches or bool(args.online_output)
        planner = MPPI(model,goal,seed,feasibility,samples=args.samples,iterations=args.iterations,horizon=20,
                       contact_weight=(args.task_contact_weight if args.task_contact_weight is not None else
                                       0. if args.control_profile in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6') or args.oracle and args.control_profile!='legacy' else .65),
                       precision=True,geometry=geometry,proposal_ranker=ranker,record_candidates=record_candidates,
                       contact_culling=guidance.contact_culling if guidance and not args.pog else None,
                       terminal_value=guidance.terminal_value if guidance else None,
                       multimodal=args.multimodal,gaussian_prior=guidance.gaussian_routes if args.pog else None,
                       control_profile=args.control_profile)
        if args.control_profile!='legacy' and not args.oracle and planner.contact_culling is None:
            from pointworld_robotwin_train.contact_skip import contact_possible
            planner.contact_culling=lambda paths,tip,observed,pose: contact_possible(paths,robot,tip,observed)
        planner.precision_probes=args.precision_probes
        transfer = None
        if getattr(args,'mplib_transfer',False):
            from pointworld_robotwin_train.transfers import LiftTransfer
            transfer = LiftTransfer(env,args.robotwin)
        row['transfer_successes'] = row['transfer_fallbacks'] = 0
        online = None
        if args.online_output:
            from pointworld_robotwin_train.online_replay import OnlineReplay
            online = OnlineReplay(args.online_output,seed,geometry,goal,guidance.encoder_delta_sha)
        pose = None
        with (trial_folder/'steps.jsonl').open('w') as log:
            for step in range(1,args.replans+1):
                started = time.monotonic()
                robot,normals = gripper.world_points(env.articulation)
                scene = rgbd_scene(env.capture_clip(args.clutter),robot,rng,actor_ids)
                pose = geometry.fit(scene['top_points'],pose)
                scene['pose'] = pose
                model.observe(scene,robot,normals,base)
                tip = env.tip_position()
                if ranker is not None and hasattr(ranker,'set_observation'):
                    ranker.set_observation(scene['points'][scene['object_mask']])
                if guidance is not None:
                    mask = scene['object_mask']
                    guidance.observe(np.column_stack([scene['points'][mask],scene['normals'][mask]]),robot,pose)
                if online is not None:
                    online.observation(model,scene,tip,env,guidance)
                path,_,info = planner.plan(tip,scene['points'][scene['object_mask']],pose)
                if args.shared_policy:
                    guidance.selected(path,pose,info)
                if args.oracle:
                    info.update(physics_branches=model.calls, physics_truncated=model.truncated,
                                physics_restore_error=model.restore_error)
                if record_branches and (step%3==1 or info['precision_phase']):
                    from pointworld_robotwin_train.counterfactual import branches
                    prefix = np.concatenate([path[None],planner.candidate_bank],axis=0)
                    _,unique = np.unique(np.round(prefix[:,:11],4),axis=0,return_index=True)
                    prefix = prefix[np.sort(unique)[:8]]
                    folder = args.output/'branches'
                    folder.mkdir(exist_ok=True)
                    try:
                        bank = branches(env,gripper,geometry,prefix,goal,folder/f'bank-{seed}-{step:02d}.npz',seed,
                                        args.branch_split,'on_policy_mppi',np.random.default_rng(seed*100+step))
                        print('BANK',json.dumps(bank),flush=True)
                    except ValueError as error:
                        print('BANK_SKIPPED',str(error),flush=True)
                # Observe after the explicitly recorded execution budget.
                limit = args.fine_execute if info['precision_phase'] else args.execute
                if args.control_profile!='legacy':limit=info['execution_commands']
                if args.multimodal:
                    distance = np.linalg.norm(pose.xy-goal.xy)
                    yaw_error = abs(planner.angle_difference(pose.yaw-goal.yaw))
                    limit = args.execute if distance>.05 or yaw_error>np.deg2rad(25) else (2 if distance<.03 else 4)
                if info['remaining_approach_steps'] and args.control_profile=='legacy':
                    limit = min(limit,info['remaining_approach_steps'])
                if online is not None:
                    info['online_siblings'] = online.counterfactuals(env,planner,path,limit,info['selected_cost'])
                executed = 0
                transfer_seconds = 0.
                while executed<limit:
                    index = executed+1
                    end = index
                    if transfer is not None and env.tip_position()[2]>.797 and path[index,2]>.799:
                        while end<limit and path[end+1,2]>.799:
                            end += 1
                        if np.linalg.norm(path[end,:2]-env.tip_position()[:2])>.012:
                            succeeded = transfer.run(path[end],scene['points'][scene['object_mask']])
                            transfer_seconds += transfer.last_seconds
                            if succeeded:
                                executed = end
                                row['transfer_successes'] += 1
                                continue
                            row['transfer_fallbacks'] += 1
                    tracked = env.move_tip(path[index],.1)
                    if online is not None:
                        online.waypoint(env)
                    if args.clutter:
                        drift=1000*np.linalg.norm(env.poses()[1:,:3,3]-initial_bystanders,axis=1).max()
                        row['max_bystander_motion_mm']=max(row['max_bystander_motion_mm'],float(drift))
                    if not tracked:
                        break
                    executed+=1
                env.settle()
                if online is not None:
                    online.executed(executed,env)
                planner.advance(executed)
                metrics = score(env,geometry,goal)
                row.update(metrics,steps=step,commands=row['commands']+executed)
                if args.clutter:
                    drift=1000*np.linalg.norm(env.poses()[1:,:3,3]-initial_bystanders,axis=1).max()
                    row['max_bystander_motion_mm']=max(row['max_bystander_motion_mm'],float(drift))
                    row['clean_success']=row['success'] and row['max_bystander_motion_mm']<=5.
                log.write(json.dumps(dict(step=step,metrics=metrics,plan=info,executed=executed,transfer_seconds=transfer_seconds,
                                          wall_s=time.monotonic()-started))+'\n')
                log.flush()
                print('PLAN',shape,seed,step,round(metrics['coverage'],3),round(metrics['position_mm'],1),flush=True)
                if row['success'] or executed==0:
                    row['status'] = 'success' if row['success'] else 'tracking_failure'
                    break
        if online is not None:
            robot,normals = gripper.world_points(env.articulation)
            scene = rgbd_scene(env.capture_clip(args.clutter),robot,rng,actor_ids)
            pose = geometry.fit(scene['top_points'],pose)
            scene['pose'] = pose
            model.observe(scene,robot,normals,base)
            mask = scene['object_mask']
            guidance.observe(np.column_stack([scene['points'][mask],scene['normals'][mask]]),robot,pose)
            online.observation(model,scene,env.tip_position(),env,guidance)
            online.save(row)
    except (ValueError, RuntimeError) as error:
        row.update(status='error',error=str(error))
    finally:
        env.close()
    return row


def main():
    root = Path.home()/'pointworld-robotwin'
    if '--shape-spectrum' in sys.argv:
        from pointworld_robotwin_train.shape_spectrum import register_shapes
        register_shapes()
    parser = argparse.ArgumentParser()
    parser.add_argument('--shape-spectrum',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=root/'checkpoints/large-droid+behavior/model-best.pt')
    parser.add_argument('--delta',type=Path)
    parser.add_argument('--oracle',action='store_true')
    parser.add_argument('--multimodal',action='store_true')
    parser.add_argument('--precision-probes',action='store_true')
    parser.add_argument('--control-profile',choices=['legacy','expanded-v1','adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'],default='legacy')
    parser.add_argument('--model-batch-size',type=int,default=4)
    parser.add_argument('--task-contact-weight',type=float)
    parser.add_argument('--pog',action='store_true')
    parser.add_argument('--clutter',action='store_true')
    parser.add_argument('--shapes',nargs='+',choices=sorted(SHAPES),default=['T','L','hexagon'])
    parser.add_argument('--replans',type=int,default=24)
    parser.add_argument('--views',type=int,default=2)
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--iterations',type=int,default=2)
    parser.add_argument('--warmstart',type=Path)
    parser.add_argument('--subgoal',type=Path)
    parser.add_argument('--surface-policy',type=Path)
    parser.add_argument('--shared-policy',type=Path)
    parser.add_argument('--sticky',action='store_true')
    parser.add_argument('--value-scale',type=float,default=.75)
    parser.add_argument('--value-uncertainty',type=float,default=.5)
    parser.add_argument('--value-anchor-goal',action='store_true')
    parser.add_argument('--mplib-transfer',action='store_true')
    parser.add_argument('--execute',type=int,choices=range(1,9),default=4)
    parser.add_argument('--fine-execute',type=int,choices=range(1,7),default=2)
    parser.add_argument('--seed',type=int,default=29190)
    parser.add_argument('--episodes-per-shape',type=int,default=1)
    parser.add_argument('--collect-branches',action='store_true')
    parser.add_argument('--online-output',type=Path)
    parser.add_argument('--max-new-episodes',type=int,default=0)
    parser.add_argument('--branch-split',choices=['train','validation','test'],default='train')
    args = parser.parse_args()
    if args.control_profile!='legacy' and (args.samples!=24 or args.iterations!=2 or args.execute!=6 or args.fine_execute!=6):
        parser.error('Expanded contracts require samples24 iterations2 execute6 fine-execute6 maxima')
    if args.control_profile=='expanded-v1' and (args.precision_probes or args.multimodal or args.shared_policy or args.surface_policy):
        parser.error('Phase1 expanded-v1 validates control without learned proposal heads or old probes')
    if args.control_profile in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6') and (args.precision_probes or args.multimodal or args.surface_policy):
        parser.error('adaptive-v2 accepts fixed4A or fixed4A+shared-v1 only; old probes/multimodal are disabled')
    if not 1<=args.model_batch_size<=32 or args.task_contact_weight is not None and args.task_contact_weight<0:
        parser.error('model-batch-size must be1..32 and task-contact-weight nonnegative')
    if args.precision_probes and (args.oracle or args.multimodal or args.samples<8 or args.fine_execute<4):
        parser.error('--precision-probes requires neural dynamics, >=8 samples, fine-execute>=4 and no multimodal flag')
    if not 0<=args.max_new_episodes<=128:
        parser.error('--max-new-episodes must be between 0 and 128')
    if args.pog and (not (args.surface_policy or args.shared_policy) or args.samples<8):
        parser.error('--pog requires a Gaussian surface policy and at least eight samples')
    if args.shared_policy and (not args.delta or not args.pog):
        parser.error('--shared-policy requires the matching --delta and --pog')
    if args.sticky and not args.shared_policy:
        parser.error('--sticky requires --shared-policy')
    if args.value_anchor_goal and not args.shared_policy:
        parser.error('--value-anchor-goal requires --shared-policy')
    if args.online_output and (not args.shared_policy or args.mplib_transfer):
        parser.error('--online-output requires shared-policy waypoint execution')
    if args.value_scale<0 or args.value_uncertainty<0:
        parser.error('Value cost and uncertainty weights must be nonnegative')
    if args.oracle and (args.delta or args.surface_policy or args.shared_policy or args.multimodal or args.clutter):
        parser.error('Oracle comparison uses the unchanged MPPI baseline')
    if args.warmstart and args.shapes!=['T']:
        parser.error('The contact ranker was trained on T trajectories only')
    if sum(option is not None for option in [args.warmstart,args.subgoal,args.surface_policy,args.shared_policy])>1:
        parser.error('Choose one proposal network')
    torch.manual_seed(args.seed)
    args.robotwin = Path.home()/'RoboTwin'
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    settings_path = args.output/'benchmark-settings.json'
    settings = {name:str(value) if isinstance(value,Path) else value for name,value in vars(args).items()}
    if args.control_profile in ('adaptive-v2','adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
        from pointworld_robotwin_v2.control_contract import contract
        settings['resolved_control_contract']=contract(args.control_profile).json()
    if settings_path.is_file():
        saved = dict(oracle=False,multimodal=False,pog=False,clutter=False,shared_policy=None,
                     sticky=False,value_scale=.75,value_uncertainty=.5,value_anchor_goal=False,
                     online_output=None,max_new_episodes=0,precision_probes=False,control_profile='legacy',
                     model_batch_size=4,task_contact_weight=None)
        saved.update(json.loads(settings_path.read_text()))
        if saved!=settings:
            parser.error('Output contains trials from different settings')
    settings_path.write_text(json.dumps(settings,indent=2))
    sys.path.insert(0,str(args.robotwin)); os.chdir(args.robotwin)
    meshes = args.output/'meshes'; meshes.mkdir(exist_ok=True)
    for shape in args.shapes:
        for index,part in enumerate(SHAPES[shape]):
            vertices_mesh(part,meshes/f'{shape}-{index}.obj')
    if args.clutter:
        from pointworld_robotwin_train.scale_collect import setup_meshes, task_factory
        from pointworld_robotwin_train.shape_spectrum import register_shapes
        args.scene_shapes=register_shapes()
        shapes=sorted(set(args.scene_shapes+args.shapes))
        setup_meshes(args.robotwin,meshes,shapes)
        factory=task_factory(args.robotwin,meshes,shapes)
    else:
        factory = configure_task(meshes)
    if args.oracle:
        from pointworld_robotwin_train.oracle import PhysicsOracle
        model = PhysicsOracle(settle_after=(6,20) if args.control_profile!='legacy' else (),
                              exact_pose_scores=args.control_profile in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'))
    else:
        model = ObservedContactDynamics(root/'PointWorld-runtime',args.checkpoint,args.output,args.model_batch_size)
    if args.delta:
        load_delta(model,args.delta)
    gripper = GripperSurface(args.robotwin/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
    rows = []
    def publish():
        report = dict(rows=rows,oracle=args.oracle,checkpoint=str(args.checkpoint),delta=str(args.delta) if args.delta else None,
                      max_replans=args.replans,views=args.views,samples=args.samples,iterations=args.iterations,
                      execute=args.execute,fine_execute=args.fine_execute,
                      subgoal=str(args.subgoal) if args.subgoal else None,mplib_transfer=args.mplib_transfer,
                      surface_policy=str(args.surface_policy) if args.surface_policy else None,
                      shared_policy=str(args.shared_policy) if args.shared_policy else None,sticky=args.sticky,
                      value_scale=args.value_scale,value_uncertainty=args.value_uncertainty,
                      value_anchor_goal=args.value_anchor_goal,
                      multimodal=args.multimodal,pog=args.pog,clutter=args.clutter,
                      precision_probes=args.precision_probes,
                      control_profile=args.control_profile,
                      resolved_control_contract=settings.get('resolved_control_contract'),
                      model_batch_size=args.model_batch_size,task_contact_weight=args.task_contact_weight,
                      warmstart=str(args.warmstart) if args.warmstart else None,successes=sum(r['success'] for r in rows),
                      success_by_20=sum(r['success'] and r['steps']<=20 for r in rows),
                      protocol='known goal pose and CAD outline, RGB-D pose registration and robot state; simulator object pose only scores')
        temporary = args.output/'summary.tmp'
        temporary.write_text(json.dumps(report,indent=2)); temporary.replace(args.output/'summary.json')

    trials = [(shape,args.seed+i*args.episodes_per_shape+j) for i,shape in enumerate(args.shapes)
              for j in range(args.episodes_per_shape)]
    completed_new = 0
    for shape,seed in trials:
        saved = args.output/f'{shape}-{seed}'/'trial.json'
        if saved.is_file():
            rows.append(json.loads(saved.read_text()))
            continue
        if args.max_new_episodes and completed_new>=args.max_new_episodes:
            print('RECYCLE_BENCHMARK',completed_new,flush=True)
            raise SystemExit(75)
        torch.manual_seed(seed)
        row = run_trial(factory,args,model,gripper,shape,seed)
        temporary = saved.with_suffix('.tmp')
        temporary.write_text(json.dumps(row,indent=2))
        temporary.replace(saved)
        rows.append(row)
        completed_new += 1
        publish()
        print('TRIAL',json.dumps(row),flush=True)
    publish()


if __name__=='__main__':
    main()
