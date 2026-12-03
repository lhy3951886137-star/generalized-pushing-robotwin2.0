"""Episode-disjoint temporal targets and same-origin physical branch preferences."""
from functools import lru_cache
import hashlib

import numpy as np
import torch

from pointworld_robotwin_train.affordance import local_features
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose, rotation, wrap


GAMMA = .98


def validation_episode(seed):
    return int(hashlib.sha256(str(seed).encode()).hexdigest()[:8],16)%20==0


@lru_cache(maxsize=64)
def geometry(shape):
    return Geometry(shape)


def pose(matrix):
    return Pose(matrix[:2,3],float(np.arctan2(matrix[1,0],matrix[0,0])))


def quality(matrix,goal,shape):
    geom = geometry(shape)
    current = pose(matrix)
    coverage = float(geom.contains(current.local(goal.world(geom.samples))).mean())
    distance = float(np.linalg.norm(current.xy-goal.xy))
    angle = abs(float(wrap((current.yaw-goal.yaw)*geom.symmetry)))/geom.symmetry
    return coverage,5.*distance+.28*angle


def cost(before,after,goal,shape,unsafe=False):
    _,old_error = quality(before,goal,shape)
    coverage,error = quality(after,goal,shape)
    success = coverage>=.9 and abs(float(after[2,3])-.755)<.01 and not unsafe
    return .04+.4*(1-coverage)+(error-old_error)-.8*success+2.*unsafe


@lru_cache(maxsize=64)
def episode(file):
    data = torch.load(file,map_location='cpu',weights_only=True)
    goal = Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
    matrices = data['poses'][:,0].numpy()
    n = len(data['chosen'])
    all_matrices=data['poses'].numpy()
    unsafe=np.zeros(n,dtype=bool)
    if all_matrices.shape[1]>1:
        movement=np.linalg.norm(all_matrices[1:,1:,:3,3]-all_matrices[0,1:,:3,3],axis=-1).max(-1)
        unsafe=movement>.005
    unsafe|=np.abs(matrices[1:,2,3]-.755)>.014
    data['costs'] = np.array([cost(a,b,goal,data['shape'],bool(bad))
                             for a,b,bad in zip(matrices,matrices[1:],unsafe)],np.float32)
    if not data.get('success',True):
        data['costs'][-1] += 2.
    coverage = np.array([quality(matrix,goal,data['shape'])[0] for matrix in matrices])
    data['precision_steps'] = np.flatnonzero((coverage[:-1]>=.80)&(coverage[:-1]<=.95)).tolist()
    assert len(data['costs'])==n and n>0
    return data


def state(data,index):
    return tuple(data[key][index].float() for key in ('point_features','local','goal_cloud','condition'))


def branch_state(data,step,index):
    initial = data['poses'][step,0].numpy()
    end = data['body_poses'][index,0].numpy()
    cloud = data['cloud'][step].numpy().copy()
    xyz = (cloud[:,:3]-initial[:3,3])@initial[:3,:3]
    cloud[:,:3] = xyz@end[:3,:3].T+end[:3,3]
    cloud[:,3:] = cloud[:,3:]@initial[:3,:3]@end[:3,:3].T
    endpoint = int(data['commands'][index])
    tip = data['paths'][index,endpoint].numpy()
    geom = geometry(data['shape'])
    goal = Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
    template = geom.samples[np.linspace(0,len(geom.samples)-1,128,dtype=int)]
    local,target,condition = local_features(cloud,goal.world(template),tip,pose(end),goal)
    # All sibling candidates carry the same observed frozen features. Their
    # geometry and tip differ according to each physically executed endpoint.
    return (data['point_features'][step].float(),torch.from_numpy(local),
            torch.from_numpy(target),torch.from_numpy(condition))


def sample(file,rng,negative_only=False):
    data = episode(str(file))
    n = len(data['chosen'])
    step = rng.choice(data['precision_steps']) if data['precision_steps'] and rng.random()<.5 else rng.randrange(n)
    if negative_only:
        eligible = [i for i in range(n) if bool(data['negative'][int(data['offsets'][i]):int(data['offsets'][i+1])].any())]
        if not eligible:
            raise ValueError(f'No physical negative branch in {file}')
        step = rng.choice(eligible)
    stop = min(n,step+3)
    discounted = sum(GAMMA**k*float(data['costs'][i]) for k,i in enumerate(range(step,stop)))
    mc = sum(GAMMA**k*float(data['costs'][i]) for k,i in enumerate(range(step,n)))
    executed_choice = int(data['chosen'][step])
    lo,hi = map(int,data['offsets'][step:step+2])
    choice = executed_choice
    if 'expert_weights' in data:
        weights = data['expert_weights'][lo:hi].numpy()
        if weights.sum()>0:
            choice = rng.choices(range(lo,hi),weights=weights,k=1)[0]
    actual_commands = int(data['commands'][choice])
    path = data['paths'][choice,:max(1,actual_commands)+1].numpy()
    motion = np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)
    cloud = data['cloud'][step].numpy()
    nearest = np.linalg.norm(path[1:,:2,None]-cloud[None,:,:2].transpose(0,2,1),axis=1).min(-1)
    touch = np.flatnonzero((path[1:,2]<.775)&(motion>.001)&(nearest<.021))
    valid_action = bool(len(touch)) and actual_commands>0 and bool(data['branch_valid'][choice])
    start = int(touch[0]) if len(touch) else 0
    contact = int(np.linalg.norm(cloud[:,:2]-path[start+1,:2],axis=1).argmin())
    current_pose = pose(data['poses'][step,0].numpy())
    chunk = path[np.minimum(np.arange(start,start+11),len(path)-1)]
    delta = np.diff(chunk[:,:2],axis=0)@rotation(current_pose.yaw)/.10
    direction = delta[0]/max(float(np.linalg.norm(delta[0])),1e-6)
    actions = np.r_[direction,delta.flatten()].astype(np.float32)
    preferred_choice = choice
    if 'expert_weights' in data:
        valid = data['branch_valid'][lo:hi]
        if valid.any():
            candidates = [i for i in range(lo,hi) if bool(data['branch_valid'][i])]
            preferred_choice = min(candidates,key=lambda i:float(data['branch_cost'][i]))
    negatives = [i for i in range(lo,hi) if bool(data['negative'][i])]
    other = rng.choice(negatives) if negatives else preferred_choice
    gap = float(data['branch_cost'][other]-data['branch_cost'][preferred_choice])
    preference = other!=preferred_choice and gap>.01
    goal = Pose(data['goal'][:2].numpy(),float(data['goal'][2]))
    bad_matrix = data['body_poses'][other,0].numpy()
    branch_coverage = quality(bad_matrix,goal,data['shape'])[0]
    unsafe = not bool(data['branch_valid'][other])
    terminal = (branch_coverage>=.90 and abs(float(bad_matrix[2,3])-.755)<.01) or unsafe
    one_step = cost(data['poses'][step,0].numpy(),bad_matrix,goal,data['shape'],unsafe)
    return dict(current=state(data,step),future=state(data,stop),
                preferred=branch_state(data,step,preferred_choice),alternative=branch_state(data,step,other),
                td=np.float32(discounted),bootstrap=np.float32(0 if stop==n else GAMMA**(stop-step)),
                mc=np.float32(mc),contact=contact,actions=actions,action_valid=valid_action,
                margin=np.float32(min(.35,max(.03,gap*.3))),preference=preference,
                branch_terminal=terminal,branch_terminal_cost=np.float32(2. if unsafe else 0.),
                one_step=np.float32(one_step),seed=data['seed'],
                on_policy=data.get('source')=='on_policy_shared_mppi',
                episode_success=bool(data.get('success',True)))


def specialist_batch(files,rng,batch_size):
    """Disjoint supervision slots: >=60% successful TD/policy, <=40% negatives.

    Negative slots supervise only actual physical alternative endpoints; their
    source is a verified successful episode, not an unsuccessful policy label.
    """
    negative_count = 2*batch_size//5
    rows = []
    for index in range(batch_size):
        negative = index >= batch_size-negative_count
        row = sample(rng.choice(files),rng,negative_only=negative)
        assert row['episode_success'] and not row['on_policy']
        row['supervision'] = 'physical_negative' if negative else 'success'
        rows.append(row)
    rng.shuffle(rows)
    assert sum(row['supervision']=='success' for row in rows)*5>=3*batch_size
    return rows


def stack(rows,key,device):
    return tuple(torch.stack(items).to(device) for items in zip(*(row[key] for row in rows)))
