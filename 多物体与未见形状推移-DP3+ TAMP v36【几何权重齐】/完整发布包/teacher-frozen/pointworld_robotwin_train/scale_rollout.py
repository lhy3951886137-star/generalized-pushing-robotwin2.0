"""Train through a second PointWorld window with scheduled state sampling."""
import numpy as np
import torch
import torch.nn.functional as F

from pointworld_robotwin.dynamics import derivatives
from pointworld_robotwin_train.ranking import RankModel, ranking_loss


class TwoChunkModel(RankModel):
    def configure_shallow(self):
        root = 'dynamics_predictor.predictor_model.embedding.'
        selected = {name:param for name,param in self.model.named_parameters() if name.startswith(root)}
        for param in selected.values():
            param.requires_grad_(True)
        self.trainable.update(selected)
        return selected

    def exact_trajectory(self, bank, indices, world, labels, position, rotation, shift):
        matrices = self.tensor(bank['body_poses'][indices])
        body_zero = matrices[0,0]
        batch,frames = matrices.shape[:2]
        result = world.expand(batch,frames,-1,-1).clone()
        for index in range(matrices.shape[2]):
            mask = labels==index
            start = body_zero[index]
            local = (world[mask]-start[:3,3])@start[:3,:3]
            segment = matrices[:,:,index]
            result[:,:,mask] = local@segment[:,:,:3,:3].transpose(-1,-2)+segment[:,:,:3,3][:,:,None]
        return (result-position)@rotation-shift

    def sequence(self,bank,indices,teacher_probability=0.):
        tensor,device = self.tensor,self.device
        robot_base = tensor(bank['base'])
        rotation,position = robot_base[:3,:3],robot_base[:3,3]
        world = tensor(bank['points'])
        scene = (world-position)@rotation
        grip = (tensor(bank['robot0'])-position)@rotation
        shift = torch.cat([scene,grip]).mean(0)
        scene,grip = scene-shift,grip-shift
        paths = tensor(bank['paths'][indices])
        robots = grip[None,None]+((paths-paths[:,:1])@rotation)[:,:,None]
        colors = tensor(bank['colors'])/255.
        normals = tensor(bank['normals'])@rotation
        grip_normals = tensor(bank['robot_normals'])@rotation
        labels = tensor(bank['labels'],torch.long)
        exact = self.exact_trajectory(bank,indices,world,labels,position,rotation,shift)

        to_world = torch.eye(4,device=device)
        to_world[:3,:3],to_world[:3,3] = rotation,position+rotation@shift
        cameras = {}
        for index,(rgb,depth,k,e) in enumerate(zip(bank['view_rgb'],bank['view_depth'],bank['view_k'],bank['view_e'])):
            cameras[f'cam{index}'] = dict(rgb=tensor(rgb,torch.uint8)[None],depth=tensor(depth)[None],
                                          intrinsic=tensor(k)[None],extrinsic=(tensor(np.vstack([e,[0,0,0,1]]))@to_world)[None])
        encoder = self.model.scene_feature_encoder
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            observed = torch.ones((1,len(scene)),device=device,dtype=torch.bool)
            image = encoder.scene_encoder(scene[None],observed,cameras).float()
        starts = scene.expand(len(indices),-1,-1)
        chunk1 = self.window(starts,robots[:,:11],colors,normals,grip_normals,image)
        predicted_boundary = chunk1[:,-1]
        # One shared decision per action pair keeps both branches on the same regime.
        teacher = bool(torch.rand((),device=device)<teacher_probability)
        boundary = exact[:,10] if teacher else predicted_boundary
        chunk2 = self.window(boundary,robots[:,10:21],colors,normals,grip_normals,image)
        all_positions = torch.cat([chunk1,chunk2],dim=1)
        return all_positions-scene,exact[:,1:]-scene,labels,scene,rotation,teacher

    def window(self,scene,robot,colors,normals,grip_normals,image):
        batch,frames,n_robot = robot.shape[:3]
        size = scene.shape[1]
        open_values = torch.zeros((batch,frames,self.gripper_dims),device=self.device)
        distances = torch.cdist(scene[:,None].expand(-1,frames,-1,-1),robot).amin(-1).transpose(1,2)
        raw = torch.cat([scene,colors.expand(batch,-1,-1),normals.expand(batch,-1,-1),
                         open_values.flatten(1)[:,None].expand(-1,size,-1),distances],dim=-1)
        velocity,acceleration = derivatives(robot)
        robot_features = torch.cat([robot,robot.new_tensor([1,0,1]).expand_as(robot),grip_normals.expand_as(robot),
                                    open_values[:,:,None].expand(-1,-1,n_robot,-1),velocity,acceleration],dim=-1)
        self.model._current_domain_indices = torch.full((batch,),self.model._domain_to_index[self.domain],device=self.device,dtype=torch.long)
        encoder = self.model.scene_feature_encoder
        image_features = encoder.scene_encoder_norm(image).expand(batch,-1,-1)
        geometry_features = encoder.scene_raw_norm(encoder.scene_raw_feat_proj(self.model.normalize_scene_features(raw)))
        encoded = encoder.scene_proj(torch.cat([image_features,geometry_features],dim=-1))
        data = dict(scene_flows=scene[:,None],scene_features=raw[:,None],robot_flows=robot,
                    robot_features=robot_features,__domain__=[self.domain]*batch,
                    scene_exists=torch.ones((batch,1,size),device=self.device,dtype=torch.bool),
                    robot_exists=torch.ones((batch,frames,n_robot),device=self.device,dtype=torch.bool))
        result = self.model(data,training=False,encoded_scene_feat0=encoded)
        if result['_has_nan_outputs']:
            raise RuntimeError('Nonfinite two-window prediction')
        return result['scene_flows'][:,1:]


def loss(bank,indices,output,geometry):
    predicted,exact,labels,scene,rotation,teacher = output
    moving = exact.norm(dim=-1)
    actor = labels>=0
    task = labels==0
    weights = torch.where(actor,1+.8*(labels==0)+3*torch.sigmoid((moving-.002)/.002),.07)
    advantages = F.huber_loss(predicted*1000.,exact*1000.,delta=3.,reduction='none').mean(-1)
    absolute = (weights*advantages).sum()/weights.sum()
    error = (predicted[1:,:,actor]-predicted[:1,:,actor])-(exact[1:,:,actor]-exact[:1,:,actor])
    effect = F.huber_loss(error*1000.,torch.zeros_like(error),delta=2.)
    rigidity = []
    for i in range(len(bank['shape_ids'])):
        points = scene[labels==i]
        current = points+predicted[:,:,labels==i]
        with torch.no_grad():
            centers = current.mean(-2,keepdim=True)
            base = points-points.mean(0)
            u,_,vh = torch.linalg.svd(base.T@(current-centers))
            correct = torch.ones_like(vh[...,0,:]); correct[...,-1] = torch.linalg.det(u@vh)
            projection = base@(u@torch.diag_embed(correct)@vh)+centers
        rigidity.append(F.huber_loss(current*1000.,projection*1000.,delta=1.))
    rigid = torch.stack(rigidity).mean()
    ranking = ranking_loss(bank,indices,predicted,task,rotation,geometry,margin_ranking=True)
    total = absolute+.55*effect+.15*rigid+5.*ranking
    return total,dict(absolute=float(absolute.detach()),effect=float(effect.detach()),rigidity=float(rigid.detach()),
                      ranking=float(ranking.detach()),teacher_forced=teacher)
