"""Local Gaussian action priors and bootstrapped cost critics on frozen 4A features."""
import torch
from torch import nn


class SharedHeads(nn.Module):
    def __init__(self,feature_dim=256,critics=3,feature_dropout=0.):
        super().__init__()
        self.feature_dim = feature_dim
        self.critic_count = critics
        # Training-only regularizer on the embedded frozen features. It owns no
        # parameters, so checkpoints stay interchangeable with earlier heads.
        self.feature_dropout = float(feature_dropout)
        self.surface = nn.Sequential(nn.LayerNorm(feature_dim),nn.Linear(feature_dim,96),nn.SiLU())
        self.local = nn.Sequential(nn.Linear(10,64),nn.SiLU())
        self.goal = nn.Sequential(nn.Linear(2,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(215,128),nn.SiLU())
        self.action = nn.Sequential(nn.Linear(288,128),nn.SiLU(),nn.Linear(128,43))
        self.critics = nn.ModuleList([
            nn.Sequential(nn.Linear(215,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
            for _ in range(critics)])

    def forward(self,point_features,local,goal,condition):
        surface = self.surface(point_features)
        if self.training and self.feature_dropout>0:
            surface = nn.functional.dropout(surface,self.feature_dropout,True)
        points = torch.cat([surface,self.local(local)],dim=-1)
        state = torch.cat([points.amax(1),self.goal(goal).amax(1),condition],dim=-1)
        context = self.context(state)
        action = self.action(torch.cat([points,context[:,None].expand(-1,points.shape[1],-1)],dim=-1))
        values = torch.cat([critic(state) for critic in self.critics],dim=-1)
        return action,values

    def terminal_cost(self,*state,uncertainty_weight=.5):
        _,values = self(*state)
        return values.mean(-1)+uncertainty_weight*values.std(-1,unbiased=False)
