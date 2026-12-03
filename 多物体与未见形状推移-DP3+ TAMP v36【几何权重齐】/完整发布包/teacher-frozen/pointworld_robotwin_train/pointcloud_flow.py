"""Goal-conditioned point-cloud action chunks using conditional flow matching.

Independent policy encoder; frozen PointWorld may rank its sampled candidates
outside this module. Inputs deliberately exclude simulator state and future flow.
The linear noise-to-action path follows https://arxiv.org/abs/2210.02747.
This is a project implementation, not a reproduction of DP3's architecture.
"""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn


@dataclass(frozen=True)
class FlowConfig:
    horizon: int = 6
    width: int = 256
    layers: int = 4
    heads: int = 8
    cloud_scale: float = .2
    action_scale: float = .1
    integration_steps: int = 16


class PointCloudFlow(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or FlowConfig()
        c = self.config
        if c.horizon != 6 or c.integration_steps < 1 or c.width % c.heads:
            raise ValueError('Six-command horizon, positive integration and divisible attention width required')
        self.point_encoder = nn.Sequential(nn.Linear(3, 128), nn.SiLU(),
                                           nn.Linear(128, c.width), nn.SiLU(),
                                           nn.Linear(c.width, c.width))
        self.cloud_type = nn.Parameter(torch.randn(2, c.width) * .02)
        self.position = nn.Parameter(torch.randn(c.horizon, c.width) * .02)
        self.action_encoder = nn.Linear(3, c.width)
        self.tip_encoder = nn.Sequential(nn.Linear(3, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        self.time_encoder = nn.Sequential(nn.Linear(64, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        layer = nn.TransformerDecoderLayer(c.width, c.heads, 4*c.width, dropout=0.,
                                            activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, c.layers, norm=nn.LayerNorm(c.width))
        self.velocity = nn.Linear(c.width, 3)

    def config_dict(self):
        return asdict(self.config)

    def encode(self, points, point_mask, goal_points, goal_mask, tip):
        c = self.config
        if not point_mask.any(-1).all() or not goal_mask.any(-1).all():
            raise ValueError('Both observed and goal clouds need at least one valid point')
        observed = self.point_encoder((points-tip[:, None])/c.cloud_scale) + self.cloud_type[0]
        goal = self.point_encoder((goal_points-tip[:, None])/c.cloud_scale) + self.cloud_type[1]
        proprio = self.tip_encoder(tip)[:, None]
        memory = torch.cat([observed, goal, proprio], 1)
        valid = torch.cat([point_mask.bool(), goal_mask.bool(),
                           torch.ones(len(tip), 1, device=tip.device, dtype=torch.bool)], 1)
        return memory, ~valid

    def vector_field(self, action, time, memory, padding):
        frequencies = torch.exp(torch.arange(32, device=time.device, dtype=time.dtype)
                                * (-math.log(10000.)/31))
        angles = time[:, None] * frequencies[None] * 1000.
        temporal = self.time_encoder(torch.cat([angles.sin(), angles.cos()], -1))
        query = self.action_encoder(action) + self.position + temporal[:, None]
        return self.velocity(self.decoder(query, memory, memory_key_padding_mask=padding))

    def loss(self, points, point_mask, goal_points, goal_mask, tip, targets, action_mask,
             noise=None, time=None, sample_weight=None):
        if targets.shape[1:] != (self.config.horizon, 3):
            raise ValueError('Expected six actual command targets per chunk')
        if not action_mask.any(-1).all():
            raise ValueError('Each chunk needs at least one executed command')
        memory, padding = self.encode(points, point_mask, goal_points, goal_mask, tip)
        valid = action_mask.bool()[..., None]
        clean = torch.where(valid, (targets-tip[:, None])/self.config.action_scale,
                            torch.zeros_like(targets))
        noise = torch.randn_like(clean) if noise is None else noise
        time = torch.rand(len(clean), device=clean.device) if time is None else time
        # Padded future actions cannot leak into attention through noisy queries.
        noise = torch.where(valid, noise, torch.zeros_like(noise))
        mixed = (1-time[:, None, None])*noise + time[:, None, None]*clean
        prediction = self.vector_field(mixed, time, memory, padding)
        error = (prediction-(clean-noise)).square()
        masked = torch.where(valid, error, torch.zeros_like(error))
        if sample_weight is None:
            return masked.sum()/(valid.sum()*3)
        if sample_weight.shape != (len(targets),) or not torch.isfinite(sample_weight).all() or (sample_weight <= 0).any():
            raise ValueError('Positive finite weight required for each sample')
        per_sample = masked.sum((1, 2))/(valid.sum((1, 2))*3)
        return (per_sample*sample_weight).sum()/sample_weight.sum()

    @torch.no_grad()
    def sample(self, points, point_mask, goal_points, goal_mask, tip, count=16,
               generator=None):
        if count < 1:
            raise ValueError('Candidate count must be positive')
        memory, padding = self.encode(points, point_mask, goal_points, goal_mask, tip)
        batch = len(tip)
        memory = memory.repeat_interleave(count, 0)
        padding = padding.repeat_interleave(count, 0)
        action = torch.randn(batch*count, self.config.horizon, 3, device=tip.device,
                             dtype=tip.dtype, generator=generator)
        for step in range(self.config.integration_steps):
            time = torch.full((len(action),), step/self.config.integration_steps,
                              device=tip.device, dtype=tip.dtype)
            action = action+self.vector_field(action, time, memory, padding)/self.config.integration_steps
        return (tip.repeat_interleave(count, 0)[:, None] + self.config.action_scale*action).reshape(
            batch, count, self.config.horizon, 3)


def legal_action_paths(targets, current, planner, observed_pose):
    """Legalize sampled spatial paths before PointWorld scores any candidate.

    The caller executes only the controller's dynamic 3/6-command prefix. This
    function cannot bypass feasibility checks, world-model scoring or step caps.
    """
    import numpy as np
    targets = np.asarray(targets, dtype=np.float32)
    current = np.asarray(current, dtype=np.float32)
    if targets.ndim != 3 or targets.shape[1:] != (6, 3):
        raise ValueError('Expected candidate x six x XYZ targets')
    paths = np.concatenate([np.broadcast_to(current, (len(targets), 1, 3)), targets], 1)
    if planner.horizon > 6:
        paths = np.concatenate([paths, np.repeat(paths[:, -1:], planner.horizon-6, 1)], 1)
    paths[:, :, 0] = np.clip(paths[:, :, 0], -.29, .29)
    paths[:, :, 1] = np.clip(paths[:, :, 1], -.33, .23)
    paths[:, 1:, 2] = np.clip(paths[:, 1:, 2], .755, .84)
    return planner.legal_paths(paths, observed_pose)
