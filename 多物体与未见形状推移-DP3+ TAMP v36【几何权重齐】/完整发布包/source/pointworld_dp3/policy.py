"""DP3+ local-relative 3D point-cloud encoder + 1D temporal FiLM flow-matching chunk denoiser.

Key upgrades over bare global max-pool PointNet + flat MLP:
  1. Per-point 15-dim local-relative & dense goal-flow descriptors computed on-the-fly in the
     object frame: [p/0.1, (p-tip)/0.05, tanh((p-tip)/0.015), flow/0.1, tanh(flow/0.012)],
     where `flow` is the exact symmetry-folded per-point desired displacement to the goal CAD
     computed strictly from the student's own registered pose (zero GT).
  2. Dual-stream DP3 encoder:
     - Global Object + Goal-Flow stream (max + mean pool) for overall shape & torque geometry.
     - Tip-Centered Contact-Neighborhood stream (K=32 nearest points to pusher tip) for
       sub-centimeter contact geometry in the last 1cm!
     - Goal Cloud stream for direct target boundary geometry.
  3. 1D Temporal Residual Conv + FiLM denoiser over the 6-command chunk sequence (true DP3 head).
"""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PolicyConfig:
    state_dim: int = 32
    horizon: int = 6
    cloud_points: int = 128
    tip_knn: int = 32
    global_dim: int = 128
    local_dim: int = 64
    goal_dim: int = 64
    width: int = 256
    depth: int = 4
    cloud_scale: float = .1
    integration_steps: int = 16
    solver: str = 'euler'
    logit_normal_t: bool = False
    endpoint_loss_weight: float = 0.0


class GlobalPointEncoder(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.SiLU(),
        )
        self.project = nn.Sequential(nn.Linear(512, out_dim), nn.LayerNorm(out_dim))

    def forward(self, features):
        h = self.mlp(features)
        pooled = torch.cat([h.amax(1), h.mean(1)], dim=-1)
        return self.project(pooled)


class LocalPointEncoder(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.project = nn.Sequential(nn.Linear(128, out_dim), nn.LayerNorm(out_dim))

    def forward(self, features):
        return self.project(self.mlp(features).amax(1))


class Conv1dFiLMBlock(nn.Module):
    """DP3-style 1D temporal residual conv block with FiLM conditioning."""

    def __init__(self, width, cond_dim):
        super().__init__()
        groups = 8 if width % 8 == 0 else 4
        self.norm1 = nn.GroupNorm(groups, width)
        self.conv1 = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, width)
        self.conv2 = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * width)
        self.global_mix = nn.Linear(width, width)

    def forward(self, x, cond):
        # x: (B, W, H), cond: (B, C)
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.conv1(F.silu(self.norm1(x)))
        h = h * (1. + scale[:, :, None]) + shift[:, :, None]
        # Lightweight global temporal context mixing across the 6-step horizon
        h = h + self.global_mix(h.mean(-1))[:, :, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class ChunkPolicy(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = c = config or PolicyConfig()
        self.global_cloud = GlobalPointEncoder(15, c.global_dim)
        self.tip_local_cloud = LocalPointEncoder(15, c.local_dim)
        self.goal_cloud = LocalPointEncoder(6, c.goal_dim)
        self.state_mlp = nn.Sequential(
            nn.Linear(c.state_dim, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        cond_in = c.global_dim + c.local_dim + c.goal_dim + 128
        self.fuse = nn.Sequential(
            nn.Linear(cond_in, c.width), nn.LayerNorm(c.width), nn.SiLU(),
            nn.Linear(c.width, c.width),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(64, c.width), nn.SiLU(),
            nn.Linear(c.width, c.width),
        )
        self.enter = nn.Conv1d(3, c.width, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(Conv1dFiLMBlock(c.width, c.width) for _ in range(c.depth))
        groups = 8 if c.width % 8 == 0 else 4
        self.leave = nn.Sequential(
            nn.GroupNorm(groups, c.width), nn.SiLU(),
            nn.Conv1d(c.width, 3, kernel_size=1),
        )

    def config_dict(self):
        return asdict(self.config)

    def subset(self, cloud):
        count = self.config.cloud_points
        if cloud.shape[1] == count:
            return cloud
        index = torch.linspace(0, cloud.shape[1] - 1, count, device=cloud.device).long()
        return cloud[:, index]

    def _enrich_observed(self, cloud, state):
        """Compute 15-dim local-relative & dense per-point goal-flow features in object frame."""
        # Extract goal_local, delta_yaw, tip_local strictly from student's object-frame state
        goal_local_xy = state[:, 0:2] * .1          # (B, 2)
        delta_yaw = state[:, 4] * .5                # (B,)
        tip_local = torch.stack([
            state[:, 8] * .1,
            state[:, 9] * .1,
            state[:, 10] * .05,
        ], dim=-1)                                  # (B, 3)

        c = torch.cos(delta_yaw)
        s = torch.sin(delta_yaw)
        px, py, pz = cloud[:, :, 0], cloud[:, :, 1], cloud[:, :, 2]
        # Target location of each observed point after rigid motion (R(delta_yaw), goal_local)
        tx = c[:, None] * px - s[:, None] * py + goal_local_xy[:, 0:1]
        ty = s[:, None] * px + c[:, None] * py + goal_local_xy[:, 1:2]
        flow = torch.stack([tx - px, ty - py, torch.zeros_like(pz)], dim=-1)
        rel_tip = cloud - tip_local[:, None, :]

        feats = torch.cat([
            cloud / self.config.cloud_scale,
            rel_tip / .05,
            torch.tanh(rel_tip / .015),
            flow / .10,
            torch.tanh(flow / .012),
        ], dim=-1)
        return feats, rel_tip, tip_local

    def condition(self, cloud, goal, state):
        obs = self.subset(cloud)
        g = self.subset(goal)
        obs_feats, rel_tip, tip_local = self._enrich_observed(obs, state)

        # Global object + dense goal-flow stream
        global_feat = self.global_cloud(obs_feats)

        # Tip-centered K-NN contact neighborhood stream (sub-cm local geometry)
        k = min(self.config.tip_knn, obs.shape[1])
        dist2 = (rel_tip * rel_tip).sum(dim=-1)     # (B, N)
        _, knn_idx = torch.topk(dist2, k=k, dim=1, largest=False)
        local_feats = torch.gather(obs_feats, 1, knn_idx[:, :, None].expand(-1, -1, obs_feats.shape[-1]))
        tip_feat = self.tip_local_cloud(local_feats)

        # Goal cloud stream (object-frame goal + tip-relative goal)
        goal_feats = torch.cat([g / self.config.cloud_scale, (g - tip_local[:, None, :]) / .05], dim=-1)
        goal_feat = self.goal_cloud(goal_feats)

        state_feat = self.state_mlp(state)
        return self.fuse(torch.cat([global_feat, tip_feat, goal_feat, state_feat], dim=-1))

    def field(self, chunk, time, condition):
        frequencies = torch.exp(torch.arange(32, device=time.device, dtype=time.dtype) * (-math.log(10000.) / 31))
        angles = time[:, None] * frequencies[None] * 1000.
        cond = condition + self.time_mlp(torch.cat([angles.sin(), angles.cos()], dim=-1))
        # chunk: (B, H, 3) -> (B, 3, H) for 1D temporal conv
        h = self.enter(chunk.transpose(1, 2))
        for block in self.blocks:
            h = block(h, cond)
        return self.leave(h).transpose(1, 2)

    def loss(self, cloud, goal, state, target, mask, sample_weight=None, noise=None, time=None):
        """Weighted rectified flow matching with optional logit-normal t and cumulative-trajectory consistency."""
        if target.shape[1:] != (self.config.horizon, 3) or not mask.any(-1).all():
            raise ValueError('Each chunk needs the full horizon layout and one executed command')
        valid = mask.bool()[..., None]
        clean = torch.where(valid, target, torch.zeros_like(target))
        noise = torch.randn_like(clean) if noise is None else noise
        noise = torch.where(valid, noise, torch.zeros_like(noise))
        if time is None:
            if self.config.logit_normal_t:
                time = torch.sigmoid(torch.randn(len(clean), device=clean.device, dtype=clean.dtype)).clamp(1e-3, 1. - 1e-3)
            else:
                time = torch.rand(len(clean), device=clean.device, dtype=clean.dtype)
        mixed = (1. - time[:, None, None]) * noise + time[:, None, None] * clean
        pred = self.field(mixed, time, self.condition(cloud, goal, state))
        sq_err = (pred - (clean - noise)).square()
        # Mildly emphasize first 3 immediately executed steps
        step_w = torch.tensor([1.25, 1.25, 1.25, 1.0, 1.0, 1.0][:self.config.horizon],
                              device=clean.device, dtype=clean.dtype)[None, :, None]
        w = valid.to(clean.dtype) * step_w
        per_sample = (sq_err * w).sum(dim=(1, 2)) / (w.sum(dim=(1, 2)) * 3.)
        if self.config.endpoint_loss_weight > 0.:
            # Penalize compounding cumulative-trajectory drift weighted by t^2 (low variance near t->1)
            x1_pred = torch.where(valid, mixed + (1. - time[:, None, None]) * pred, torch.zeros_like(clean))
            cum_err = (x1_pred.cumsum(dim=1) - clean.cumsum(dim=1)).square()
            ep_sample = ((cum_err * w).sum(dim=(1, 2)) / (w.sum(dim=(1, 2)) * 3.)) * (time * time)
            per_sample = per_sample + self.config.endpoint_loss_weight * ep_sample
        if sample_weight is not None:
            sw = sample_weight.to(clean.dtype)
            return (per_sample * sw).sum() / sw.sum().clamp_min(1e-6)
        return per_sample.mean()

    @torch.no_grad()
    def sample(self, cloud, goal, state, mask, count=32, generator=None):
        """Sample `count` chunks per state in normalized object-frame displacements."""
        batch = len(state)
        cond = self.condition(cloud, goal, state).repeat_interleave(count, 0)
        valid = mask.bool().repeat_interleave(count, 0)[..., None]
        chunk = torch.randn(batch * count, self.config.horizon, 3, device=state.device,
                            dtype=state.dtype, generator=generator)
        chunk = torch.where(valid, chunk, torch.zeros_like(chunk))
        steps = self.config.integration_steps
        dt = 1. / steps
        if self.config.solver == 'heun':
            for index in range(steps):
                t0 = torch.full((len(chunk),), index * dt, device=state.device, dtype=state.dtype)
                v0 = self.field(chunk, t0, cond)
                mid = torch.where(valid, chunk + .5 * dt * v0, torch.zeros_like(chunk))
                t_mid = torch.full((len(chunk),), (index + .5) * dt, device=state.device, dtype=state.dtype)
                v_mid = self.field(mid, t_mid, cond)
                chunk = torch.where(valid, chunk + dt * v_mid, torch.zeros_like(chunk))
        else:
            for index in range(steps):
                t = torch.full((len(chunk),), index * dt, device=state.device, dtype=state.dtype)
                v = self.field(chunk, t, cond)
                chunk = torch.where(valid, chunk + v * dt, torch.zeros_like(chunk))
        return chunk.view(batch, count, self.config.horizon, 3)
