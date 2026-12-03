"""Train DP3+ chunk policy on aggregated decision states with symmetry augmentation & endgame emphasis."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from pointworld_dp3.common import ORDER, atomic, file_sha256
from pointworld_dp3.dataset import load
from pointworld_dp3.features import modal_order
from pointworld_dp3.policy import ChunkPolicy, PolicyConfig

# Exact rotational symmetry orders matching Geometry(shape).symmetry for ORDER
SYMMETRY_ORDER = (1, 1, 4, 2, 4, 1, 1, 1, 1, 1)

RECIPE = dict(
    steps=30000,
    batch_size=256,
    learning_rate=3e-4,
    minimum_lr=1e-5,
    warmup=500,
    ema=.999,
    weight_decay=1e-4,
    validation_every=1000,
    states_per_cell=256,
    samples=24,
    sampling='equal mass per (shape, demonstration|on-policy, coarse|fine) cell + endgame/stagnant boost',
    selection='weighted held-out modal action error (0.4 coarse + 0.6 fine)',
)
TENSORS = ('cloud', 'goal', 'state', 'target', 'mask')


def cell_ids(data):
    src_bucket = np.minimum(data['source'].astype(np.int64), 2)
    return data['shape'].astype(np.int64) * 6 + src_bucket * 2 + data['fine'].astype(np.int64)


def cell_name(cell):
    src_names = ('demonstration', 'on-policy', 'full-random')
    return f"{ORDER[cell // 6]}/{src_names[(cell % 6) // 2]}/{'fine' if cell % 2 else 'coarse'}"


def apply_symmetry_augmentation(batch, shape_ids, generator, cloud_noise=0.0):
    """Exact object-frame rotational symmetry-group augmentation (zero approximation!)."""
    device = batch['cloud'].device
    dtype = batch['cloud'].dtype
    B = len(shape_ids)
    orders_lut = torch.tensor(SYMMETRY_ORDER, device=device, dtype=torch.long)
    orders = orders_lut[shape_ids]  # (B,)
    # Sample random group element k in [0, order) using CPU generator for determinism
    u = torch.rand(B, generator=generator).to(device)
    k = torch.floor(u * orders.float()).long()
    # For odd symmetry orders (3, 5), only rotate interior states where wall clearances saturate at 1.0
    state = batch['state'].clone()
    odd_near_wall = ((orders == 3) | (orders == 5)) & (state[:, 28:32].amin(dim=-1) < 0.995)
    k = torch.where(odd_near_wall, torch.zeros_like(k), k)
    active = k > 0
    cloud = batch['cloud'].clone()
    goal = batch['goal'].clone()
    target = batch['target'].clone()
    if bool(active.any()):
        alpha = (2.0 * math.pi) * (k.float() / orders.float())  # (B,)
        c = torch.cos(alpha).to(dtype)
        s = torch.sin(alpha).to(dtype)
        # R(alpha) applied to row vectors: (x', y') = (c*x - s*y, s*x + c*y)
        def rot2(xy):
            x, y = xy[..., 0], xy[..., 1]
            return torch.stack([c.view(-1, *([1] * (xy.ndim - 2))) * x - s.view(-1, *([1] * (xy.ndim - 2))) * y,
                                s.view(-1, *([1] * (xy.ndim - 2))) * x + c.view(-1, *([1] * (xy.ndim - 2))) * y], dim=-1)
        cloud[:, :, :2] = rot2(cloud[:, :, :2])
        goal[:, :, :2] = rot2(goal[:, :, :2])
        target[:, :, :2] = rot2(target[:, :, :2])
        g_rot = rot2(state[:, 0:2])
        state[:, 0:2] = g_rot
        state[:, 5:7] = torch.tanh(g_rot * (.1 / .015))
        state[:, 8:10] = rot2(state[:, 8:10])
        state[:, 13:15] = rot2(state[:, 13:15])
        # Exact rotation of 1-step observation history vectors inside tanh()
        p_obj = torch.atanh(state[:, 22:24].clamp(-0.9999, 0.9999))
        state[:, 22:24] = torch.tanh(rot2(p_obj))
        p_tip = torch.atanh(state[:, 25:27].clamp(-0.9999, 0.9999))
        state[:, 25:27] = torch.tanh(rot2(p_tip))
        # Exact permutation of wall clearances (+x, -x, +y, -y) for 90/180/270 deg rotations (orders 2 and 4)
        walls = state[:, 28:32].clone()
        k90 = torch.where(orders == 4, k, torch.where(orders == 2, k * 2, torch.zeros_like(k)))
        m1 = k90 == 1  # +90 deg: new (+x,-x,+y,-y) = old (-y,+y,+x,-x)
        m2 = k90 == 2  # +180 deg: old (-x,+x,-y,+y)
        m3 = k90 == 3  # +270 deg: old (+y,-y,-x,+x)
        if bool(m1.any()):
            state[m1, 28:32] = walls[m1][:, [3, 2, 0, 1]]
        if bool(m2.any()):
            state[m2, 28:32] = walls[m2][:, [1, 0, 3, 2]]
        if bool(m3.any()):
            state[m3, 28:32] = walls[m3][:, [2, 3, 1, 0]]
        if state.shape[-1] >= 40:
            sectors = state[:, 32:40].clone()
            for turns, selected in ((1, m1), (2, m2), (3, m3)):
                state[selected, 32:40] = torch.roll(sectors[selected], 2 * turns, dims=-1)
    if cloud_noise > 0.0:
        jitter = torch.randn(cloud.shape, generator=generator, dtype=dtype).to(device) * cloud_noise
        cloud = cloud + jitter
    out = dict(batch)
    out['cloud'] = cloud
    out['goal'] = goal
    out['state'] = state
    out['target'] = target
    return out


class Corpus:
    def __init__(self, data, device, endgame_weight=1.5, sym_aug=False, cloud_noise=0.0,
                 edge_weight=1.0, bystander_weight=1.0):
        self.device = device
        self.sym_aug = bool(sym_aug)
        self.cloud_noise = float(cloud_noise)
        self.values = {
            k: torch.as_tensor(data[k], device=device, dtype=torch.bool if k == 'mask' else torch.float32)
            for k in TENSORS
        }
        self.shapes = torch.as_tensor(data['shape'], device=device, dtype=torch.long)
        self.fine = torch.as_tensor(data['fine'], device=device, dtype=torch.bool)
        # Endgame (>78% coverage) and stagnant states receive loss emphasis
        hard_endgame = (data['coverage'] >= .78) | (data['stagnant'] > 0)
        self.sample_weight = torch.as_tensor(np.where(hard_endgame, float(endgame_weight), 1.0), device=device, dtype=torch.float32)
        cells = cell_ids(data)
        held = data['held'].astype(bool)
        self.train = torch.as_tensor(np.flatnonzero(~held), device=device)
        _, inverse, counts = np.unique(cells[~held], return_inverse=True, return_counts=True)
        # Equal mass per cell, and boost endgame/stagnant sampling
        base_w = 1. / (counts[inverse] * len(counts))
        boost = np.where(hard_endgame[~held], 1.35 if endgame_weight >= 1.8 else 1.25, 1.0)
        if edge_weight > 1.0:
            near_wall = data['state'][:, 28:32].min(axis=1) < .70
            self.sample_weight *= torch.as_tensor(
                np.where(near_wall, float(edge_weight), 1.0), device=device, dtype=torch.float32,
            )
            boost *= np.where(near_wall[~held], min(1.5, float(edge_weight)), 1.0)
        if bystander_weight > 1.0 and data['state'].shape[1] >= 40:
            near_bys = data['state'][:, 32:40].min(axis=1) < .75
            self.sample_weight *= torch.as_tensor(
                np.where(near_bys, float(bystander_weight), 1.0), device=device, dtype=torch.float32,
            )
            boost *= np.where(near_bys[~held], min(2.0, float(bystander_weight)), 1.0)
        self.weights = torch.as_tensor(base_w * boost, dtype=torch.float32)
        self.validation = {
            int(c): torch.as_tensor(np.flatnonzero(held & (cells == c))[:RECIPE['states_per_cell']], device=device)
            for c in np.unique(cells[held])
        }
        bystander_ids = np.array([], dtype=np.int64)
        if data['state'].shape[1] >= 40:
            bystander_ids = np.flatnonzero(held & (data['state'][:, 32:40].min(axis=1) < .80))
            bystander_ids = np.random.default_rng(1701).permutation(bystander_ids)[:RECIPE['states_per_cell']]
        self.bystander_validation = torch.as_tensor(bystander_ids, device=device)
        self.summary = dict(
            decisions=int(len(held)),
            training=int((~held).sum()),
            held_out=int(held.sum()),
            training_cells={cell_name(int(c)): int(((cells == c) & ~held).sum()) for c in np.unique(cells)},
        )

    def take(self, ids, points=None):
        batch = {k: v[ids] for k, v in self.values.items()}
        batch['sample_weight'] = self.sample_weight[ids]
        if points is not None:
            batch['cloud'] = batch['cloud'][:, points]
            batch['goal'] = batch['goal'][:, points]
        return batch

    def batch(self, size, generator, cloud_points):
        chosen = torch.multinomial(self.weights, size, replacement=True, generator=generator)
        ids = self.train[chosen.to(self.device)]
        points = torch.randperm(self.values['cloud'].shape[1], generator=generator)[:cloud_points]
        b = self.take(ids, points.to(self.device))
        if self.sym_aug or self.cloud_noise > 0.0:
            b = apply_symmetry_augmentation(b, self.shapes[ids], generator, cloud_noise=self.cloud_noise)
        return b


@torch.no_grad()
def evaluate(model, corpus, bystander_val_weight=0.0):
    """Fixed held-out states and noise: flow loss, modal-sample error and best-of-K error."""
    device = corpus.device
    generator = torch.Generator(device=device).manual_seed(1701)
    cells, coarse_mm, fine_mm = {}, [], []
    for cell, ids in corpus.validation.items():
        if not len(ids):
            continue
        batch = corpus.take(ids)
        noise = torch.randn(batch['target'].shape, device=device, generator=generator)
        times = torch.rand(len(ids), device=device, generator=generator)
        loss = float(model.loss(**batch, noise=noise, time=times))
        chunks = model.sample(batch['cloud'], batch['goal'], batch['state'], batch['mask'],
                              count=RECIPE['samples'], generator=generator)
        scale = (.02 - .01 * corpus.fine[ids].float())[:, None, None]
        predicted = (chunks.cumsum(2) * scale[:, None]).cpu().numpy()
        actual = (batch['target'].cumsum(1) * scale).cpu().numpy()
        masks = batch['mask'].cpu().numpy()
        radius = .005 if cell % 2 else .011
        modal, best = [], []
        for samples, truth, mask in zip(predicted, actual, masks):
            distance = np.linalg.norm(samples[:, mask] - truth[None, mask], axis=-1).mean(-1) * 1000
            modal.append(float(distance[modal_order(samples[:, mask], radius)[0]]))
            best.append(float(distance.min()))
        mm = float(np.mean(modal))
        cells[cell_name(cell)] = dict(
            states=int(len(ids)),
            flow_loss=loss,
            modal_error_mm=mm,
            best_of_samples_error_mm=float(np.mean(best)),
        )
        if cell % 2:
            fine_mm.append(mm)
        else:
            coarse_mm.append(mm)
    if not cells:
        raise ValueError('No held-out decision states')
    if coarse_mm and fine_mm:
        selection = .4 * float(np.mean(coarse_mm)) + .6 * float(np.mean(fine_mm))
    else:
        selection = float(np.mean([c['modal_error_mm'] for c in cells.values()]))
    extra = {}
    if bystander_val_weight > 0 and len(corpus.bystander_validation):
        ids = corpus.bystander_validation
        batch = corpus.take(ids)
        chunks = model.sample(batch['cloud'], batch['goal'], batch['state'], batch['mask'],
                              count=RECIPE['samples'], generator=generator)
        scale = (.02 - .01 * corpus.fine[ids].float())[:, None, None]
        predicted = (chunks.cumsum(2) * scale[:, None]).cpu().numpy()
        actual = (batch['target'].cumsum(1) * scale).cpu().numpy()
        modal, best = [], []
        for samples, truth, mask, fine in zip(predicted, actual, batch['mask'].cpu().numpy(),
                                               corpus.fine[ids].cpu().numpy()):
            distance = np.linalg.norm(samples[:, mask] - truth[None, mask], axis=-1).mean(-1) * 1000
            modal.append(float(distance[modal_order(samples[:, mask], .005 if fine else .011)[0]]))
            best.append(float(distance.min()))
        extra = dict(bystander_modal_mm=float(np.mean(modal)), bystander_best_mm=float(np.mean(best)),
                     bystander_states=int(len(ids)))
        selection = (1.0 - bystander_val_weight) * selection + bystander_val_weight * extra['bystander_modal_mm']
    return dict(
        **extra,
        cells=cells,
        selection_mm=selection,
        coarse_modal_mm=float(np.mean(coarse_mm)) if coarse_mm else None,
        fine_modal_mm=float(np.mean(fine_mm)) if fine_mm else None,
        scope='offline distance to teacher prefix on held-out episodes; not closed-loop success',
    )


def save(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def adapt_state_weights(state_dict, state_dim):
    """Expand legacy state input weights with neutral, zero-initialized columns."""
    state_dict = state_dict.copy()
    key = 'state_mlp.0.weight'
    weight = state_dict[key]
    if weight.shape[1] == 32 and state_dim == 40:
        expanded = weight.new_zeros((weight.shape[0], 40))
        expanded[:, :32] = weight
        state_dict[key] = expanded
    return state_dict


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data', type=Path, nargs='+', required=True)
    p.add_argument('--shapes', nargs='+', choices=ORDER)
    p.add_argument('--steps', type=int, default=RECIPE['steps'])
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--cloud-points', type=int, default=128)
    p.add_argument('--tip-knn', type=int, default=32)
    p.add_argument('--solver', choices=('euler', 'heun'), default='euler')
    p.add_argument('--logit-normal', action='store_true')
    p.add_argument('--endpoint-weight', type=float, default=0.0)
    p.add_argument('--sym-aug', action='store_true')
    p.add_argument('--endgame-weight', type=float, default=1.5)
    p.add_argument('--edge-weight', type=float, default=1.0)
    p.add_argument('--state-dim', type=int, default=None)
    p.add_argument('--bystander-weight', type=float, default=1.0)
    p.add_argument('--bystander-val-weight', type=float, default=0.0)
    p.add_argument('--cloud-noise', type=float, default=0.0)
    p.add_argument('--init', type=Path, help='optional warm-start checkpoint (loads EMA weights)')
    p.add_argument('--lr', type=float, default=RECIPE['learning_rate'])
    p.add_argument('--weight-decay', type=float, default=RECIPE['weight_decay'])
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=732)
    a = p.parse_args()
    if not 0.0 <= a.bystander_val_weight <= 1.0:
        p.error('--bystander-val-weight must be between 0 and 1')
    torch.set_num_threads(a.threads)
    device = torch.device('cuda' if a.device == 'auto' and torch.cuda.is_available() else
                          'cpu' if a.device == 'auto' else a.device)
    data = load(a.data, a.shapes, state_dim=a.state_dim)
    state_dim = int(a.state_dim or data['state'].shape[1])
    recipe = dict(
        RECIPE, steps=a.steps, learning_rate=a.lr, weight_decay=float(a.weight_decay), seed=a.seed, shapes=a.shapes,
        width=a.width, depth=a.depth, cloud_points=a.cloud_points, tip_knn=a.tip_knn,
        solver=a.solver, logit_normal=bool(a.logit_normal), endpoint_weight=float(a.endpoint_weight),
        sym_aug=bool(a.sym_aug), endgame_weight=float(a.endgame_weight), cloud_noise=float(a.cloud_noise),
        edge_weight=float(a.edge_weight),
        state_dim=state_dim, bystander_weight=float(a.bystander_weight),
        initialized_from=file_sha256(a.init) if a.init else None,
    )
    if a.bystander_val_weight > 0:
        recipe['bystander_val_weight'] = float(a.bystander_val_weight)
    fingerprint = hashlib.sha256(json.dumps([[file_sha256(path) for path in a.data], a.shapes]).encode()).hexdigest()
    a.output.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(
        data, device,
        endgame_weight=a.endgame_weight, sym_aug=a.sym_aug, cloud_noise=a.cloud_noise,
        edge_weight=a.edge_weight, bystander_weight=a.bystander_weight,
    )
    torch.manual_seed(a.seed)
    generator = torch.Generator().manual_seed(a.seed)
    config = PolicyConfig(
        state_dim=state_dim,
        width=a.width, depth=a.depth, cloud_points=a.cloud_points, tip_knn=a.tip_knn,
        solver=a.solver, logit_normal_t=bool(a.logit_normal), endpoint_loss_weight=float(a.endpoint_weight),
    )
    model = ChunkPolicy(config).to(device)
    if a.init and not (a.output / 'last.pt').exists():
        init_ckpt = torch.load(a.init, map_location=device, weights_only=False)
        for key in ('model', 'ema'):
            if key in init_ckpt:
                init_ckpt[key] = adapt_state_weights(init_ckpt[key], state_dim)
        model.load_state_dict(init_ckpt['ema'])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['learning_rate'], weight_decay=recipe['weight_decay'])
    step, best = 0, float('inf')
    last = a.output / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        saved_recipe = {'edge_weight': 1.0, 'bystander_weight': 1.0,
                        'state_dim': saved['config'].get('state_dim', 32), **saved['recipe']}
        if saved['data_sha256'] != fingerprint or saved_recipe != recipe or saved['config'] != model.config_dict():
            raise ValueError('Existing run used different data, recipe or architecture')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        step, best = saved['step'], saved['best']
        generator.set_state(saved['generator'])
        torch.set_rng_state(saved['torch_rng'])
    atomic(a.output / 'recipe.json', dict(
        recipe=recipe,
        config=model.config_dict(),
        data=[str(x) for x in a.data],
        data_sha256=fingerprint,
        corpus=corpus.summary,
        device=str(device),
        parameters=sum(v.numel() for v in model.parameters()),
    ))
    (a.output / 'state').write_text('training\n')
    started = time.monotonic()
    while step < recipe['steps']:
        step += 1
        warm = min(1., step / recipe['warmup'])
        progress = max(0., (step - recipe['warmup']) / max(1, recipe['steps'] - recipe['warmup']))
        rate = warm * (recipe['minimum_lr'] + .5 * (recipe['learning_rate'] - recipe['minimum_lr']) * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group['lr'] = rate
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(**corpus.batch(recipe['batch_size'], generator, model.config.cloud_points))
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite policy loss')
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(gradient):
            raise RuntimeError('Nonfinite policy gradient')
        optimizer.step()
        with torch.no_grad():
            for average, value in zip(ema.parameters(), model.parameters()):
                average.lerp_(value, 1 - recipe['ema'])
        if step <= 5 or step % 200 == 0:
            print('UPDATE', step, round(float(loss), 5), round(time.monotonic() - started, 1), flush=True)
        if step % recipe['validation_every'] == 0 or step == recipe['steps']:
            metrics = evaluate(ema, corpus, bystander_val_weight=a.bystander_val_weight)
            improved = metrics['selection_mm'] < best
            best = min(best, metrics['selection_mm'])
            state = dict(
                schema='dp3_dagger_chunk_policy_v3',
                model=model.state_dict(),
                ema=ema.state_dict(),
                optimizer=optimizer.state_dict(),
                step=step,
                best=best,
                validation=metrics,
                config=model.config_dict(),
                recipe=recipe,
                data_sha256=fingerprint,
                generator=generator.get_state(),
                torch_rng=torch.get_rng_state(),
            )
            save(last, state)
            if improved:
                save(a.output / 'best.pt', state)
                atomic(a.output / 'best.json', dict(step=step, **metrics))
            with (a.output / 'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step, **metrics)) + '\n')
            print('VALIDATION', step, json.dumps(metrics), flush=True)
    (a.output / 'state').write_text('complete\n')


if __name__ == '__main__':
    main()
