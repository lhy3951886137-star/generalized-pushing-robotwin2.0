"""Single-recipe pilot training, gated on real physical evidence and episode audit."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from pointworld_robotwin_train.aligned_pilot_gate import require_pilot
from pointworld_robotwin_train.command_episode import chunk
from pointworld_robotwin_train.pointcloud_flow import FlowConfig, PointCloudFlow


RECIPE = dict(steps=20000, batch_size=64, learning_rate=3e-4, minimum_lr=1e-5,
              warmup=500, ema=.999, weight_decay=.01, precision_fraction=.5,
              validation_every=250, validation_states=128, seed=732,
              state_sampling='initial_and_actual_prefix_boundaries_only',
              precision_loss_weight=2., precision_observed_coverage=.80,
              archive_every=2000, action_diagnostics_every=2000)


class ResidentEpisodes:
    """Load only policy observations/actions; factual simulator poses stay in audit."""
    def __init__(self, paths):
        self.episodes = []
        self.precision = []
        self.coarse = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                episode = {k: data[k].copy() for k in ('points', 'point_mask', 'tips', 'commands', 'goal_points')}
                # The student observes again after its3/6-command prefix settles.
                # Keep intermediate live frames for audit/chunk labels; do not
                # train the policy as if it replanned after every physical command.
                decisions = np.r_[0, np.flatnonzero(data['prefix_end'])[:-1]+1]
                episode['decision_indices'] = decisions
                # Use the controller's recorded RGB-D phase, not simulator pose.
                lengths = np.diff(np.r_[0, np.flatnonzero(data['prefix_end'])+1])
                precision = (data['prefix_observed_coverage'] >= .80) | (lengths == 3)
                episode['precision_flags'] = precision
                episode['prefix_lengths'] = lengths
            index = len(self.episodes)
            self.episodes.append(episode)
            self.precision.extend((index, int(i)) for i in decisions[precision])
            self.coarse.extend((index, int(i)) for i in decisions[~precision])

    def batch(self, size, rng, device, precision=False, phase=None, weighted=True):
        rows = []
        for i in range(size):
            pool = self.precision if phase == 'precision' else self.coarse if phase == 'coarse' else None
            if phase is not None and not pool:
                raise ValueError(f'No held-out {phase} decision states')
            if pool or precision and i < size//2 and self.precision:
                pool = pool or self.precision
                episode, state = pool[int(rng.integers(len(pool)))]
            else:
                episode = int(rng.integers(len(self.episodes)))
                decisions = self.episodes[episode]['decision_indices']
                state = int(decisions[int(rng.integers(len(decisions)))])
            source = self.episodes[episode]
            row = chunk(source, state)
            decision = int(np.searchsorted(source['decision_indices'], state))
            if weighted:
                row['sample_weight'] = np.float32(RECIPE['precision_loss_weight'] if source['precision_flags'][decision] else 1.)
            rows.append(row)
        arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        arrays['goal_mask'] = np.ones(arrays['goal_points'].shape[:2], bool)
        values = {}
        for key, value in arrays.items():
            values[key] = torch.as_tensor(value, device=device, dtype=torch.bool if key.endswith('mask') else torch.float32)
        return values


class FlowTrainer:
    def __init__(self, model, recipe=None):
        self.model = model
        self.ema = copy.deepcopy(model).eval().requires_grad_(False)
        self.recipe = dict(RECIPE if recipe is None else recipe)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=self.recipe['learning_rate'],
                                            weight_decay=self.recipe['weight_decay'])
        self.step = 0

    def update(self, batch):
        next_step = self.step+1
        warmup = min(1., next_step/self.recipe['warmup'])
        phase = max(0., (next_step-self.recipe['warmup'])/(self.recipe['steps']-self.recipe['warmup']))
        rate = warmup*(self.recipe['minimum_lr'] + .5*(self.recipe['learning_rate']-self.recipe['minimum_lr'])*(1+math.cos(math.pi*phase)))
        for group in self.optimizer.param_groups:
            group['lr'] = rate
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.model.loss(**batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite Flow loss')
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        if not torch.isfinite(gradient):
            raise RuntimeError('Nonfinite Flow gradient')
        self.optimizer.step()
        with torch.no_grad():
            for average, value in zip(self.ema.parameters(), self.model.parameters()):
                average.lerp_(value, 1-self.recipe['ema'])
        self.step = next_step
        return dict(step=self.step, loss=float(loss.detach()), gradient_norm=float(gradient), learning_rate=rate)

    def state_dict(self):
        return dict(model=self.model.state_dict(), ema=self.ema.state_dict(), optimizer=self.optimizer.state_dict(),
                    step=self.step, config=self.model.config_dict(), recipe=self.recipe)

    def load_state_dict(self, state):
        if state['recipe'] != self.recipe or state['config'] != self.model.config_dict():
            raise ValueError('Changed recipe or architecture on resume')
        self.model.load_state_dict(state['model']);self.ema.load_state_dict(state['ema'])
        self.optimizer.load_state_dict(state['optimizer']);self.step=int(state['step'])


@torch.no_grad()
def validate(model, episodes, device):
    # Fixed episode/state/noise samples make checkpoint comparisons repeatable.
    rng = np.random.default_rng(1701)
    generator = torch.Generator(device=device).manual_seed(1701)
    losses = []
    for _ in range(4):
        batch = episodes.batch(32, rng, device, weighted=False)
        noise = torch.randn(batch['targets'].shape, device=device, generator=generator)
        time_values = torch.rand(32, device=device, generator=generator)
        losses.append(float(model.loss(**batch, noise=noise, time=time_values)))
    result = {'flow_loss': float(np.mean(losses))}
    for phase in ('coarse', 'precision'):
        batch = episodes.batch(32, rng, device, phase=phase, weighted=False)
        noise = torch.randn(batch['targets'].shape, device=device, generator=generator)
        times = torch.rand(32, device=device, generator=generator)
        result[phase+'_flow_loss'] = float(model.loss(**batch, noise=noise, time=times))
    result['selection_loss'] = .5*(result['coarse_flow_loss']+result['precision_flow_loss'])
    return result


@torch.no_grad()
def action_diagnostics(model, episodes, device):
    from pointworld_robotwin_train.flow_selection import modal_medoid, diversity
    result = {}
    for phase in ('coarse', 'precision'):
        batch = episodes.batch(16, np.random.default_rng(1702), device, phase=phase, weighted=False)
        candidates = model.sample(batch['points'], batch['point_mask'], batch['goal_points'],
                                  batch['goal_mask'], batch['tip'], count=24,
                                  generator=torch.Generator(device=device).manual_seed(1702)).cpu().numpy()
        target = batch['targets'].cpu().numpy();mask = batch['action_mask'].cpu().numpy()
        errors, best, spreads = [], [], []
        for paths, actual, valid in zip(candidates, target, mask):
            n = min(3 if phase == 'precision' else 6, int(valid.sum()))
            winner = modal_medoid(paths[:, :n], np.ones(24, bool), .006 if phase == 'precision' else .012)
            distances = np.linalg.norm(paths[:, :n]-actual[None, :n], axis=-1).mean(-1)*1000
            errors.append(float(distances[winner]));best.append(float(distances.min()))
            spreads.append(diversity(paths[:, :n])['pairwise_rms_m']*1000)
        result[phase] = dict(states=16, candidates_per_state=24, integration_steps=model.config.integration_steps,
                             modal_action_error_mm=float(np.mean(errors)), best_of24_action_error_mm=float(np.mean(best)),
                             candidate_pairwise_rms_mm=float(np.mean(spreads)),
                             note='offline stochastic label distance; not closed-loop success or proof of multimodality')
    return result


def save(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary);temporary.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    # No GPU allocation or model construction before all real-data gates pass.
    audit=require_pilot(a.manifest)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'pilot-audit.json').write_text(json.dumps(audit,indent=2))
    if a.audit_only:
        print(json.dumps({k:v for k,v in audit.items() if k not in ('train','validation')}));return
    if a.device.startswith('cuda') and os.environ.get('CUDA_VISIBLE_DEVICES') not in ('3','6'):
        raise ValueError('Select exactly one authorized physical GPU3 or6 before training')
    device=torch.device(a.device)
    torch.manual_seed(RECIPE['seed']);rng=np.random.default_rng(RECIPE['seed'])
    train=ResidentEpisodes(audit['train']);validation=ResidentEpisodes(audit['validation'])
    trainer=FlowTrainer(PointCloudFlow().to(device))
    best=float('inf');last=a.output/'last.pt'
    if last.exists() and not a.resume:
        raise ValueError('Existing run requires explicit --resume')
    if a.resume:
        state=torch.load(last,map_location=device,weights_only=False)
        if state['manifest_sha256']!=audit['manifest_sha256']:
            raise ValueError('Pilot manifest changed on resume')
        trainer.load_state_dict(state);best=state['best_validation'];rng.bit_generator.state=state['numpy_rng']
        torch.set_rng_state(state['torch_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state(state['cuda_rng'].cpu(),device)
    (a.output/'sampling.json').write_text(json.dumps(dict(train_episodes=len(train.episodes),validation_episodes=len(validation.episodes),
        train_precision_states=len(train.precision),train_coarse_states=len(train.coarse),
        validation_precision_states=len(validation.precision),validation_coarse_states=len(validation.coarse),recipe=RECIPE),indent=2))
    (a.output/'state').write_text('training_3d_pointcloud_six_command_flow\n')
    started=time.monotonic()
    with (a.output/'updates.jsonl').open('a') as stream:
        while trainer.step<RECIPE['steps']:
            metrics=trainer.update(train.batch(RECIPE['batch_size'],rng,device,precision=True))
            if trainer.step<=5 or trainer.step%25==0:
                metrics['seconds']=time.monotonic()-started
                stream.write(json.dumps(metrics)+'\n');stream.flush()
                print('FLOW_UPDATE',json.dumps(metrics),flush=True)
            if trainer.step%RECIPE['validation_every']==0 or trainer.step==RECIPE['steps']:
                validation_metrics=validate(trainer.ema,validation,device)
                value=validation_metrics['selection_loss']
                if trainer.step%RECIPE['action_diagnostics_every']==0:
                    validation_metrics['action_diagnostics']=action_diagnostics(trainer.ema,validation,device)
                with (a.output/'validation.jsonl').open('a') as validation_stream:
                    validation_stream.write(json.dumps(dict(step=trainer.step,**validation_metrics))+'\n')
                improved=value<best;best=min(best,value)
                state=trainer.state_dict()
                state.update(best_validation=best,validation=value,manifest_sha256=audit['manifest_sha256'],
                             contract=audit['contract'],numpy_rng=rng.bit_generator.state,
                             torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                             policy_inputs=['present_RGBD_points','tip','known_goal_cloud'],
                             formal_task_score=None)
                save(last,state)
                if improved:save(a.output/'best.pt',state)
                if trainer.step%RECIPE['archive_every']==0:save(a.output/f'checkpoint-{trainer.step:06d}.pt',state)
                print('FLOW_VALIDATION',trainer.step,value,flush=True)
    (a.output/'state').write_text('trained_requires_original20_closed_loop_evaluation\n')


if __name__=='__main__':main()
