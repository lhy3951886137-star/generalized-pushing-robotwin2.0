"""CPU interface/backward checks only; not policy training or a task score."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from pointworld_robotwin_train.pointcloud_flow import FlowConfig, PointCloudFlow
from pointworld_robotwin_train.command_episode import audit_episode, chunk
from pointworld_robotwin_train.train_pointcloud_flow import FlowTrainer, ResidentEpisodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = PointCloudFlow(FlowConfig(width=64, layers=2, heads=4, integration_steps=3))
    batch, points, goals = 2, torch.randn(2, 24, 3), torch.randn(2, 16, 3)
    masks = torch.ones(batch, 24, dtype=torch.bool)
    masks[:, -4:] = False
    goal_masks = torch.ones(batch, 16, dtype=torch.bool)
    tips, targets = torch.randn(batch, 3), torch.randn(batch, 6, 3)
    valid = torch.tensor([[True]*6, [True, True, False, False, False, False]])
    noise, time = torch.randn_like(targets), torch.tensor([.3, .7])
    inputs = (points, masks, goals, goal_masks, tips)
    loss = model.loss(*inputs, targets, valid, noise, time)
    padded = targets.clone()
    padded[~valid] = 1e5
    torch.testing.assert_close(loss, model.loss(*inputs, padded, valid, noise, time), rtol=0, atol=0)
    memory, padding = model.encode(*inputs)
    value = model.vector_field(noise, time, memory, padding)
    permutation = torch.randperm(points.shape[1])
    perm_memory, perm_padding = model.encode(points[:, permutation], masks[:, permutation], goals, goal_masks, tips)
    torch.testing.assert_close(value, model.vector_field(noise, time, perm_memory, perm_padding), atol=2e-6, rtol=2e-5)
    changed = points.clone()
    changed[~masks] = 1000.
    masked_memory, masked_padding = model.encode(changed, masks, goals, goal_masks, tips)
    torch.testing.assert_close(value, model.vector_field(noise, time, masked_memory, masked_padding), atol=2e-6, rtol=2e-5)
    changed_goal, changed_padding = model.encode(points, masks, goals+.5, goal_masks, tips)
    assert (value-model.vector_field(noise, time, changed_goal, changed_padding)).abs().max() > 1e-5
    before = {k: v.detach().clone() for k, v in model.point_encoder.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert any(not torch.equal(before[k], v) for k, v in model.point_encoder.state_dict().items())
    candidates = model.sample(*inputs, count=4, generator=torch.Generator().manual_seed(3))
    assert candidates.shape == (2, 4, 6, 3) and torch.isfinite(candidates).all()
    assert not torch.equal(candidates[:, 0], candidates[:, 1])
    batch_data = dict(points=points, point_mask=masks, goal_points=goals, goal_mask=goal_masks,
                      tip=tips, targets=targets, action_mask=valid)
    engine = FlowTrainer(model)
    engine.update(batch_data)
    import copy
    engine_state = copy.deepcopy(engine.state_dict())
    rng_state = torch.get_rng_state()
    resumed = FlowTrainer(PointCloudFlow(model.config))
    resumed.load_state_dict(engine_state)
    torch.set_rng_state(rng_state)
    metrics_a = engine.update(batch_data)
    torch.set_rng_state(rng_state)
    metrics_b = resumed.update(batch_data)
    assert metrics_a == metrics_b
    for key, value in engine.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], atol=0, rtol=0)
    for key, value in engine.ema.state_dict().items():
        torch.testing.assert_close(value, resumed.ema.state_dict()[key], atol=0, rtol=0)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'interface.pt'
        torch.save(model.state_dict(), path)
        restored = PointCloudFlow(model.config)
        restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key], atol=0, rtol=0)
        contract = dict(coarse_delta=.020, fine_delta=.010, final_delta=.006)
        data = dict(seed=np.array(76000000), success=np.array(True),
                    metadata_json=np.array(json.dumps(dict(schema='live_command_episode_v1',
                        label_source='live_simulator', interpolated_labels=False, contract=contract))),
                    points=np.ones((4, 8, 3), np.float32), point_mask=np.ones((4, 8), bool),
                    tips=np.zeros((4, 3)), commands=np.zeros((3, 3)),
                    planned_origins=np.zeros((3, 3)), command_step_limits=np.full(3, .006),
                    poses=np.broadcast_to(np.eye(4), (4, 1, 4, 4)), coverage=np.array([.83, .85, .88, .91]),
                    goal_points=np.ones((8, 3)), executed_frames=np.ones(3, int),
                    prefix_end=np.array([False, False, True]), prefix_observed_coverage=np.array([.83]))
        episode = Path(folder)/'synthetic-interface.npz'
        np.savez_compressed(episode, **data)
        audit_episode(episode, contract)
        resident = ResidentEpisodes([episode])
        assert resident.episodes[0]['decision_indices'].tolist() == [0]
        sample = chunk(data, 2)
        assert sample['action_mask'].sum() == 1 and 'poses' not in sample and 'coverage' not in sample
        rejected = []
        for label, changes in [('protected_seed', {'seed': np.array(510000)}),
                                ('wrong_prefix', {'prefix_observed_coverage': np.array([.7])}),
                                ('step_cap', {'commands': np.full((3, 3), .03)}),
                                ('false_success', {'coverage': np.zeros(4)}),
                                ('legacy_labels', {'metadata_json': np.array('{}')})]:
            invalid = dict(data, **changes)
            # A complete non-final six-command prefix cannot be shortened.
            if label == 'wrong_prefix':
                invalid['prefix_end'] = np.array([True, False, True])
                invalid['prefix_observed_coverage'] = np.array([.7, .83])
            np.savez_compressed(episode, **invalid)
            try:
                audit_episode(episode, contract)
            except ValueError:
                rejected.append(label)
            else:
                raise AssertionError(f'Accepted {label}')
    default_parameters = sum(p.numel() for p in PointCloudFlow().parameters())
    result = dict(passed=True, scope='synthetic_CPU_interface_only_no_task_score_no_saved_policy_weights',
                  padded_target_invariance=True, point_permutation_invariance=True,
                  padded_point_invariance=True, goal_conditioning=True,
                  point_encoder_backward=True, finite_gradients=True,
                  sample_shape=list(candidates.shape), checkpoint_roundtrip=True,
                  optimizer_ema_rng_resume_exact=True,
                  policy_samples_only_actual_replanning_boundaries=True,
                  rejected_invalid_episodes=rejected, default_parameters=default_parameters)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
