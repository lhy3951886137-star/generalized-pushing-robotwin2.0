"""CPU preflight checks before touching any GPU or simulator."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from pointworld_dp3.common import (
    CODEX_DEV16, HELD_OUT, ORDER, PROFILE, PROTECTED, PURPOSES, SEED_BLOCKS, TRAIN_SHAPES, atomic, seed_for,
)
from pointworld_dp3.features import (
    HORIZON, STATE_DIM, Memory, decode_chunk, encode_chunk, legalize, make_sample, modal_order, phase, rotation,
)
from pointworld_dp3.safety_shield import (
    bystander_near_active,
    geometric_bystander_collision,
    swept_object_bystander_collision,
)
from pointworld_dp3.multi_object import choose_next_object


def check_seeds():
    for block in SEED_BLOCKS.values():
        seen = set()

        def take(values):
            values = set(values)
            assert not values & seen and not values & PROTECTED and not values & set(CODEX_DEV16)
            assert all(block <= v < block + 2000000 for v in values)
            seen.update(values)

        for shape in ORDER:
            for purpose in PURPOSES:
                if purpose == 'multi_object':
                    continue
                if purpose == 'dagger':
                    for index in (1, 2, 3, 4):
                        take(seed_for(block, purpose, shape, k, index) for k in range(0, 10000, 37))
                else:
                    take(seed_for(block, purpose, shape, k) for k in range(0, 1000 if purpose != 'demos' else 10000, 13))
        for n_obj in (2, 3):
            take(seed_for(block, 'multi_object', 'T', k, n_obj) for k in range(20))
    assert len(set(SEED_BLOCKS.values())) == len(SEED_BLOCKS)
    return True


def check_contract(shapes, cases=12):
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.control_contract import contract
    from pointworld_robotwin_v2.geometry import Pose
    from pointworld_robotwin_v2.mppi import MPPI
    rng = np.random.default_rng(5)
    control = contract(PROFILE)
    prefixes = set()
    for shape in shapes:
        geometry = Geometry(shape)
        for _ in range(cases):
            goal = Pose(rng.uniform([-.05, .0], [.05, .09]), float(rng.uniform(-np.pi, np.pi)))
            near = rng.random() < .6
            pose = Pose(goal.xy + rng.normal(size=2) * (.008 if near else .06),
                        float(goal.yaw + rng.normal() * (.06 if near else .8)))
            tip = np.r_[pose.xy + rng.uniform(-.12, .12, 2), .755]
            observed = np.column_stack([pose.world(geometry.samples[::7]), np.full(len(geometry.samples[::7]), .7705)])

            class Static:
                def predict(self, paths, current):
                    return np.broadcast_to(observed, (len(paths), paths.shape[1], *observed.shape)).copy()

            planner = MPPI(Static(), goal, 3, lambda paths: np.zeros(len(paths)), samples=24, iterations=2, horizon=20,
                           contact_weight=0., precision=True, geometry=geometry, control_profile=PROFILE)
            _, _, info = planner.plan(tip, observed, pose)
            mine = phase(geometry, goal, pose, control)
            assert mine['commands'] == info['execution_commands'] and mine['fine'] == info['precision_phase']
            assert abs(mine['coverage'] - info['observed_coverage']) < 1e-12
            assert abs(mine['fine_step'] - planner.fine_step) < 1e-12
            prefixes.add(mine['commands'])
    assert prefixes == {3, 6}, prefixes
    return True


def check_se2_invariance(shapes):
    """Exact SE(2) invariance of cloud, goal, target AND state (including 1-step history!) in interior."""
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.control_contract import contract
    from pointworld_robotwin_v2.geometry import Pose
    rng = np.random.default_rng(11)
    control = contract(PROFILE)
    for shape in shapes:
        geometry = Geometry(shape)
        # Keep both original and transformed poses in table interior so wall clearances are also 1.0
        pose_prev = Pose(np.array([-.02, -.05]), .2)
        tip_prev = np.array([-.04, -.12, .755])
        pose = Pose(np.array([-.01, -.04]), .35)
        goal = Pose(np.array([.02, .04]), -.25)
        tip = np.array([-.03, -.10, .755])
        points = np.column_stack([pose.world(geometry.samples[::5]), np.full(len(geometry.samples[::5]), .7705)])
        commands = tip + np.cumsum(rng.normal(size=(6, 3)) * [.01, .01, .002], 0)

        angle, shift = 1.1, np.array([.02, -.015])
        turn = rotation(angle)
        move = lambda xyz: np.column_stack([xyz[:, :2] @ turn.T + shift, xyz[:, 2]])
        pose_prev2 = Pose(turn @ pose_prev.xy + shift, pose_prev.yaw + angle)
        pose2 = Pose(turn @ pose.xy + shift, pose.yaw + angle)
        goal2 = Pose(turn @ goal.xy + shift, goal.yaw + angle)
        rows = []
        for pp, tp, p, g, t, pts, cmd in (
            (pose_prev, tip_prev, pose, goal, tip, points, commands),
            (pose_prev2, move(tip_prev[None])[0], pose2, goal2, move(tip[None])[0], move(points), move(commands)),
        ):
            memory = Memory(geometry.symmetry)
            info0 = phase(geometry, g, pp, control)
            memory.update(tp, pp, info0['coverage'], info0['yaw_error'])
            info = phase(geometry, g, p, control)
            memory.update(t, p, info['coverage'], info['yaw_error'])
            rows.append(make_sample(geometry, g, p, t, pts, info, memory, np.random.default_rng(1), cmd))
            decoded = decode_chunk(rows[-1]['target'][rows[-1]['mask']], t, p, info['fine'])
            np.testing.assert_allclose(decoded, cmd[:rows[-1]['mask'].sum()], atol=2e-6)
        for key in ('cloud', 'goal', 'target'):
            np.testing.assert_allclose(rows[0][key], rows[1][key], atol=2e-6)
        # All 28 core features (including 1-step history!) are strictly SE(2)-invariant
        np.testing.assert_allclose(rows[0]['state'][:28], rows[1]['state'][:28], atol=2e-5)
        assert rows[0]['state'].shape == (STATE_DIM,) and np.isfinite(rows[0]['state']).all()
    return True


def check_policy():
    from pointworld_dp3.policy import ChunkPolicy, PolicyConfig
    torch.manual_seed(3)
    model = ChunkPolicy(PolicyConfig())
    batch = dict(
        cloud=torch.randn(5, 256, 3) * .05,
        goal=torch.randn(5, 256, 3) * .05,
        state=torch.randn(5, STATE_DIM),
        target=torch.randn(5, HORIZON, 3),
        mask=torch.arange(HORIZON)[None] < torch.tensor([6, 3, 6, 3, 6])[:, None],
    )
    noise, times = torch.randn(5, HORIZON, 3), torch.rand(5)
    loss = model.loss(**batch, noise=noise, time=times)
    altered = dict(batch, target=batch['target'].clone())
    altered['target'][1, 3:] = 1e4
    torch.testing.assert_close(loss, model.loss(**altered, noise=noise, time=times))
    loss.backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    model.eval()
    args = (batch['cloud'], batch['goal'], batch['state'], batch['mask'])
    first = model.sample(*args, count=4, generator=torch.Generator().manual_seed(8))
    again = model.sample(*args, count=4, generator=torch.Generator().manual_seed(8))
    torch.testing.assert_close(first, again)
    assert first.shape == (5, 4, HORIZON, 3) and torch.isfinite(first).all() and (first[1, :, 3:] == 0).all()
    # Also verify DP3+ v3 Heun solver + logit-normal t + cumulative endpoint consistency loss
    v3 = ChunkPolicy(PolicyConfig(width=64, depth=2, cloud_points=192, tip_knn=40,
                                  solver='heun', logit_normal_t=True, endpoint_loss_weight=0.20))
    l3 = v3.loss(**batch)
    assert torch.isfinite(l3)
    l3.backward()
    assert all(torch.isfinite(v.grad).all() for v in v3.parameters() if v.grad is not None)
    v3.eval()
    s3 = v3.sample(*args, count=4, generator=torch.Generator().manual_seed(9))
    assert s3.shape == (5, 4, HORIZON, 3) and torch.isfinite(s3).all() and (s3[1, :, 3:] == 0).all()
    return dict(
        parameters_v2=sum(v.numel() for v in model.parameters()),
        parameters_v3=sum(v.numel() for v in ChunkPolicy(PolicyConfig(width=384, depth=6, cloud_points=192, tip_knn=40)).parameters()),
    )


def check_symmetry_augmentation():
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.control_contract import contract
    from pointworld_robotwin_v2.geometry import Pose
    from pointworld_dp3.train import SYMMETRY_ORDER, apply_symmetry_augmentation
    control = contract(PROFILE)
    for s in ORDER:
        assert SYMMETRY_ORDER[ORDER.index(s)] == Geometry(s).symmetry, (s, SYMMETRY_ORDER[ORDER.index(s)], Geometry(s).symmetry)
    for shape, xy in (('square', np.array([.19, .02])), ('cross', np.array([.0, .0])),
                      ('rectangle', np.array([-.19, -.03]))):
        geom = Geometry(shape)
        order = SYMMETRY_ORDER[ORDER.index(shape)]
        assert order == geom.symmetry, (shape, order, geom.symmetry)
        pose0 = Pose(xy, 0.37)
        goal = Pose(xy + np.array([.03, .04]), 0.55)
        tip = np.array([xy[0] - .05, xy[1] - .03, .758])
        pts = np.column_stack([pose0.world(geom.samples[:256]), np.full(256, .771)])
        cmds = np.array([[tip[0] + .01 * i, tip[1] + .015 * i, .756] for i in range(1, 7)])
        mem0 = Memory(geom.symmetry)
        mem0.update(tip - np.array([.01, .005, 0.]), Pose(xy - np.array([.004, .002]), 0.34), .6, .1)
        info0 = phase(geom, goal, pose0, control)
        mem0.update(tip, pose0, info0['coverage'], info0['yaw_error'])
        s0 = make_sample(geom, goal, pose0, tip, pts, info0, mem0, np.random.default_rng(7), cmds)
        alpha = 2.0 * np.pi / order
        pose1 = Pose(xy, 0.37 - alpha)
        mem1 = Memory(geom.symmetry)
        mem1.update(tip - np.array([.01, .005, 0.]), Pose(xy - np.array([.004, .002]), 0.34 - alpha), .6, .1)
        info1 = phase(geom, goal, pose1, control)
        mem1.update(tip, pose1, info1['coverage'], info1['yaw_error'])
        s1 = make_sample(geom, goal, pose1, tip, pts, info1, mem1, np.random.default_rng(7), cmds)
        batch0 = {k: torch.as_tensor(s0[k])[None] for k in ('cloud', 'goal', 'state', 'target', 'mask')}
        found = False
        for gseed in range(200):
            g = torch.Generator().manual_seed(gseed)
            u = float(torch.rand(1, generator=g).item())
            if int(np.floor(u * order)) == 1:
                aug = apply_symmetry_augmentation(batch0, torch.tensor([ORDER.index(shape)]), torch.Generator().manual_seed(gseed))
                found = True
                break
        assert found
        assert np.max(np.abs(aug['state'][0].numpy() - s1['state'])) < 2e-4, (shape, aug['state'][0].numpy() - s1['state'])
        assert np.max(np.abs(aug['target'][0].numpy() - s1['target'])) < 2e-4, shape
        assert np.max(np.abs(aug['cloud'][0].numpy() - s1['cloud'])) < 2e-4, shape
    return True


def check_training_and_merge(folder):
    from pointworld_dp3.dataset import KEYS, load, merge_rollouts
    from pointworld_dp3.rollout import SAMPLE_KEYS, Student
    from pointworld_dp3 import train
    rng = np.random.default_rng(2)
    episodes, count = 64, 4
    for seed in range(episodes):
        row = dict(
            cloud=rng.normal(size=(count, 256, 3)).astype(np.float32) * .05,
            goal=rng.normal(size=(count, 256, 3)).astype(np.float32) * .05,
            state=rng.normal(size=(count, STATE_DIM)).astype(np.float32),
            fine=rng.random(count) < .5,
            coverage=rng.random(count).astype(np.float32),
            stagnant=np.zeros(count, np.int16),
            tip=np.zeros((count, 3), np.float32),
            pose=np.zeros((count, 3), np.float32),
            goal_pose=np.zeros((count, 3), np.float32),
            seed=np.full(count, 900 + seed),
            step=np.arange(1, count + 1, dtype=np.int16),
            shape=np.zeros(count, np.int16),
            label_valid=np.arange(count) != 2,
        )
        row['commands'] = np.where(row['fine'], 3, 6).astype(np.int16)
        row['mask'] = np.arange(HORIZON)[None] < row['commands'][:, None]
        row['target'] = (row['state'][:, None, :3] * row['mask'][..., None]).astype(np.float32)
        trial = folder / 'rollouts' / f'T-{900 + seed}'
        trial.mkdir(parents=True)
        assert set(SAMPLE_KEYS) == set(row)
        np.savez_compressed(trial / 'samples.npz', **row)
        atomic(trial / 'trial.json', dict(seed=900 + seed, status='time_limit', success=False))
    rep = merge_rollouts([folder / 'rollouts'], folder / 'data.npz', 1)
    assert rep['decisions'] == episodes * (count - 1) and rep['dropped_invalid_teacher_prefixes'] == episodes
    data = load([folder / 'data.npz'])
    assert set(data) == set(KEYS) and data['held'].any() and not data['held'].all()
    corpus = train.Corpus(data, torch.device('cpu'))
    from pointworld_dp3.policy import ChunkPolicy, PolicyConfig
    torch.manual_seed(6)
    model = ChunkPolicy(PolicyConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(1)
    probe = corpus.take(corpus.train[:64])
    noise, times = torch.randn(probe['target'].shape), torch.rand(len(probe['state']))
    with torch.no_grad():
        before = float(model.loss(**probe, noise=noise, time=times))
    for _ in range(80):
        optimizer.zero_grad()
        loss = model.loss(**corpus.batch(32, generator, model.config.cloud_points))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = float(model.loss(**probe, noise=noise, time=times))
    assert np.isfinite([before, after]).all() and after < before, (before, after)
    metrics = train.evaluate(model.eval(), corpus)
    assert np.isfinite(metrics['selection_mm'])
    torch.save(dict(config=model.config_dict(), ema=model.state_dict(), step=80), folder / 'policy.pt')
    student = Student(folder / 'policy.pt', samples=8)
    row = {k: data[k][0] for k in ('cloud', 'goal', 'state')}
    chunks = student.chunks(row, 3, torch.Generator().manual_seed(4))
    assert chunks.shape == (8, HORIZON, 3) and np.isfinite(chunks).all() and not chunks[:, 3:].any()
    return dict(fixed_probe_loss_before=before, fixed_probe_loss_after=after)


def check_multi_object_logic():
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.geometry import Pose
    # Geometric bystander shield: path 0 hits bystander at (0.05, 0, 0.76), path 1 is clear, path 2 is high (z=0.82)
    bystander = np.array([[.05, .0, .76], [.06, .0, .76]])
    paths = np.zeros((3, 7, 3), np.float32)
    paths[0, :, :] = [.05, .0, .755]
    paths[1, :, :] = [-.10, .0, .755]
    paths[2, :, :] = [.05, .0, .820]
    blocked = geometric_bystander_collision(paths, [bystander], commands=6)
    assert blocked.tolist() == [True, False, False], blocked
    assert bystander_near_active(np.array([[0., 0., .76]]), [bystander], trigger_radius=.10)
    assert not bystander_near_active(np.array([[-.2, 0., .76]]), [bystander], trigger_radius=.10)
    # Swept-object collision check: pushing square at (0,0) toward bystander at (0.06,0) must be flagged
    sq = Geometry('square')
    p_push = np.zeros((2, 7, 3), np.float32)
    p_push[0, :, 0] = np.linspace(-.055, -.01, 7)  # pushes +x into bystander at x=0.06
    p_push[0, :, 2] = .755
    p_push[1, :, 0] = np.linspace(.055, .01, 7)    # pushes -x away from bystander
    p_push[1, :, 2] = .755
    bys_right = np.array([[.06, .0, .76], [.06, .02, .76], [.06, -.02, .76]])
    swept = swept_object_bystander_collision(p_push, Pose(np.array([0., 0.]), 0.), sq, [bys_right], commands=6)
    assert swept.tolist() == [True, False], swept
    # Escape push: bystander already very close on +x; pushing +x is blocked, pushing -x (away) is allowed
    bys_close = np.array([[.046, .0, .76], [.046, .01, .76]])
    swept_escape = swept_object_bystander_collision(p_push, Pose(np.array([0., 0.]), 0.), sq, [bys_close], commands=6)
    assert swept_escape.tolist() == [True, False], swept_escape
    # Rigid active-object rotational swing check (4A Active-Trajectory Shield core)
    from pointworld_dp3.safety_shield import rigid_active_bystander_penetration
    bar = torch.stack([torch.linspace(-.06, .06, 25), torch.zeros(25)], dim=-1)
    bys_top = torch.tensor([[.05, .025], [.055, .025], [.06, .025], [.055, .030]], dtype=torch.float32)
    ang_in = torch.tensor(0.45)  # +26 deg CCW swings right tip (+0.06, 0) up into y=+0.026 bystander!
    rot_in = torch.tensor([[torch.cos(ang_in), -torch.sin(ang_in)], [torch.sin(ang_in), torch.cos(ang_in)]])
    pen_in, _, th_in, _, _ = rigid_active_bystander_penetration(bar, bar @ rot_in.T, bys_top)
    ang_out = torch.tensor(-0.45)  # CW swings right tip away from bystander
    rot_out = torch.tensor([[torch.cos(ang_out), -torch.sin(ang_out)], [torch.sin(ang_out), torch.cos(ang_out)]])
    pen_out, _, th_out, _, _ = rigid_active_bystander_penetration(bar, bar @ rot_out.T, bys_top)
    assert pen_in and not pen_out and th_in > 20.0 and th_out < -20.0, (pen_in, pen_out, th_in, th_out)
    # Scheduler: object 0's goal is occupied by object 1 -> must pick object 1 first!
    geoms = [Geometry('square'), Geometry('square')]
    poses = [Pose(np.array([-.10, 0.]), 0.), Pose(np.array([.10, 0.]), 0.)]
    targets = [('square', Pose(np.array([.10, 0.]), 0.)), ('square', Pose(np.array([.10, .12]), 0.))]
    first = choose_next_object(poses, geoms, targets, [False, False])
    assert first == 1, f'Expected object 1 (unblocked goal), got {first}'
    # Subgoal planner: obstacle right in center between (-0.14, 0) and (+0.14, 0) must detour around it!
    from pointworld_dp3.subgoal_planner import compute_active_subgoal, find_temporary_parking_pose
    from pointworld_dp3.endgame_collect import sample_endgame_scene
    bys_mid = np.array([[0., 0., .76], [.02, 0., .76], [-.02, 0., .76], [0., .02, .76], [0., -.02, .76]])
    sub_detour, is_fin, wps = compute_active_subgoal(Pose(np.array([-.14, 0.]), 0.), Pose(np.array([.14, 0.]), 0.), sq, [bys_mid])
    assert (not is_fin) and abs(float(sub_detour.xy[1])) > .02, (sub_detour.xy, is_fin, wps)
    # Cross-table long distance (24cm, clear) must chunk into an in-distribution <=10cm subgoal!
    sub_long, is_fin_long, _ = compute_active_subgoal(Pose(np.array([-.12, -.12]), 0.), Pose(np.array([.12, -.12]), 0.4), sq, [])
    assert (not is_fin_long) and np.linalg.norm(sub_long.xy - np.array([-.12, -.12])) <= .105, sub_long.xy
    # NAMO mutual goal-blocking deadlock must find a clear temporary parking pose!
    poses_dead = [Pose(np.array([-.08, -.05]), 0.), Pose(np.array([.08, -.05]), 0.)]
    targets_dead = [('square', Pose(np.array([.08, -.05]), 0.)), ('square', Pose(np.array([-.08, -.05]), 0.))]
    park = find_temporary_parking_pose(0, poses_dead, geoms, targets_dead)
    assert park is not None and np.linalg.norm(park.xy - poses_dead[0].xy) >= .055, park
    # Endgame scene sampler must spawn in [0.73, 0.915]
    _, _, _, _, eg_cov = sample_endgame_scene(np.random.default_rng(11), sq)
    assert .73 <= eg_cov <= .915, eg_cov
    # 3-Layer Contact-Aware Escaper + Viability Barrier + Lateral Entry checks
    from pointworld_dp3.contact_escaper import (
        detect_concave_pockets, limit_surface_rollout, plan_contact_escape_queue, viability_barrier_filter,
    )
    from pointworld_robotwin_v2.mppi import MPPI
    # 1. Oblique Limit-Surface rollout must generate lateral -y drag when pushing obliquely on +x edge
    rect = Geometry('rectangle')
    p_obl = np.array([[.068, .0, .755], [.040, -.020, .755]], dtype=np.float32)
    end_obl = limit_surface_rollout(p_obl, Pose(np.array([0., 0.]), 0.), rect)[-1]
    assert end_obl.xy[0] < -.005 and end_obl.xy[1] < -.001, end_obl.xy
    # 2. Concave pocket detector: T=2, L=1, cross=4, convex shapes=0
    assert len(detect_concave_pockets(Geometry('T'))) == 2
    assert len(detect_concave_pockets(Geometry('L'))) == 1
    assert len(detect_concave_pockets(Geometry('cross'))) == 4
    for cvx in ('rectangle', 'square', 'triangle', 'pentagon'):
        assert len(detect_concave_pockets(Geometry(cvx))) == 0, cvx
    # 3. Viability Barrier must demote +y back-edge overshooting candidate below safe lateral candidate
    vb_paths = np.zeros((2, 7, 3), np.float32)
    vb_paths[0, :, 0] = 0.0
    vb_paths[0, :, 1] = np.linspace(0.035, 0.115, 7)  # pushes +y deeper past y_safe_max!
    vb_paths[0, :, 2] = .755
    vb_paths[1, :, 0] = np.linspace(-0.060, -0.010, 7)  # pushes +x laterally (safe)
    vb_paths[1, :, 1] = 0.105
    vb_paths[1, :, 2] = .755
    vb_ord, vb_cnt = viability_barrier_filter(
        vb_paths, [0, 1], Pose(np.array([0., .105]), 0.), Pose(np.array([.06, .100]), 0.), sq, commands=6,
    )
    assert vb_cnt == 1 and vb_ord[0] == 1, (vb_ord, vb_cnt)
    # 4. Lateral Entry Subgoal for back-edge target (goal_y = +0.11) approached straight from front
    sub_lat, is_f_lat, _ = compute_active_subgoal(Pose(np.array([0., -.05]), 0.), Pose(np.array([0., .11]), 0.), sq, [])
    assert (not is_f_lat) and abs(float(sub_lat.xy[0])) >= 0.040, sub_lat.xy
    # 5. Contact Escaper: back-edge trapped T & rectangle must find valid escape plans (incl. concave hook on T)
    class DummyEnv:
        def path_costs(self, arr):
            return np.zeros(len(arr), dtype=np.float32)
    t_geom = Geometry('T')
    t_pose = Pose(np.array([0.0, 0.115]), 0.0)
    t_goal = Pose(np.array([0.0, -0.10]), 0.0)
    t_planner = MPPI(None, t_goal, 7, DummyEnv().path_costs, samples=8, iterations=1, horizon=20,
                     contact_weight=0., precision=True, geometry=t_geom, control_profile=PROFILE)
    q_t, tag_t = plan_contact_escape_queue(
        np.array([0.0, 0.02, 0.755]), t_pose, t_goal, t_goal, t_planner, DummyEnv(), t_geom, mode='back_edge_escape',
    )
    assert q_t is not None and len(q_t) >= 2 and tag_t in ('oblique', 'hook', 'pivot2'), (q_t, tag_t)
    r_pose = Pose(np.array([0.0, 0.115]), 0.0)
    r_planner = MPPI(None, t_goal, 7, DummyEnv().path_costs, samples=8, iterations=1, horizon=20,
                     contact_weight=0., precision=True, geometry=rect, control_profile=PROFILE)
    q_r, tag_r = plan_contact_escape_queue(
        np.array([0.08, 0.11, 0.755]), r_pose, t_goal, t_goal, r_planner, DummyEnv(), rect, mode='back_edge_escape',
    )
    assert q_r is not None and len(q_r) >= 2 and tag_r in ('oblique', 'hook', 'pivot2'), (q_r, tag_r)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    shapes = list(TRAIN_SHAPES) + list(HELD_OUT)
    with tempfile.TemporaryDirectory() as temporary:
        result = dict(
            passed=True,
            CPU_only=True,
            seeds_disjoint_and_unprotected=check_seeds(),
            cadence_matches_frozen_controller=check_contract(shapes),
            se2_invariance_with_history=check_se2_invariance(shapes),
            symmetry_group_augmentation=check_symmetry_augmentation(),
            policy=check_policy(),
            training_and_merge=check_training_and_merge(Path(temporary)),
            multi_object_shield_and_scheduler=check_multi_object_logic(),
            shapes=shapes,
            closed_loop_success=None,
            note='CPU interface/invariance/training checks only; closed-loop results come from simulator runs',
        )
    atomic(a.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
