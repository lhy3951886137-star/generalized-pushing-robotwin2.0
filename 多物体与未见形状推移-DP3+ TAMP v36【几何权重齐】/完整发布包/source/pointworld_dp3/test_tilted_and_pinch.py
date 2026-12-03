"""Test Tilted-Wrist Horizontal Snowplow Pull (`q = q_x(pi + pitch) * q_z(pi/2)`) on ALL 7 SHAPES at y=+0.12!
  - Local +Z (fingertips) -> (0, +sin(p), -cos(p)): reaches +90mm further in +Y (up to y=+0.23m)!
  - Local +Y (finger opening) -> (-1, 0, 0): both fingers spread horizontally along world X (50mm wide blade!),
    at identical (y, z) height!
"""
from pathlib import Path
import numpy as np
from pointworld_dp3.rollout import Context


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_tilt_blade(pitch_rad, yaw_blade=0.0):
    """Quaternion for R_x(pi + pitch_rad) * R_z(yaw_blade).
    At yaw_blade=pi/2: fingers open along world X (horizontal blade!), fingertip tilts toward world +Y by pitch_rad.
    At yaw_blade=0, pitch_rad=0: exact standard vertical pusher quaternion [0, 1, 0, 0]!
    """
    qx = np.array([np.cos(0.5 * (np.pi + pitch_rad)), np.sin(0.5 * (np.pi + pitch_rad)), 0.0, 0.0], dtype=np.float64)
    qz = np.array([np.cos(0.5 * yaw_blade), 0.0, 0.0, np.sin(0.5 * yaw_blade)], dtype=np.float64)
    return _quat_mul(qx, qz)


def _hand_pos_for_tip(tip_xyz, pitch_rad, finger_len):
    return np.asarray(tip_xyz, np.float64) + np.array([0.0, -finger_len * np.sin(pitch_rad), finger_len * np.cos(pitch_rad)])


def _actual_tip(env):
    hand = env.articulation.get_links()[env.hand_index]
    T = hand.get_entity_pose().to_transformation_matrix()
    return T[:3, 3] + T[:3, 2] * env.finger_length


def move_blade(env, target_xyz, p0, p1, y0, y1, dur=0.25, finger=0.0):
    import sapien

    root_inv = env.articulation.get_root_pose().inv()
    joints = env.articulation.get_active_joints()
    dt = float(env.scene.get_timestep())
    start = _actual_tip(env).copy()
    target_xyz = np.asarray(target_xyz, np.float64)
    n = max(1, int(round(dur / dt)))
    qpos = env.articulation.get_qpos().copy()
    for i in range(n):
        a = (i + 1) / n
        tip = start + (target_xyz - start) * a
        pr = p0 + (p1 - p0) * a
        yr = y0 + (y1 - y0) * a
        hp = _hand_pos_for_tip(tip, pr, env.finger_length)
        q, ok, _ = env.pin.compute_inverse_kinematics(
            env.hand_index, root_inv * sapien.Pose(hp, _quat_tilt_blade(pr, yr)),
            initial_qpos=qpos, active_qmask=env.active_mask, max_iterations=120, eps=1e-4,
        )
        if not ok:
            return False
        for j, jnt in enumerate(joints):
            if env.active_mask[j]:
                jnt.set_drive_target(float(q[j]))
            elif 'finger' in jnt.name:
                jnt.set_drive_target(float(finger))
            else:
                jnt.set_drive_target(0.0)
        qpos = q
        env._physics(1)
    return True


def main():
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.geometry import Pose

    root = Path.home() / 'pointworld-robotwin' / 'dp3-dagger-v2-20261125'
    ctx = Context(root, Path.home() / 'RoboTwin', policy=None, samples=16)

    for sh in ['T', 'L', 'cross', 'rectangle', 'square', 'triangle', 'pentagon']:
        geom = Geometry(sh)
        env = ctx.factory()
        env.layout = [(sh, np.array([0.02, 0.12]), 0.35)]
        env.rng = np.random.default_rng(42)
        env.views = 2
        env.has_targets = False
        try:
            env.setup(ctx.robotwin, 42)
            env.position_pusher(np.array([0.02, 0.02]))
            sp = Pose(np.array([0.02, 0.12]), 0.35)
            wpoly = sp.world(geom.polygon)
            y_back = float(wpoly[:, 1].max())
            # X-centroid of back half of object so we push squarely through COM!
            x_push = float(sp.xy[0])
            pre_y = min(y_back + 0.022, 0.228)
            end_y = 0.045
            pitch = np.deg2rad(38.0)
            yb = 0.5 * np.pi
            ok = move_blade(env, [0.02, 0.02, 0.850], 0.0, pitch, 0.0, yb, dur=0.25, finger=0.024)
            ok = ok and move_blade(env, [x_push, pre_y, 0.850], pitch, pitch, yb, yb, dur=0.30, finger=0.024)
            ok = ok and move_blade(env, [x_push, pre_y, 0.755], pitch, pitch, yb, yb, dur=0.22, finger=0.024)
            ok = ok and move_blade(env, [0.01, end_y, 0.755], pitch, 0.0, yb, yb, dur=0.45, finger=0.024)
            ok = ok and move_blade(env, [0.01, end_y, 0.850], 0.0, 0.0, yb, 0.0, dur=0.25, finger=0.0)
            env.settle()
            m = env.poses()[0]
            pull_mm = (0.12 - float(m[1, 3])) * 1000.0
            print(
                f'SNOWPLOW {sh:10s}: y_back={y_back:+.3f} pre_y={pre_y:+.3f} ok={str(ok):5s} '
                f'| y:+0.120->{m[1,3]:+.3f} (pull={pull_mm:+5.1f}mm) z={m[2,3]:.3f}',
                flush=True,
            )
        finally:
            env.close_env()


if __name__ == '__main__':
    main()
