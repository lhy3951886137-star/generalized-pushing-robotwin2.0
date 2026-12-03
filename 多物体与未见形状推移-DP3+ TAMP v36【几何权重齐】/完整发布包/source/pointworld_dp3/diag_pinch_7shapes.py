"""Fast SAPIEN PhysX diagnostic for ALL 7 shapes:
  1. Why T/cross slipped (print exact chosen chord, finger positions, test table-sliding z=0.753 vs lift z=0.768).
  2. Test back-corner pinch-drag + top-press drag + open-jaw back-hook on square/triangle/pentagon!
"""
from pathlib import Path
import numpy as np
import sapien
from pointworld_dp3.contact_escaper import find_grasp_chords
from pointworld_dp3.rollout import Context
from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose, rotation as rot2d, wrap


def _quat_z(a):
    return np.array([0.0, np.cos(0.5 * a), np.sin(0.5 * a), 0.0], dtype=np.float64)


def run_move(env, target_xyz, yaw0, yaw1, finger, dur=0.25):
    root_inv = env.articulation.get_root_pose().inv()
    joints = env.articulation.get_active_joints()
    dt = float(env.scene.get_timestep())
    start = env.tip_position().copy()
    target_xyz = np.asarray(target_xyz, np.float64)
    n = max(1, int(round(dur / dt)))
    qpos = env.articulation.get_qpos().copy()
    for i in range(n):
        a = (i + 1) / n
        tip = start + (target_xyz - start) * a
        ang = yaw0 + (yaw1 - yaw0) * a
        q, ok, _ = env.pin.compute_inverse_kinematics(
            env.hand_index, root_inv * sapien.Pose(tip + np.array([0., 0., env.finger_length]), _quat_z(ang)),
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


def drive_f(env, val, steps=50):
    for jnt in env.articulation.get_active_joints():
        if 'finger' in jnt.name:
            jnt.set_drive_target(float(val))
    env._physics(steps)


def main():
    root = Path.home() / 'pointworld-robotwin' / 'dp3-dagger-v2-20261125'
    ctx = Context(root, Path.home() / 'RoboTwin', policy=None, samples=16)

    # Test 1: Check actual finger link world coordinates when open (0.04) at yaw_z = 0
    env = ctx.factory()
    env.layout = [('rectangle', np.array([0.0, -0.05]), 0.0)]
    env.rng = np.random.default_rng(1)
    env.views = 2
    env.has_targets = False
    env.setup(ctx.robotwin, 1)
    env.position_pusher(np.array([0.0, 0.05]))
    run_move(env, [0.0, 0.05, 0.85], 0.0, 0.0, 0.04, 0.25)
    drive_f(env, 0.04, 40)
    for lk in env.articulation.get_links():
        if 'finger' in lk.name or 'hand' in lk.name:
            p = lk.get_pose().p
            print(f'LINK {lk.name:20s}: p=({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f})')
    print('TIP :', np.round(env.tip_position(), 4), 'finger_length=', env.finger_length)
    env.close_env()

    # Test 2: Table-sliding pinch-drag (z=0.753, NO LIFT) on T, L, cross, rectangle
    for sh in ['T', 'L', 'cross', 'rectangle']:
        geom = Geometry(sh)
        env = ctx.factory()
        env.layout = [(sh, np.array([0.02, 0.12]), 0.35)]
        env.rng = np.random.default_rng(42)
        env.views = 2
        env.has_targets = False
        try:
            env.setup(ctx.robotwin, 42)
            env.position_pusher(np.array([0.02, 0.03]))
            sp = Pose(np.array([0.02, 0.12]), 0.35)
            ch = find_grasp_chords(sp, geom)[0]
            gxy, gyaw, w = ch
            # Check BOTH yaw0 = wrap(gyaw - pi/2) and wrap(gyaw) to verify exact finger opening axis!
            for tag, y0 in [('gyaw-pi/2', float(wrap(gyaw - 0.5 * np.pi))), ('gyaw', float(wrap(gyaw)))]:
                env.close_env()
                env = ctx.factory()
                env.layout = [(sh, np.array([0.02, 0.12]), 0.35)]
                env.rng = np.random.default_rng(42)
                env.views = 2
                env.has_targets = False
                env.setup(ctx.robotwin, 42)
                env.position_pusher(np.array([0.02, 0.03]))
                if y0 > 0.5 * np.pi:
                    y0 -= np.pi
                elif y0 < -0.5 * np.pi:
                    y0 += np.pi
                dest_gxy = gxy + np.array([-0.02, -0.09])
                ok = run_move(env, [0.02, 0.03, 0.855], 0.0, 0.0, 0.0, 0.18)
                ok = ok and run_move(env, [gxy[0], gxy[1], 0.855], 0.0, y0, 0.04, 0.30)
                drive_f(env, 0.04, 30)
                ok = ok and run_move(env, [gxy[0], gxy[1], 0.753], y0, y0, 0.04, 0.25)
                drive_f(env, 0.0, 60)
                ok = ok and run_move(env, [dest_gxy[0], dest_gxy[1], 0.755], y0, y0, 0.0, 0.45)
                drive_f(env, 0.04, 30)
                run_move(env, [dest_gxy[0], dest_gxy[1], 0.855], y0, 0.0, 0.0, 0.25)
                env.settle()
                m = env.poses()[0]
                print(f'SLIDE {sh:10s} [{tag:9s}] w={w*1000:4.1f}mm gxy=({gxy[0]:+.3f},{gxy[1]:+.3f}) ok={ok} pull={(0.12-m[1,3])*1000:+5.1f}mm', flush=True)
        finally:
            env.close_env()

    # Test 3: Top-down press-drag & back-corner pinch-drag on square, triangle, pentagon
    for sh in ['square', 'triangle', 'pentagon']:
        geom = Geometry(sh)
        sp = Pose(np.array([0.02, 0.12]), 0.35)
        wverts = sp.world(geom.polygon)
        # Back-most vertex (largest y)
        iv = int(np.argmax(wverts[:, 1]))
        v_back = wverts[iv]
        # Direction from back vertex toward center
        to_c = sp.xy - v_back
        to_c = to_c / np.linalg.norm(to_c)
        # Pinch 18mm inward from back vertex, fingers perpendicular to to_c!
        gxy_c = v_back + to_c * 0.022
        perp_ang = float(np.arctan2(to_c[1], to_c[0]) + 0.5 * np.pi)
        for mode in ['corner_pinch', 'top_press']:
            env = ctx.factory()
            env.layout = [(sh, np.array([0.02, 0.12]), 0.35)]
            env.rng = np.random.default_rng(42)
            env.views = 2
            env.has_targets = False
            try:
                env.setup(ctx.robotwin, 42)
                env.position_pusher(np.array([0.02, 0.03]))
                if mode == 'corner_pinch':
                    y0 = float(wrap(perp_ang - 0.5 * np.pi))
                    if y0 > 0.5 * np.pi:
                        y0 -= np.pi
                    elif y0 < -0.5 * np.pi:
                        y0 += np.pi
                    ok = run_move(env, [0.02, 0.03, 0.855], 0.0, 0.0, 0.0, 0.18)
                    ok = ok and run_move(env, [gxy_c[0], gxy_c[1], 0.855], 0.0, y0, 0.04, 0.30)
                    drive_f(env, 0.04, 30)
                    ok = ok and run_move(env, [gxy_c[0], gxy_c[1], 0.753], y0, y0, 0.04, 0.25)
                    drive_f(env, 0.0, 60)
                    ok = ok and run_move(env, [gxy_c[0] - 0.02, gxy_c[1] - 0.09, 0.755], y0, y0 + 0.8, 0.0, 0.45)
                    drive_f(env, 0.04, 30)
                    run_move(env, [gxy_c[0] - 0.02, gxy_c[1] - 0.09, 0.855], y0 + 0.8, 0.0, 0.0, 0.25)
                else:
                    # Press down firmly on top surface (z_top ~ 0.771) with open rubber finger pads (z_cmd=0.766) & drag!
                    ok = run_move(env, [0.02, 0.03, 0.855], 0.0, 0.0, 0.0, 0.18)
                    ok = ok and run_move(env, [0.02, 0.12, 0.820], 0.0, 0.0, 0.025, 0.25)
                    ok = ok and run_move(env, [0.02, 0.12, 0.767], 0.0, 0.0, 0.025, 0.20)
                    ok = ok and run_move(env, [0.00, 0.03, 0.767], 0.0, 0.8, 0.025, 0.45)
                    run_move(env, [0.00, 0.03, 0.855], 0.8, 0.0, 0.0, 0.25)
                env.settle()
                m = env.poses()[0]
                dy = float(np.rad2deg(wrap(np.arctan2(m[1, 0], m[0, 0]) - 0.35)))
                print(f'{mode:13s} {sh:10s}: ok={ok} pull={(0.12-m[1,3])*1000:+5.1f}mm dyaw={dy:+6.1f}deg z={m[2,3]:.3f}', flush=True)
            finally:
                env.close_env()


if __name__ == '__main__':
    main()
