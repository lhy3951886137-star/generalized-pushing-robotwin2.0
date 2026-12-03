"""Live 7-shape SAPIEN PhysX smoke test for `find_grasp_chords` + `execute_top_down_pinch_pull`."""
from pathlib import Path
import numpy as np
from pointworld_dp3.contact_escaper import execute_top_down_pinch_pull, find_grasp_chords
from pointworld_dp3.rollout import Context


def main():
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_v2.geometry import Pose, wrap

    root = Path.home() / 'pointworld-robotwin' / 'dp3-dagger-v2-20261125'
    robotwin = Path.home() / 'RoboTwin'
    ctx = Context(root, robotwin, policy=None, samples=16)
    shapes = ['T', 'L', 'cross', 'rectangle', 'square', 'triangle', 'pentagon']
    for sh in shapes:
        geom = Geometry(sh)
        poly = np.asarray(geom.polygon, np.float64)
        ext = (poly.max(0) - poly.min(0)) * 1000.0
        env = ctx.factory()
        env.layout = [(sh, np.array([0.02, 0.12]), 0.35)]
        env.rng = np.random.default_rng(42)
        env.views = 2
        env.has_targets = False
        try:
            env.setup(ctx.robotwin, 42)
            env.position_pusher(np.array([0.02, 0.03]))
            start_pose = Pose(np.array([0.02, 0.12]), 0.35)
            dest_xy = np.array([0.00, 0.03])
            dest_yaw = 0.35 + np.deg2rad(60.0)
            chords = find_grasp_chords(start_pose, geom)
            w_mm = chords[0][2] * 1000.0 if chords else -1.0
            cmds, ok = execute_top_down_pinch_pull(env, start_pose, dest_xy, dest_yaw, geom)
            m = env.poses()[0]
            end_xy = m[:2, 3]
            end_yaw = float(np.arctan2(m[1, 0], m[0, 0]))
            dyaw_deg = float(np.rad2deg(wrap(end_yaw - 0.35)))
            pull_mm = (0.12 - float(end_xy[1])) * 1000.0
            print(
                f'{sh:10s}: ext=({ext[0]:4.1f},{ext[1]:4.1f})mm n_ch={len(chords)} w={w_mm:5.1f}mm '
                f'ok={str(ok):5s} | y:+0.120->{end_xy[1]:+.3f} (pull={pull_mm:+5.1f}mm) '
                f'| dyaw={dyaw_deg:+6.1f}deg | z={m[2, 3]:.3f}',
                flush=True,
            )
        finally:
            env.close_env()


if __name__ == '__main__':
    main()
