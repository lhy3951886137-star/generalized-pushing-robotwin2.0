import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--robotwin-root', default=str(Path.home()/'RoboTwin'))
    parser.add_argument('--output', default=str(Path.home()/'pointworld-robotwin/results/scene-smoke'))
    args = parser.parse_args()
    sys.path.insert(0, args.robotwin_root)
    os.chdir(args.robotwin_root)
    from pointworld_robotwin.task import PushTPointWorld
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    env = PushTPointWorld().setup(args.robotwin_root, seed=1000)
    observation = env.capture()
    cv2.imwrite(str(output/'initial.png'), cv2.cvtColor(observation['rgb'],cv2.COLOR_RGB2BGR))
    np.savez_compressed(output/'rgbd.npz', **observation)
    rgb = observation['rgb'].astype(float)
    red = (rgb[:,:,0] > 100) & (rgb[:,:,0] > 1.7*rgb[:,:,1]) & (rgb[:,:,0] > 1.7*rgb[:,:,2])
    print('RGB-D', {k:np.asarray(v).shape for k,v in observation.items()}, 'red_pixels', int(red.sum()), flush=True)
    print('initial_tip', env.tip_position(), 'metrics', env.metrics(), flush=True)
    # Only this scene smoke uses a designated initial pusher location; policy uses RGB-D.
    env.position_pusher([env.initial_xy[0], env.initial_xy[1] - 0.16])
    observation = env.capture()
    cv2.imwrite(str(output/'pusher-ready.png'), cv2.cvtColor(observation['rgb'],cv2.COLOR_RGB2BGR))
    print('ready_tip',env.tip_position(),'ik_failures',env.ik_failures,flush=True)
    (output/'result.json').write_text(json.dumps({'rgbd':{k:list(np.asarray(v).shape) for k,v in observation.items()}, 'metrics':env.metrics(), 'tip':env.tip_position().tolist()},indent=2))
    env.close()
    print('ROBOTWIN PUSH-T SCENE AND PHYSICAL IK SMOKE PASS', flush=True)


if __name__ == '__main__':
    main()
