"""Verify collision-aware airborne movement over a tabletop shape."""
import json
from pathlib import Path
import numpy as np

from pointworld_robotwin.perception import GripperSurface
from pointworld_robotwin_train.counterfactual import factory,observe_training
from pointworld_robotwin_train.transfers import LiftTransfer


def main():
    root = Path.home()/'RoboTwin'
    results = Path.home()/'pointworld-robotwin/results/counterfactual-transfer-check'
    create = factory(root,results,['T'])
    env = create()
    rng = np.random.default_rng(400003)
    env.layout,env.rng,env.views = [('T',np.array([0.,-.03]),.12)],rng,2
    try:
        env.setup(root,400003)
        env.position_pusher([-.07,-.15])
        if not env.move_tip([-.07,-.15,.83],.3):
            raise RuntimeError('Unable to reach the elevated start pose')
        gripper = GripperSurface(root/'assets/embodiments/franka-panda/panda.urdf',points_per_link=95)
        observation = observe_training(env,gripper,rng)
        before = env.poses()[0,:3,3]
        transfer = LiftTransfer(env,root)
        target = np.array([.045,.06,.83])
        success = transfer.run(target,observation['points'][observation['labels']==0])
        after = env.poses()[0,:3,3]
        position_error = float(np.linalg.norm(env.tip_position()-target))
        displacement = float(np.linalg.norm(after-before))
        result = dict(success=success,status=transfer.last_status,planning_s=transfer.last_seconds,endpoint_error_mm=position_error*1000,
                      object_motion_mm=displacement*1000)
        (results/'summary.json').write_text(json.dumps(result,indent=2))
        print('AIRBORNE',json.dumps(result),flush=True)
        if success and (position_error>.009 or displacement>.001):
            raise RuntimeError('Airborne transfer changed the object or missed the endpoint')
    finally:
        env.close()


if __name__=='__main__':
    main()
