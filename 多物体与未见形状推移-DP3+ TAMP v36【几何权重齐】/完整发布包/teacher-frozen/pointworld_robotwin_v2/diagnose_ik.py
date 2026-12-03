"""Read-only IK audit at a physically initialized pushing configuration."""
import json
import os
import sys
from pathlib import Path
import numpy as np

root=Path.home()/'RoboTwin'
sys.path.insert(0,str(root)); os.chdir(root)
from pointworld_robotwin_v2.task import PushTTask
from pointworld_robotwin_v2.observation import observe
from pointworld_robotwin_v2.geometry import PoseEstimator,Pose
from pointworld_robotwin_v2.mppi import MPPI

env=PushTTask().setup(str(root),1000)
scene=observe(env.capture_multi(),1800)
obj=scene['points'][scene['object_mask']]
env.position_pusher([float(np.median(obj[:,0])),float(obj[:,1].min()-.055)])
pose=PoseEstimator().estimate(scene['top_points'],scene['cameras'])
planner=MPPI(None,Pose(env.goal_xy,env.goal_yaw),1000,env.path_costs,horizon=20)
tip=env.tip_position()
print('TIP',tip,'JOINTS',env.articulation.get_qpos(),'LIMITS',env.limits,flush=True)
routes=planner.contact_routes(tip,pose)[:12]
print('PREFLIGHT_COSTS',env.path_costs(np.asarray(routes)),flush=True)
for i,path in enumerate(routes):
    seed=env.articulation.get_qpos().copy()
    for index in range(1,len(path)):
        q,success,residual=env.solve_tip(path[index],seed,iterations=100)
        bounds=env.limits[env.active_mask]
        margin=np.minimum(q[env.active_mask]-bounds[:,0],bounds[:,1]-q[env.active_mask])
        if not success or margin.min() < -1e-4:
            print('REJECT',i,index,'target',path[index],'success',success,'residual',residual,'margin',margin,'q',q,flush=True)
            break
        seed=q
    else: print('ACCEPT',i,'endpoint',path[-1],flush=True)
env.close()
