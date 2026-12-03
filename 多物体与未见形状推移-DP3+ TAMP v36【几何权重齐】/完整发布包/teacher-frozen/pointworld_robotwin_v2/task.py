"""Same T task and seeds as v1, with preflight IK and waypoint tracking."""
import math
import numpy as np
import sapien.core as sapien
from pointworld_robotwin.task import PushTPointWorld


class PushTTask(PushTPointWorld):
    def setup(self,robotwin_root,seed,frame_callback=None):
        super().setup(robotwin_root,seed,frame_callback)
        self.servo_steps=[]
        self.ik_rejections=0
        self.limits=self.articulation.get_qlimits()
        for joint in self.articulation.get_active_joints():
            if joint.name.startswith('panda_joint'):
                joint.set_drive_property(stiffness=2500,damping=150)
        return self

    def load_camera(self,**kwargs):
        super().load_camera(**kwargs)
        self.side_camera=self.scene.add_camera(name='pointworld_side',width=320,height=180,
                                               fovy=np.deg2rad(45),near=.1,far=3.)
        position=np.array([-.45,-.05,1.55])
        forward=np.array([0.,0.,.755])-position
        forward/=np.linalg.norm(forward)
        left=np.cross([0.,0.,1.],forward); left/=np.linalg.norm(left)
        matrix=np.eye(4)
        matrix[:3,:3]=np.column_stack([forward,left,np.cross(forward,left)])
        matrix[:3,3]=position
        self.side_camera.entity.set_pose(sapien.Pose(matrix))

    def capture_multi(self):
        head=self.capture()
        camera=self.side_camera
        camera.take_picture()
        color=camera.get_picture('Color')
        depth=-camera.get_picture('Position')[:,:,2]*1000.
        depth[color[:,:,3]<.5]=0.
        side=dict(rgb=np.clip(color[:,:,:3]*255,0,255).astype(np.uint8),depth=depth,
                  intrinsic_cv=camera.get_intrinsic_matrix(),extrinsic_cv=camera.get_extrinsic_matrix(),
                  cam2world_gl=camera.get_model_matrix())
        return [head,side]

    def solve_tip(self,target,seed=None,iterations=80):
        world=sapien.Pose(np.asarray(target)+[0,0,self.finger_length],self.fixed_hand_q)
        q,success,error=self.pin.compute_inverse_kinematics(
            self.hand_index,self.articulation.get_root_pose().inv()*world,
            initial_qpos=self.articulation.get_qpos() if seed is None else seed,
            active_qmask=self.active_mask,max_iterations=iterations,eps=1e-4)
        return q,bool(success),float(np.linalg.norm(error))

    def path_costs(self,paths):
        costs=np.zeros(len(paths))
        current=self.articulation.get_qpos().copy()
        for i,path in enumerate(paths):
            seed=current.copy()
            # Match the executed servo interpolation. Sparse 5-step IK jumps
            # rejected reachable contact paths solely through solver convergence.
            waypoints=[]
            for start,end in zip(path[:-1],path[1:]):
                count=max(1,int(math.ceil(np.linalg.norm(end-start)/.003)))
                waypoints.extend(start+(end-start)*j/count for j in range(1,count+1))
            for waypoint in waypoints:
                q,success,residual=self.solve_tip(waypoint,seed,iterations=100)
                finite=np.isfinite(q).all()
                bounds=self.limits[self.active_mask]
                legal=finite and np.all(q[self.active_mask]>=bounds[:,0]-1e-4) and np.all(q[self.active_mask]<=bounds[:,1]+1e-4)
                if not success or not legal:
                    costs[i]=1000.+min(residual,10.)
                    self.ik_rejections+=1
                    break
                margin=np.minimum(q[self.active_mask]-bounds[:,0],bounds[:,1]-q[self.active_mask])
                costs[i]+=0.001*np.maximum(.08-margin,0).sum()
                seed=q
        return costs

    def position_pusher(self,xy):
        # Preserve the proven slow initialization while the home wrist changes
        # orientation; tight tracking below is used after the pushing pose exists.
        current=self.tip_position()
        for target in ([current[0],current[1],1.05],[xy[0],xy[1],1.05],[xy[0],xy[1],.755]):
            if not PushTPointWorld.move_tip(self,target,duration=1.25):
                raise RuntimeError('Initial pusher pose is unreachable')
        self._physics(125)
        self.tracking_errors.clear()
        self.servo_steps.clear()

    def move_tip(self,target,duration=.1):
        target=np.asarray(target,dtype=float)
        start=self.tip_position()
        subdivisions=max(1,int(math.ceil(np.linalg.norm(target-start)/.003)))
        qpos=self.articulation.get_qpos().copy()
        joints=self.articulation.get_active_joints()
        physical=0
        for i in range(subdivisions):
            waypoint=start+(target-start)*(i+1)/subdivisions
            q,success,_=self.solve_tip(waypoint,qpos)
            if not success:
                self.ik_failures+=1
                return False
            for j,joint in enumerate(joints):
                joint.set_drive_target(float(q[j]) if self.active_mask[j] else 0.)
            qpos=q
            count=max(2,int(duration/self.scene.get_timestep()/subdivisions))
            self._physics(count)
            physical+=count
        # Reach the commanded waypoint before the next model observation. This
        # removes the 1 cm tracking lag observed with the original open-loop drive.
        for _ in range(50):
            if np.linalg.norm(self.tip_position()-target)<.0025:
                break
            self._physics(2)
            physical+=2
        error=float(np.linalg.norm(self.tip_position()-target))
        self.tracking_errors.append(error)
        if hasattr(self,'servo_steps'):
            self.servo_steps.append(physical)
        return bool(error<.008)

    def settle(self,max_steps=125):
        # Fixed sensor cadence: do not inspect simulator object velocities to
        # decide when the controller is allowed to observe again.
        steps=min(25,max_steps)
        self._physics(steps)
        return steps
