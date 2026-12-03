"""A compound rigid T, RGB-D observations, and physical Franka control in RoboTwin."""
import copy
import math
from pathlib import Path

import cv2
import numpy as np
import sapien.core as sapien
import yaml
from envs._base_task import Base_Task
from envs.robot import Robot


T_BOXES = (([0.09, 0.025, 0.015], [0, 0.04, 0]),
           ([0.025, 0.055, 0.015], [0, -0.04, 0]))


def rotation2(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def t_surface_points(spacing=0.005):
    parts = []
    for half, center in T_BOXES:
        x, y = np.meshgrid(np.arange(-half[0], half[0] + spacing/2, spacing),
                           np.arange(-half[1], half[1] + spacing/2, spacing))
        parts.append(np.stack([x.ravel() + center[0], y.ravel() + center[1]], axis=1))
    return np.concatenate(parts).astype(np.float32)


class PushTPointWorld(Base_Task):
    """Custom task, not an official RoboTwin benchmark task."""

    def setup(self, robotwin_root, seed, frame_callback=None):
        self.frame_callback = frame_callback
        self.physics_frames = 0
        self.ik_failures = 0
        self.tracking_errors = []
        root = Path(robotwin_root)
        config = yaml.safe_load((root/'env_cfg/task_config/demo_clean.yml').read_text())
        robot_file = root/'assets/embodiments/franka-panda'
        embodiment = yaml.safe_load((robot_file/'config.yml').read_text())
        embodiment['planner'] = 'mplib_screw'
        embodiment['static_camera_list'] = [dict(name='head_camera',position=[0.45,-0.15,1.55],
                                                forward=[-0.45,0.15,-0.80],left=[-0.15,-0.45,0])]
        config.update(task_name='push_t_pointworld', seed=seed, now_ep_num=seed,
                      render_freq=0, save_data=False, collect_data=False,
                      eval_mode=False, dual_arm_embodied=True,
                      left_robot_file=str(robot_file), right_robot_file=str(robot_file),
                      left_embodiment_config=copy.deepcopy(embodiment),
                      right_embodiment_config=copy.deepcopy(embodiment))
        config['camera'].update(collect_wrist_camera=False,head_camera_type='L515')
        config['data_type'].update(depth=True, pointcloud=False, rgb=True)
        self._init_task_env_(**config)
        self.articulation = self.robot.left_entity
        self.pin = self.articulation.create_pinocchio_model()
        self.hand = next(link for link in self.articulation.get_links() if link.name == 'panda_hand')
        self.hand_index = list(self.articulation.get_links()).index(self.hand)
        self.active_mask = np.array([j.name.startswith('panda_joint') for j in self.articulation.get_active_joints()])
        self.fixed_hand_q = np.array([0., 1., 0., 0.])
        self.finger_length = 0.104
        self.robot.left_gripper_val = 0.
        self.robot.right_gripper_val = 0.
        # Close both fingers using their drives; the T is never reset during a rollout.
        for joint in self.articulation.get_active_joints():
            if 'finger' in joint.name:
                joint.set_drive_target(0.)
        self._physics(125)
        return self

    def setup_scene(self, **kwargs):
        super().setup_scene(**kwargs)
        sapien.render.set_ray_tracing_samples_per_pixel(8)
        sapien.render.set_ray_tracing_path_depth(4)

    def load_robot(self, **kwargs):
        # MPPI supplies Cartesian targets and SAPIEN supplies IK. The framework's
        # dual-arm CuRobo planner is unnecessary for this single Franka task.
        self.robot = Robot(self.scene, self.need_topp, **kwargs)
        self.robot.communication_flag = False
        self.robot.init_joints()

    def together_open_gripper(self, save_freq=-1, left_pos=1, right_pos=1):
        for joint in self.robot.left_entity.get_active_joints():
            if 'finger' in joint.name:
                joint.set_drive_target(0.04)
        for _ in range(125):
            entity = self.robot.left_entity
            entity.set_qf(entity.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
            self.scene.step()

    def load_actors(self):
        # Held-out evaluation configurations are fixed by seed, before planning.
        self.initial_xy = np.array([np.random.uniform(-0.08, 0.08), np.random.uniform(-0.12, -0.07)])
        self.initial_yaw = float(np.random.uniform(-np.pi/5, np.pi/5))
        self.goal_xy = np.array([np.random.uniform(-0.08, 0.08), np.random.uniform(0.06, 0.13)])
        self.goal_yaw = float(np.random.uniform(-np.pi/5, np.pi/5))
        z = 0.74 + self.table_z_bias
        builder = self.scene.create_actor_builder()
        material = self.scene.create_physical_material(0.45, 0.35, 0.)
        for half, center in T_BOXES:
            pose = sapien.Pose(center)
            builder.add_box_collision(pose=pose, half_size=half, material=material, density=500)
            builder.add_box_visual(pose=pose, half_size=half, material=[0.85, 0.055, 0.035, 1.])
        self.t_actor = builder.build(name='pointworld_red_t')
        self.t_actor.set_pose(sapien.Pose([*self.initial_xy, z + 0.0155],
                                        [math.cos(self.initial_yaw/2), 0, 0, math.sin(self.initial_yaw/2)]))
        self.t_actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent).mass = 0.15
        target = self.scene.create_actor_builder()
        for half, center in T_BOXES:
            target.add_box_visual(pose=sapien.Pose([center[0], center[1], 0]),
                                  half_size=[half[0], half[1], 0.0004], material=[0.08, 0.65, 0.22, 1.])
        self.goal_actor = target.build_static(name='pointworld_goal_visual_only')
        self.goal_actor.set_pose(sapien.Pose([*self.goal_xy, z + 0.001],
                                           [math.cos(self.goal_yaw/2), 0, 0, math.sin(self.goal_yaw/2)]))

    def tip_position(self):
        return (self.hand.get_pose() * sapien.Pose([0, 0, self.finger_length])).p.astype(np.float64)

    def _physics(self, count):
        for _ in range(count):
            self.articulation.set_qf(self.articulation.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
            self.scene.step()
            self.physics_frames += 1
            if self.frame_callback and self.physics_frames % 10 == 0:
                self.frame_callback(self)

    def move_tip(self, target, duration=0.15):
        target = np.asarray(target, dtype=np.float64)
        start = self.tip_position()
        count = max(1, int(round(duration / self.scene.get_timestep())))
        root_inverse = self.articulation.get_root_pose().inv()
        qpos = self.articulation.get_qpos().copy()
        joints = self.articulation.get_active_joints()
        for i in range(count):
            tip = start + (target - start) * ((i + 1) / count)
            hand_world = sapien.Pose(tip + [0, 0, self.finger_length], self.fixed_hand_q)
            qtarget, success, error = self.pin.compute_inverse_kinematics(
                self.hand_index, root_inverse * hand_world, initial_qpos=qpos,
                active_qmask=self.active_mask, max_iterations=100, eps=1e-4)
            if not success:
                self.ik_failures += 1
                return False
            for j, joint in enumerate(joints):
                joint.set_drive_target(float(qtarget[j]) if self.active_mask[j] else 0.)
            qpos = qtarget
            self._physics(1)
        self.tracking_errors.append(float(np.linalg.norm(self.tip_position() - target)))
        return True

    def position_pusher(self, xy):
        current = self.tip_position()
        # Three Cartesian segments bring the physical gripper above the tabletop.
        for target in ([current[0], current[1], 1.05], [xy[0], xy[1], 1.05], [xy[0], xy[1], 0.755]):
            if not self.move_tip(target, duration=1.25):
                raise RuntimeError('Initial pusher pose is unreachable')
        self._physics(100)
        self.tracking_errors.clear()

    def capture(self):
        return self.get_obs()['observation']['head_camera']

    def metrics(self):
        pose = self.t_actor.get_pose()
        yaw = float(math.atan2(pose.to_transformation_matrix()[1, 0], pose.to_transformation_matrix()[0, 0]))
        yaw_error = abs(float((yaw - self.goal_yaw + np.pi) % (2*np.pi) - np.pi))
        position_error = float(np.linalg.norm(pose.p[:2] - self.goal_xy))
        # Coverage and IoU are evaluated on a fixed 1 mm raster of the tabletop.
        def mask(xy, angle):
            image = np.zeros((800, 1200), np.uint8)
            for half, center in T_BOXES:
                polygon = np.array([[-half[0],-half[1]], [half[0],-half[1]],
                                    [half[0],half[1]], [-half[0],half[1]]]) + np.array(center[:2])
                polygon = polygon @ rotation2(angle).T + np.asarray(xy)
                pixels = np.round((polygon + [0.6, 0.4]) * 1000).astype(np.int32)
                cv2.fillPoly(image, [pixels], 1)
            return image.astype(bool)
        actual, goal = mask(pose.p[:2], yaw), mask(self.goal_xy, self.goal_yaw)
        overlap = np.count_nonzero(actual & goal)
        coverage = float(overlap / np.count_nonzero(goal))
        iou = float(overlap / np.count_nonzero(actual | goal))
        return dict(success=bool(coverage >= 0.9 and abs(pose.p[2] - 0.755) < 0.01),
                    coverage=coverage, iou=iou, position_error_m=position_error,
                    yaw_error_deg=float(np.rad2deg(yaw_error)), object_xy=pose.p[:2].tolist(),
                    object_yaw_rad=yaw, object_z_m=float(pose.p[2]), ik_failures=self.ik_failures,
                    tracking_error_m=float(np.mean(self.tracking_errors)) if self.tracking_errors else None)

    def check_success(self):
        return self.metrics()['success']

    def close(self):
        import gc
        self.__dict__.clear()
        gc.collect()
