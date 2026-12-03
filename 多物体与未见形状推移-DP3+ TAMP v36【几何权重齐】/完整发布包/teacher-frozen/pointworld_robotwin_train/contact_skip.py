"""Conservative swept-box culling for static single-object push candidates."""
import numpy as np


def contact_possible(paths,robot_points,tip,object_points,margin=.014):
    """True when any translated gripper swept box overlaps the object box."""
    path = np.asarray(paths)
    gripper = np.asarray(robot_points)-tip
    lo = np.minimum(path[:,:-1],path[:,1:])+gripper.min(axis=0)
    hi = np.maximum(path[:,:-1],path[:,1:])+gripper.max(axis=0)
    object_points = np.asarray(object_points)
    target_lo = object_points.min(axis=0)-margin
    target_hi = object_points.max(axis=0)+margin
    overlap = ((lo<=target_hi)&(hi>=target_lo)).all(axis=-1)
    return overlap.any(axis=1)
