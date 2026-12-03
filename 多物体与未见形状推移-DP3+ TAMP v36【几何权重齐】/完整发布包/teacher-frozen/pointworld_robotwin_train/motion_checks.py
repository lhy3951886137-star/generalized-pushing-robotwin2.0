"""Permit in-contact height correction while guarding descent from free space."""
import numpy as np
from pointworld_robotwin_v2.geometry import signed_distance


def contact_landing_collision(paths, pose, distance=signed_distance):
    dropping=((paths[:, :-1, 2]-paths[:, 1:, 2] > .002)
              & (paths[:, :-1, 2] >= .775) & (paths[:, 1:, 2] < .79))
    clearance=distance(pose.local(paths[:, 1:, :2]))
    return np.any(dropping & (clearance < .020), axis=1)
