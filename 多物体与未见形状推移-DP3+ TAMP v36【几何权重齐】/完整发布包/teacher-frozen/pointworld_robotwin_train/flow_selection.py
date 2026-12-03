"""Policy-only mode selection: return an actual sample, never a mode average."""
import numpy as np


def pairwise(paths):
    paths = np.asarray(paths, dtype=float)
    return np.sqrt(np.mean(np.sum((paths[:, None]-paths[None])**2, axis=-1), axis=-1))


def modal_medoid(paths, safe, radius=.012):
    ids = np.flatnonzero(np.asarray(safe, bool))
    if not len(ids):
        raise ValueError('No safe policy sample')
    distances = pairwise(np.asarray(paths)[ids])
    neighbors = distances <= radius
    support = neighbors.sum(-1)
    local = (distances*neighbors).sum(-1)/support
    # Largest local mode, then its most central actual member; stable tie break.
    order = np.lexsort((ids, local, -support))
    return int(ids[order[0]])


def diversity(paths):
    paths = np.asarray(paths)
    distances = pairwise(paths)
    upper = distances[np.triu_indices(len(paths), 1)]
    displacement = paths[:, -1, :2]-paths[:, 0, :2]
    moving = np.linalg.norm(displacement, axis=-1) > .001
    bins = np.floor((np.arctan2(displacement[moving, 1], displacement[moving, 0])+np.pi)/(np.pi/4)).astype(int)%8
    spread = float(np.mean(upper)) if len(upper) else 0.
    return dict(samples=len(paths), pairwise_rms_m=spread, moving_direction_bins=len(set(bins.tolist())),
                collapsed_below1mm=spread < .001,
                interpretation='diagnostic only; low spread can be correct in an unambiguous state')
