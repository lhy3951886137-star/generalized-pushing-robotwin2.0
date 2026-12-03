"""Deterministic task and motion planning from observed footprints and known goals.

This module has no physics or controller dependencies. A declined lift simply
removes its corridor exemption on the next scheduling pass.
"""
import numpy as np

from pointworld_dp3.features import folded
from pointworld_dp3.subgoal_planner import plan_obstacle_free_waypoints

PICKABLE_SHAPES = ('T', 'L', 'cross', 'asymmetric')


def _polygons(poses, geometries, targets):
    from pointworld_robotwin_train.shapes import footprint
    current = [footprint(g.shape, p.xy, p.yaw) for g, p in zip(geometries, poses)]
    goals = [footprint(g.shape, t[1].xy, t[1].yaw) for g, t in zip(geometries, targets)]
    return current, goals


def build_dependency_graph(poses, geometries, targets, completed, *,
                           pickable_shapes=PICKABLE_SHAPES, pickable_exhausted=()):
    """Separate occupied landings from corridors that an available lift can cross."""
    from shapely.geometry import LineString
    cur_polys, goal_polys = _polygons(poses, geometries, targets)
    n = len(poses)
    corridors = [LineString([tuple(p.xy), tuple(t[1].xy)]) for p, t in zip(poses, targets)]
    hard = [{j for j in range(n) if j != i and goal_polys[i].distance(cur_polys[j]) < .018}
            for i in range(n)]
    corridor = [{j for j in range(n) if j != i and j not in hard[i]
                 and corridors[i].buffer(.044).intersects(cur_polys[j])} for i in range(n)]
    pick_clear = [bool(g.shape in pickable_shapes and i not in pickable_exhausted and not hard[i])
                  for i, g in enumerate(geometries)]
    effective = [set(hard[i]) if pick_clear[i] else hard[i] | corridor[i] for i in range(n)]
    traps = [{j for j in range(n) if j != i and not completed[j] and not pick_clear[j]
              and (goal_polys[i].intersects(corridors[j].buffer(.042))
                   or goal_polys[i].distance(cur_polys[j]) < .022)} for i in range(n)]
    return dict(hard_deps=hard, corridor_deps=corridor, eff_deps=effective,
                goal_traps=traps, pick_clear=pick_clear, cur_polys=cur_polys, goal_polys=goal_polys)


def find_dependency_cycles(graph, completed):
    """Return deterministic Tarjan components, or a completed-blocker deadlock."""
    unfinished = {i for i, done in enumerate(completed) if not done}
    indices, low, stack, on_stack, components = {}, {}, [], set(), []

    def visit(u):
        indices[u] = low[u] = len(indices)
        stack.append(u)
        on_stack.add(u)
        for v in sorted(graph['eff_deps'][u] & unfinished):
            if v not in indices:
                visit(v)
                low[u] = min(low[u], low[v])
            elif v in on_stack:
                low[u] = min(low[u], indices[v])
        if low[u] == indices[u]:
            members = []
            while True:
                v = stack.pop()
                on_stack.remove(v)
                members.append(v)
                if v == u:
                    break
            if len(members) >= 2:
                components.append((tuple(sorted(members)), 'cycle'))

    for u in sorted(unfinished):
        if u not in indices:
            visit(u)
    if unfinished and not components and all(graph['eff_deps'][u] for u in unfinished):
        locks = unfinished | {j for u in unfinished for j in graph['eff_deps'][u] if completed[j]}
        return [(tuple(sorted(locks)), 'completed_blocker')]
    return sorted(components, key=lambda c: (len(c[0]), c[0]))


def _push_accessible(start, destination, radius, obstacles):
    """Validate the entire returned route: the legacy A* may relax or fail open."""
    from shapely.geometry import LineString

    def clear(a, b):
        sweep = LineString([tuple(a), tuple(b)]).buffer(radius + .006)
        return all(not sweep.intersects(poly) for poly in obstacles)

    if clear(start, destination):
        return True
    clouds = [np.asarray([poly.exterior.interpolate(d).coords[0]
                          for d in np.linspace(0., poly.exterior.length,
                                               max(8, int(np.ceil(poly.exterior.length / .004))),
                                               endpoint=False)]) for poly in obstacles]
    path = plan_obstacle_free_waypoints(start, destination, radius, clouds,
                                       hard_margin=.012, avoid_back_edge=True,
                                       keep_back_cap_relaxed=True)
    if not path or not np.allclose(path[-1], destination):
        return False
    return all(clear(a, b) for a, b in zip([start] + list(path[:-1]), path))


def find_tamp_staging_pose(breaker_idx, poses, geometries, targets, completed, *, pickable=False, unified_v36=False,
                           pickable_exhausted=(), pickable_shapes=PICKABLE_SHAPES):
    """Find a clear interior staging pose, preferring space outside pending corridors."""
    from shapely.geometry import LineString
    from pointworld_robotwin_train.shapes import TABLE_REGION, footprint
    from pointworld_robotwin_v2.geometry import Pose
    cur_polys, goal_polys = _polygons(poses, geometries, targets)
    b = breaker_idx
    others = [j for j in range(len(poses)) if j != b]
    corridors_raw = [LineString([tuple(p.xy), tuple(t[1].xy)]) for p, t in zip(poses, targets)]
    corridors = [corridors_raw[j].buffer(.056 if unified_v36 else .050)
                 for j in others if not completed[j]]
    if unified_v36:
        graph = build_dependency_graph(poses, geometries, targets, completed,
                                      pickable_exhausted=pickable_exhausted, pickable_shapes=pickable_shapes)
        # Removing b may clear a landing and thereby enable j's own flyover.
        pick_clear = [bool(g.shape in pickable_shapes and j not in pickable_exhausted
                           and not (graph['hard_deps'][j] - {b}))
                      for j, g in enumerate(geometries)]
        third_clear = [not ((graph['hard_deps'][j] if pick_clear[j] else
                            graph['hard_deps'][j] | graph['corridor_deps'][j]) - {b})
                       for j in range(len(poses))]
        push_corridors = [c.buffer(.044) for c in corridors_raw]
    interior = TABLE_REGION.buffer(-.022)
    radius = float(np.linalg.norm(geometries[b].polygon, axis=1).max())
    yaws = ((float(poses[b].yaw), float(poses[b].yaw + .5 * np.pi)) if pickable
            else (float(poses[b].yaw),))
    ys = np.linspace(-.20, .105, 13) if pickable else np.linspace(-.19, .085, 11)
    for cur_clr, goal_clr in ((.032, .024), (.024, .014), (.016, .006)):
        candidates = []
        for gx in np.linspace(-.18, .18, 13):
            for gy in ys:
                xy = np.array([gx, gy], dtype=np.float64)
                travel = float(np.linalg.norm(xy - poses[b].xy))
                for yaw in yaws:
                    poly = footprint(geometries[b].shape, xy, yaw)
                    if travel < .075 or not interior.contains(poly):
                        continue
                    cur_dist = min((poly.distance(cur_polys[j]) for j in others), default=np.inf)
                    goal_dist = min((poly.distance(goal_polys[j]) for j in others), default=np.inf)
                    if cur_dist < cur_clr or goal_dist < goal_clr:
                        continue
                    unblocked_count = (sum(not completed[j] and third_clear[j]
                                           and goal_polys[j].distance(poly) >= .018
                                           and (pick_clear[j] or not push_corridors[j].intersects(poly))
                                           for j in others) if unified_v36 else 0)
                    score = ((5.0 if unified_v36 else 3.0) * (not any(poly.intersects(c) for c in corridors))
                             + 2.5 * unblocked_count
                             + 1.5 * min(cur_dist, .12) + 1.2 * min(goal_dist, .10)
                             - .8 * max(0., gy - .05) - .5 * travel
                             - .25 * float(np.linalg.norm(xy - targets[b][1].xy)))
                    candidates.append((float(score), xy, yaw))
        # Check costly push routes in score order; deterministic ties retain grid order.
        for score, xy, yaw in sorted(candidates, key=lambda c: -c[0]):
            if pickable or _push_accessible(poses[b].xy, xy, radius, [cur_polys[j] for j in others]):
                return Pose(xy, yaw), score
    return None, float('-inf')


def should_proactive_pick_place(obj_idx, graph, poses, geometries, targets, *, full_random=False,
                                n_objects=2, proactive_pick_counts=None,
                                pickable_shapes=PICKABLE_SHAPES, pickable_exhausted=()):
    i = obj_idx
    count = proactive_pick_counts[i] if proactive_pick_counts is not None else 0
    g, pose, goal = geometries[i], poses[i], targets[i][1]
    if (g.shape not in pickable_shapes or i in pickable_exhausted or count >= 2
            or graph['hard_deps'][i]):
        return False, ''
    coverage = float(np.asarray(g.contains(pose.local(goal.world(g.samples)))).mean())
    if coverage >= .78:
        return False, ''
    distance = float(np.linalg.norm(goal.xy - pose.xy))
    yaw_error = abs(float(folded(goal.yaw - pose.yaw, g.symmetry)))
    if graph['corridor_deps'][i]:
        return True, 'corridor_flyover'
    if float(pose.xy[1]) >= .105 and float(goal.xy[1]) < float(pose.xy[1]) - .020:
        return True, 'back_edge_spawn'
    if (full_random or n_objects >= 3) and (distance >= .14 or yaw_error >= 1.05):
        return True, 'large_se2_transfer'
    if count == 1 and distance < .045 and yaw_error >= 1.05:
        return True, 'regrasp_yaw_finish'
    return False, ''


def plan_tamp_action(poses, geometries, targets, completed, attempts, budgets, *, full_random=False,
                     moved_blockers=(), broken_cycles=(), pickable_exhausted=(),
                     proactive_pick_counts=None, allow_proactive_pick=True,
                     pickable_shapes=PICKABLE_SHAPES, unified_v36=False):
    """Select an unblocked task, a bounded cycle relocation, or a graceful push."""
    unfinished = [i for i in range(len(poses)) if not completed[i] and attempts[i] < budgets[i]]
    if not unfinished:
        return None
    graph = build_dependency_graph(poses, geometries, targets, completed,
                                   pickable_shapes=pickable_shapes, pickable_exhausted=pickable_exhausted)

    def distance(i):
        return float(np.linalg.norm(poses[i].xy - targets[i][1].xy))

    def pick(i):
        return should_proactive_pick_place(i, graph, poses, geometries, targets,
            full_random=full_random, n_objects=len(poses), proactive_pick_counts=proactive_pick_counts,
            pickable_shapes=pickable_shapes, pickable_exhausted=pickable_exhausted)

    def action(mode, i, staging=None, signature=None, reason=''):
        return dict(mode=mode, obj_idx=i, staging_pose=staging, cycle_sig=signature, reason=reason)

    unblocked = [u for u in unfinished if not graph['eff_deps'][u]]
    if unblocked:
        def rank(u):
            clearance = min((graph['cur_polys'][u].distance(p) for j, p in enumerate(graph['cur_polys'])
                             if j != u), default=np.inf)
            indegree = sum(u in graph['hard_deps'][v] or u in graph['corridor_deps'][v]
                           for v in unfinished if v != u)
            return (int(u in moved_blockers), len(graph['goal_traps'][u]), -indegree,
                    int(not (allow_proactive_pick and pick(u)[0])), -clearance, distance(u), u)
        u = min(unblocked, key=rank)
        if allow_proactive_pick:
            ok, reason = pick(u)
            if ok:
                return action('direct_pick_place', u, targets[u][1], reason=reason)
        return action('push', u, reason='topological_unblocked')

    cycles = find_dependency_cycles(graph, completed)
    if cycles:
        members, kind = cycles[0]
        candidates = ([b for b in members if completed[b]] if kind == 'completed_blocker' else [])
        candidates += [b for b in members if not completed[b]]
        ranked = []
        staging_options = (dict(unified_v36=True, pickable_exhausted=pickable_exhausted,
                                pickable_shapes=pickable_shapes) if unified_v36 else {})
        for b in candidates:
            if (b, members) in broken_cycles or b in moved_blockers:
                continue
            is_pick = bool(allow_proactive_pick and geometries[b].shape in pickable_shapes
                           and b not in pickable_exhausted)
            sp, score = find_tamp_staging_pose(
                b, poses, geometries, targets, completed, pickable=is_pick, **staging_options)
            if sp is None and is_pick:
                is_pick = False
                sp, score = find_tamp_staging_pose(
                    b, poses, geometries, targets, completed, pickable=False, **staging_options)
            if sp is None:
                continue
            unblocks = sum(v != b and not (graph['eff_deps'][v] - {b}) for v in unfinished)
            key = (int(completed[b]) if kind == 'cycle' else int(not completed[b]),
                   int(not is_pick), -unblocks, -score, b)
            ranked.append((key, b, sp, is_pick))
        if ranked:
            _, b, sp, is_pick = min(ranked, key=lambda item: item[0])
            return action('cycle_break_pick' if is_pick else 'cycle_break_push', b, sp, (b, members), kind)

    u = min(unfinished, key=lambda i: (int(i in moved_blockers), len(graph['hard_deps'][i]),
            len(graph['corridor_deps'][i]), len(graph['goal_traps'][i]), distance(i), i))
    return action('push', u, reason='least_blocked_fallback')
