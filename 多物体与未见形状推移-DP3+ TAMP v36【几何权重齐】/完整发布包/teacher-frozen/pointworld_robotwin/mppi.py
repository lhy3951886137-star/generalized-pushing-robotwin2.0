"""Cubic-spline MPPI using PointWorld as its only rollout dynamics."""
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


def chamfer_xy(points, target):
    return 0.5 * (np.mean(cKDTree(target[:,:2]).query(points[:,:2])[0]**2)
                  + np.mean(cKDTree(points[:,:2]).query(target[:,:2])[0]**2))


class MPPI:
    def __init__(self, dynamics, target, seed, samples=32, iterations=3,
                 horizon=10, max_delta=0.015, temperature=0.05):
        self.dynamics = dynamics
        self.target = target
        self.rng = np.random.default_rng(seed)
        self.samples = samples
        self.iterations = iterations
        self.horizon = horizon
        self.max_delta = max_delta
        self.temperature = temperature
        self.nominal = None

    def paths(self, controls, current):
        xy = current[None,None,:2] + np.cumsum(controls,axis=1)
        xy[:,:,0] = np.clip(xy[:,:,0],-0.30,0.30)
        xy[:,:,1] = np.clip(xy[:,:,1],-0.33,0.28)
        result = np.zeros((len(controls),self.horizon+1,3),np.float32)
        result[:,0] = current
        result[:,1:,:2] = xy
        result[:,1:,2] = 0.755
        return result

    def costs(self, predicted, paths, controls):
        costs = []
        for future,path,control in zip(predicted,paths,controls):
            task = chamfer_xy(future[-1],self.target)
            task += 0.2 * chamfer_xy(future[self.horizon//2],self.target)
            proximity = np.min(np.linalg.norm(future[-1,:,:2]-path[-1,None,:2],axis=1))**2
            vertical = np.mean((future[-1,:,2]-0.77)**2)
            regularizer = 0.00002 * np.mean(np.sum(control**2,axis=-1)) / self.max_delta**2
            costs.append((task + 0.02*proximity + 0.2*vertical + regularizer) / 0.01)
        return np.asarray(costs)

    def plan(self, current, observed_object):
        started = time.monotonic()
        if self.nominal is None:
            direction = observed_object[:,:2].mean(0) - current[:2]
            if np.linalg.norm(direction) < 0.08:
                direction = self.target[:,:2].mean(0) - observed_object[:,:2].mean(0)
            direction /= max(np.linalg.norm(direction),1e-9)
            self.nominal = np.repeat((direction*self.max_delta)[None],self.horizon,axis=0)
        trace = []
        for iteration in range(self.iterations):
            knots = self.rng.normal(size=(self.samples,4,2))
            noise = CubicSpline(np.linspace(0,1,4),knots,axis=1)(np.linspace(0,1,self.horizon))
            sigma = 1.0 - 0.7*(iteration/max(self.iterations-1,1))
            candidates = self.nominal[None] + noise*self.max_delta*sigma
            norms = np.linalg.norm(candidates,axis=-1,keepdims=True)
            candidates *= np.minimum(1.,self.max_delta/np.maximum(norms,1e-9))
            candidates[0] = self.nominal
            candidates[1] = 0.
            paths = self.paths(candidates,current)
            predicted = self.dynamics.predict(paths,current)
            costs = self.costs(predicted,paths,candidates)
            weights = np.exp(-(costs-costs.min())/self.temperature)
            weights /= weights.sum()
            update = np.einsum('k,ktd->td',weights,candidates)
            self.nominal = 0.1*self.nominal + 0.9*update
            motion = np.linalg.norm(predicted[:,-1]-observed_object[None],axis=-1)
            trace.append(dict(iteration=iteration,min_cost=float(costs.min()),
                              zero_action_cost=float(costs[1]),effective_samples=float(1/np.sum(weights**2)),
                              candidate_motion_mean_m=float(motion.mean()),
                              candidate_motion_max_m=float(motion.max()),
                              action_effect_mean_m=float(np.linalg.norm(predicted[0,-1]-predicted[1,-1],axis=-1).mean())))
        selected = self.paths(self.nominal[None],current)[0]
        predicted = self.dynamics.predict(selected[None],current)[0]
        return selected,predicted,dict(planning_seconds=time.monotonic()-started,refinements=trace)

    def advance(self, executed):
        self.nominal = np.concatenate([self.nominal[executed:],np.zeros((executed,2))],axis=0)
