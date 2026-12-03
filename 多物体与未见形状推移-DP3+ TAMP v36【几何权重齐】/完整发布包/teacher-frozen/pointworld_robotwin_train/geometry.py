"""Shape-independent pose registration and overlap for the benchmark controller."""
import numpy as np
import shapely
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from shapely.geometry.polygon import orient

from pointworld_robotwin_train.shapes import outline
from pointworld_robotwin_v2.geometry import Pose, rotation, wrap


class Geometry:
    def __init__(self,shape):
        self.outline = orient(outline(shape),sign=-1.)
        self.shape = shape
        self.polygon = np.asarray(self.outline.exterior.coords)[:-1]
        self.center = np.asarray(self.outline.centroid.coords[0])
        self.symmetry = {'square':4,'cross':4,'rectangle':2}.get(shape,1)
        a,b,c,d = self.outline.bounds
        x,y = np.meshgrid(np.arange(a,c,.002),np.arange(b,d,.002))
        samples = np.column_stack([x.ravel(),y.ravel()])
        self.samples = samples[self.contains(samples)]
        self.radius2 = max(.001,float(np.mean(np.sum((self.samples-self.center)**2,axis=1))))
        self.edges = np.roll(self.polygon,-1,axis=0)-self.polygon
        self.edge_sq = (self.edges*self.edges).sum(-1)
        self.boundary = np.concatenate([a+edge*np.linspace(0,1,max(2,int(length**.5/.002)),endpoint=False)[:,None]
                                        for a,edge,length in zip(self.polygon,self.edges,self.edge_sq)])

    def contains(self,xy):
        xy = np.asarray(xy)
        return shapely.intersects_xy(self.outline,xy[...,0],xy[...,1])

    def distance(self,xy):
        relative = np.asarray(xy)[...,None,:]-self.polygon
        ratio = np.clip((relative*self.edges).sum(-1)/self.edge_sq,0,1)
        distance = np.linalg.norm(relative-ratio[...,None]*self.edges,axis=-1).min(-1)
        return np.where(self.contains(xy),-distance,distance)

    def fit(self,top,previous=None):
        """Fit a shape to a planar observation, downweighting missing boundaries."""
        xy = top[:,:2]
        center = np.median(xy,axis=0)
        angles = np.linspace(-np.pi/self.symmetry,np.pi/self.symmetry,24,endpoint=False)
        if previous is not None:
            angles = previous.yaw+np.array([0.,-.18,.18,-.45,.45])
        tree = cKDTree(xy)
        options = [np.r_[center-rotation(angle)@self.center,angle] for angle in angles]
        if previous is not None:
            options.insert(0,np.r_[previous.xy,previous.yaw])

        def residual(x):
            pose = Pose(x[:2],x[2])
            distance = self.distance(pose.local(xy))
            nearest = tree.query(pose.world(self.boundary))[0]
            return np.r_[np.maximum(distance,0)*1.4,np.minimum(nearest,.015)]

        ranked = sorted(options,key=lambda p:np.mean(residual(p)**2))[:3]
        fits = [least_squares(residual,p,loss='soft_l1',f_scale=.002,max_nfev=22,
                              x_scale=[.03,.03,.4]) for p in ranked]
        best = min(fits,key=lambda fit:fit.cost)
        return Pose(best.x[:2],float(wrap(best.x[2])),float(np.sqrt(np.mean(best.fun**2))))
