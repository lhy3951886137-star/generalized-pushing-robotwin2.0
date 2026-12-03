"""A deterministic geometric spectrum and isolated evaluation prototypes."""
from functools import lru_cache

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from pointworld_robotwin_train.shapes import SHAPES


HOLDOUT = ('trapezoid','hold_U')
FAMILIES = ('convex','wedge','L','T','U','Y','cross','notch','bevel','asymmetric')


def make_polygon(family,rng):
    arm,bar = rng.uniform(.23,.46,2)
    offset = rng.uniform(-.25,.25)
    if family=='convex':
        n = int(rng.integers(4,9))
        angle = np.linspace(0,2*np.pi,n,endpoint=False)+rng.uniform(-.20,.20,n)
        radii = rng.uniform(.69,1,n)
        return Polygon(np.column_stack([np.cos(angle)*radii,np.sin(angle)*radii])).convex_hull
    if family=='wedge':
        return Polygon([(-1,-1),(1,-1),(rng.uniform(.25,.88),1),(rng.uniform(-.8,-.28),1)])
    if family=='L':
        return unary_union([box(-1,-1,-1+2*arm,1),box(-1,-1,1,-1+2*bar)])
    if family=='T':
        return unary_union([box(-1,1-2*bar,1,1),box(offset-arm,-1,offset+arm,1)])
    if family=='U':
        return unary_union([box(-1,-1,1,-1+2*bar),box(-1,-1,-1+arm,1),box(1-arm,-1,1,rng.uniform(.5,1))])
    if family=='Y':
        fork = [LineString([(0,0),(x,y)]).buffer(arm,cap_style='flat',join_style='mitre')
                for x,y in [(offset,-1),(-1,.9),(1,rng.uniform(.55,1))]]
        return unary_union([*fork,box(-arm,-arm,arm,arm)])
    if family=='cross':
        return unary_union([box(-1,-bar,1,bar),box(offset-arm,-1,offset+arm,1)])
    if family=='notch':
        return box(-1,-1,1,1).difference(box(offset-arm,-.3,offset+arm,1.2))
    if family=='bevel':
        e = rng.uniform(.16,.46,4)
        return Polygon([(-1,-1+e[0]),(-1+e[0],-1),(1-e[1],-1),(1,-1+e[1]),
                        (1,1-e[2]),(1-e[2],1),(-1+e[3],1),(-1,1-e[3])])
    return unary_union([box(-1,-1,.4,.8),box(.12,-.75,1,rng.uniform(-.28,.35))])


def shape_parts(poly):
    if poly.equals(poly.convex_hull):
        return [np.asarray(poly.exterior.coords)[:-1]]
    triangles = list(constrained_delaunay_triangles(poly).geoms)
    assert triangles and abs(sum(part.area for part in triangles)-poly.area)<1e-8
    return [np.asarray(part.exterior.coords)[:-1] for part in triangles]


@lru_cache(maxsize=1)
def register_shapes():
    rng = np.random.default_rng(86329)
    library = {}
    for index in range(100):
        family = FAMILIES[index%len(FAMILIES)]
        polygon = make_polygon(family,rng)
        ratios = rng.uniform(.050,.087,2)
        polygon = scale(polygon,*ratios,origin=(0,0))
        polygon = translate(polygon,-polygon.centroid.x,-polygon.centroid.y)
        assert polygon.is_valid and polygon.geom_type=='Polygon' and polygon.area>.002
        name = f'{family}-{index:03d}'
        library[name] = shape_parts(polygon)
    unseen = unary_union([box(-.058,-.045,.060,-.023),box(-.058,-.045,-.032,.052),
                          box(.032,-.045,.060,.034)])
    SHAPES.update(library)
    SHAPES['hold_U'] = shape_parts(unseen)
    return list(library)+['T']
