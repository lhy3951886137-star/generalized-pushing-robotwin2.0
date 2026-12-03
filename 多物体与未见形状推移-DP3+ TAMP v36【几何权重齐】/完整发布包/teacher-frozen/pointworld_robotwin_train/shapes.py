"""Collision parts and outlines, in object coordinates and metres."""
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


SHAPES = {
    'T': [rectangle(-.09,.015,.09,.065), rectangle(-.025,-.095,.025,.015)],
    'L': [rectangle(-.055,-.065,-.015,.075), rectangle(-.015,-.065,.065,-.025)],
    'cross': [rectangle(-.07,-.02,.07,.02), rectangle(-.02,.02,.02,.07), rectangle(-.02,-.07,.02,-.02)],
    'square': [rectangle(-.047,-.047,.047,.047)],
    'rectangle': [rectangle(-.065,-.029,.065,.029)],
    'triangle': [np.array([[-.065,-.045],[.058,-.041],[-.018,.066]])],
    'trapezoid': [np.array([[-.066,-.045],[.057,-.045],[.034,.052],[-.044,.052]])],
    'pentagon': [np.array([[-.061,-.045],[.051,-.045],[.067,.012],[.012,.068],[-.052,.039]])],
    'asymmetric': [rectangle(-.06,-.04,.04,.04), rectangle(.04,-.04,.078,-.008)],
    'hexagon': [np.array([[-.067,-.012],[-.036,-.057],[.043,-.049],[.066,.008],[.024,.059],[-.037,.047]])],
}
HELD_OUT = ('asymmetric', 'hexagon')


def outline(shape):
    return unary_union([Polygon(part) for part in SHAPES[shape]])


def footprint(shape, xy, yaw):
    from shapely.affinity import rotate, translate
    return translate(rotate(outline(shape), yaw, origin=(0,0), use_radians=True), *xy)


TABLE_REGION = box(-.25,-.30,.25,.22)
