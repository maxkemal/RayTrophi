"""World-space additions to the existing RTP8 station. All dimensions in metres."""
from math import cos, pi, sin
import numpy as np
from build_scene import Mesh, EDGE, RUBBER, ORANGE, AMBER, ENAMEL

STEEL, PALE, TREAD, RUST = 120, 153, 154, 155


def tube(mesh, start, end, radius, slot, sides=6):
    a, b = np.asarray(start), np.asarray(end)
    axis = (b-a) / np.linalg.norm(b-a)
    u = np.cross(axis, [0, 1, 0] if abs(axis[1]) < .95 else [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ring = [radius*(u*cos(t)+v*sin(t)) for t in np.arange(sides)*2*pi/sides]
    for i, p in enumerate(ring):
        q = ring[(i+1) % sides]
        mesh.face([a+p, a+q, b+q, b+p], slot)
    mesh.face([a+p for p in reversed(ring)], slot)
    mesh.face([b+p for p in ring], slot)


def mast(m, x, z, base, levels):
    def corner(i, k):
        w = 1.28 - .95*k/levels
        return np.array([x+w*(1 if i in (1, 2) else -1), base+k*2.35,
                         z+w*(1 if i in (2, 3) else -1)])
    for k in range(levels):
        paint = ORANGE if k % 4 >= 2 else PALE
        for i in range(4):
            j = (i+1) % 4
            a, b = corner(i, k), corner(j, k)
            c, d = corner(i, k+1), corner(j, k+1)
            for p, q, r in [(a, c, .095), (c, d, .065), (a, d, .043), (b, c, .043)]:
                tube(m, p, q, r, paint)
    top = base + 2.35*levels
    tube(m, [x, top-.25, z], [x, top+3, z], .08, EDGE)
    for i in (-1, 1):
        m.box((x+i*.72, top-1.55, z), (.38, 2.3, .25), ENAMEL, .06)
        m.box((x, top-1.55+i*.7, z), (1.55, .09, .12), EDGE)
    m.box((x, top+3.06, z), (.24, .24, .24), AMBER, .045)


def dish(m, x, y, z, radius):
    # Rotational paraboloid with a stiff rear frame and a three-strut receiver.
    c = np.array([x, y, z])
    n = np.array([-.48, .64, .60])
    v = np.cross(n, [.78, 0., .624])
    v /= np.linalg.norm(v)
    u = np.cross(v, n)
    def point(k, f):
        angle = k*pi/16
        return c + radius*(f*(u*cos(angle)+v*sin(angle)) + n*.285*f*f)
    for k in range(32):
        for j in range(6):
            polygon = [point(k, j/6), point(k, (j+1)/6), point(k+1, (j+1)/6)]
            if j:
                polygon.append(point(k+1, j/6))
            m.face(polygon, PALE if k % 8 else ENAMEL)
            m.face([p-n*.045 for p in reversed(polygon)], STEEL)
        tube(m, point(k, 1), point(k+1, 1), .065, EDGE)
        if k % 2 == 0:
            tube(m, c-n*.48, point(k, 1)-n*.055, .054, STEEL)
    for k in (2, 13, 24):
        tube(m, point(k, .91), c+n*radius*.87, .049, EDGE)
    tube(m, c+n*radius*.79, c+n*radius*.96, .24, ORANGE, 12)
    tube(m, c-[0, 4.2, 0], c, .48, STEEL, 16)
    m.box((x, y-3.76, z), (3.4, .88, 3.4), TREAD, .1)


def station():
    roof = Mesh("ss_ext_roofs")
    # The roof slabs stay above the interior ceilings, including the split transfer halls.
    for x0, x1, z0, z1, h in [
            (-2.8, 2.8, -11, 4.5, 3.39), (2.8, 7.9, 1.72, 4.5, 3.39),
            (7.9, 11.1, 2, 7.3, 3.39), (11.1, 17.8, -.5, 6.7, 3.85),
            (17.8, 26.2, -.5, 6.7, 4.4), (26.2, 39.1, -.64, 6.73, 5),
            (8.97, 18.25, -17.14, -6.86, 5.6), (18.25, 28.2, -17.03, -6.97, 5.1),
            (28.2, 39.03, -17.14, -6.86, 5.3), (14, 33, -22, -17.2, 3.8),
            (11.1, 17.8, -6.86, -.5, 3.65), (30, 34, -6.86, -.64, 3.5)]:
        x, z, w, d = (x0+x1)/2, (z0+z1)/2, x1-x0, z1-z0
        roof.box((x, h+.105, z), (w+.31, .2, d+.31), STEEL)
        for a in (z0-.15, z1+.15):
            roof.box((x, h+.24, a), (w+.42, .28, .14), TREAD)
        for a in (x0-.15, x1+.15):
            roof.box((a, h+.24, z), (.14, .28, d+.14), TREAD)
    face = Mesh("ss_ext_facade")
    for x0, x1, z, h in [(-2.8, 7.9, 4.5, 3.4), (7.9, 11.1, 7.3, 3.4),
                         (11.1, 17.8, 6.7, 3.85), (17.8, 26.2, 6.7, 4.4),
                         (26.2, 39.1, 6.73, 5)]:
        count = round((x1-x0)/1.45)
        w = (x1-x0)/count
        for k in range(count):
            x = x0+w*(k+.5)
            face.box((x, h/2-.12, z+.105), (w-.025, h+.21, .19), PALE if k%4 else STEEL)
            face.box((x, .32, z+.24), (w-.016, 1.12, .16), TREAD)
            face.box((x, h-.55, z+.24), (w-.01, .19, .11), ORANGE)
            if k%2 == 0:
                face.box((x-w/2, h/2, z+.29), (.16, h, .29), EDGE)
    bay = Mesh("ss_ext_bay07")
    bay.box((32, 1.83, 7.23), (6.32, 4.08, .32), RUBBER)
    for i in range(18):
        bay.box((32, -.07+.2*i, 7.42), (5.51, .183, .12), STEEL if i > 2 else ORANGE)
    for x in (28.94, 35.06):
        bay.box((x, 1.86, 7.51), (.57, 4.27, .59), RUST, .08)
        bay.box((x, 2.38, 7.82), (.09, 1.43, .05), AMBER)
        for z in (9.4, 11.5):
            tube(bay, (x, -.26, z), (x, .9, z), .132, ORANGE, 10)
            tube(bay, (x, .48, z), (x, .68, z), .14, RUBBER, 10)
    bay.box((32, 4.07, 8.39), (7.66, .28, 3.22), TREAD)
    bay.box((32, 4.07, 10.015), (7.68, .18, .06), ORANGE)
    for x in (29.6, 32, 34.4):
        bay.box((x, 3.905, 9.6), (1.34, .064, .2), AMBER)
    # Oversized enamel 07 identifier on a charcoal parapet.
    bay.box((37.19, 2.61, 7.03), (2.89, 2.67, .24), RUBBER)
    for x, digits in [(36.53, 'abcdef'), (37.85, 'abc')]:
        for code, dx, dy in zip('abcdef', (0,.45,.45,0,-.45,-.45), (.9,.45,-.45,-.9,-.45,.45)):
            if code in digits:
                size = (1.03,.18,.07) if dx == 0 else (.18,.78,.07)
                bay.box((x+dx, 2.61+dy, 7.18), size, ENAMEL)
    radio = Mesh("ss_ext_radio")
    mast(radio, 13.6, -12, 5.8, 10)
    dish(radio, 33.4, 9.4, 1.8, 4.15)
    dish(radio, 23, 9.5, -11.5, 3.4)
    plant = Mesh("ss_ext_plant")
    for x in (13.4, 16, 19.3, 21.9, 24.5):
        base = 4.06 if x < 18 else 4.61
        plant.box((x, base+.71, 3), (2.3, 1.42, 3), STEEL, .08)
        for y in np.arange(.2, 1.3, .135):
            plant.box((x, base+y, 4.56), (2.05, .072, .14), RUBBER)
        tube(plant, (x, base+1.42, 3), (x, base+1.71, 3), .91, EDGE, 16)
        tube(plant, (x, base+1.71, 3), (x, base+1.73, 3), .78, RUBBER, 16)
    for z in (5.88, -.1):
        for x in range(27, 40, 2):
            plant.box((x, 5.78, z), (.07, 1.16, .07), EDGE)
        for y in (5.85, 6.33):
            plant.box((33, y, z), (12.1, .065, .065), ORANGE)
    return [roof, face, bay, radio, plant]
