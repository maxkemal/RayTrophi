"""Wing outlines, veins and atlas layout of the small tortoiseshell (Aglais urticae).

Millimetres, left wing: x outward, y forward, origin at the wing joint. Pure
Python, shared by butterfly_textures.py and butterfly.py (Blender).
"""
FORE = dict(
    lead=[(0, .7), (3, 2.7), (8, 6.1), (14, 9.7), (19, 12.3), (22.5, 13.3), (24, 12.7)],
    outer=[(24.7, 11.4), (24.1, 9.6), (22.6, 7.6), (21.8, 5.2), (21.4, 2.6), (20.8, 0), (19.6, -2.3)],
    trail=[(14, -2.2), (8, -1.6), (3, -1.1), (0, -.8)],
    veins=[[(0, .5), (6, 4.6), (13, 9.0)], [(.4, .2), (6, 3.3), (12.2, 6.4), (17, 9.6), (23.3, 13.0)],
           [(8, 4.4), (16.5, 11.0)], [(12.2, 6.4), (19.5, 12.4)], [(17, 9.6), (24.6, 11.2)],
           [(12.2, 6.2), (18, 7.9), (23.6, 8.9)], [(12.1, 5), (17, 5.9), (22.2, 6.4)],
           [(.4, 0), (6.5, 1.5), (11.6, 2.7), (16.5, 3.5), (21.6, 3.8)], [(12.2, 6.4), (12.0, 5), (11.6, 2.7)],
           [(9.8, 2.2), (15, 1.9), (21.1, 1.2)], [(6.5, 1.5), (13, .5), (20.2, -1.1)],
           [(.4, -.3), (8, -.9), (19.4, -2.1)]],
    ends=[(24.6, 11.2), (23.6, 8.9), (22.2, 6.4), (21.6, 3.8), (21.1, 1.2), (20.2, -1.1), (19.6, -2.3)],
)
HIND = dict(
    lead=[(0, .6), (3, 1.9), (8, 3.1), (13, 3.3), (16.6, 2.2)],
    outer=[(18.4, -.3), (18.7, -3.6), (18.0, -6.8), (17.9, -8.8), (18.6, -10.3), (16.8, -10.8), (14.4, -13),
           (11.2, -15.4), (8, -16.4)],
    trail=[(5, -14.6), (3, -10), (1.2, -5), (0, -1.4)],
    veins=[[(0, 0), (5, 1.6), (13.5, 3.2)], [(0, -.2), (5, -.7), (12, .5), (17.4, 1.2)],
           [(5, -.7), (8, -1.5), (13, -1.9), (18.7, -2.2)], [(8, -1.5), (8, -2.7), (7, -4)],
           [(8, -2.7), (13, -4.2), (18.4, -5.4)], [(0, -.6), (5, -3), (7, -4), (12, -7), (18.4, -10.2)],
           [(6.6, -3.8), (11, -8), (15, -12.4)], [(5, -3), (8, -9), (11.3, -15.3)],
           [(.3, -1), (4, -8), (7.2, -16)], [(.2, -1.2), (2.4, -6), (4, -12.4)]],
    ends=[(17.4, 1.2), (18.7, -2.2), (18.4, -5.4), (18.4, -10.2), (15, -12.4), (11.3, -15.3), (7.2, -16)],
)
ATLAS, PX = 2048, 39.0          # pixels, pixels per millimetre
MARGIN = .35                    # painted past the outline, millimetres
# top left corner in the atlas and the millimetres it stands for
RECT = {('fore', 0): (4, 4), ('fore', 1): (1028, 4), ('hind', 0): (4, 660), ('hind', 1): (780, 660)}
CORNER = {'fore': (-.6, 13.8), 'hind': (-.6, 3.9)}
SIZE = {'fore': (25.8, 16.6), 'hind': (19.6, 20.9)}
BODY = (1560, 664, 480, 800)    # x, y, w, h: body, u around, v along (0 = head)
FLAT = {'black': (100, 1600), 'bone': (300, 1600), 'eye': (500, 1500, 360, 360), 'antenna': (900, 1500, 64, 360)}


def spline(points, step=.35):
    """Catmull-Rom through the points, resampled about every `step`."""
    p = [points[0]] + list(points) + [points[-1]]
    out = [points[0]]
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        n = max(1, round((((c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2) ** .5) / step))
        for k in range(1, n + 1):
            t = k / n
            out.append(tuple(.5 * (2 * b[j] + (c[j] - a[j]) * t + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t * t
                                   + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t ** 3) for j in (0, 1)))
    return out


def wing(name):
    return FORE if name == 'fore' else HIND


def outline(name, step=.35):
    """Closed outline: (points, index of the first and the last outer margin point)."""
    w = wing(name)
    whole = spline(w['lead'] + w['outer'] + w['trail'], step)
    near = lambda q: min(range(len(whole)), key=lambda i: (whole[i][0] - q[0]) ** 2 + (whole[i][1] - q[1]) ** 2)
    return whole, near(w['lead'][-1]), near(w['outer'][-1])


def uv(name, under, x, y):
    left, top = RECT[name, under]
    cx, cy = CORNER[name]
    return (left + (x - cx) * PX) / ATLAS, (top + (cy - y) * PX) / ATLAS
