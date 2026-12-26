"""Paints one insect atlas: python insect_textures.py bee|ladybug|dragonfly|grasshopper out.png
RGBA: alpha below 1 only on the clear wing membranes."""
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree
import insect_shape as shape

kind, out = sys.argv[1:3]
rng = np.random.default_rng(11)
N = shape.ATLAS[kind]
atlas = np.zeros((N, N, 4)); atlas[...] = [.05, .04, .03, 1]
c = lambda r, g, b: np.array([r, g, b]) / 255.


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(size, cell, across=None):
    k = (cell, across or cell)
    small = rng.standard_normal((int(size[0] / k[0]) + 4, int(size[1] / k[1]) + 4))
    big = zoom(small, k, order=1 if min(k) < 3 else 3)[:size[0], :size[1]]
    return big / big.std()


def mix(col, colour, mask):
    return col + (np.asarray(colour) - col) * np.asarray(mask)[..., None]


def part(name, paint):
    x, y, w, h = shape.PARTS[kind][name]
    v, u = np.mgrid[0:h, 0:w] / np.array([h - 1., w - 1.])[:, None, None]
    atlas[y:y + h, x:x + w, :3] = np.broadcast_to(paint(u, v, (h, w)), (h, w, 3)).clip(0, 1)


def distance(X, Y, line):
    best = np.full(X.shape, 1e9)
    for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
        dx, dy = bx - ax, by - ay
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / (dx * dx + dy * dy + 1e-12), 0, 1)
        best = np.minimum(best, np.hypot(X - ax - t * dx, Y - ay - t * dy))
    return best


def clear_wing(name, vein, membrane, alpha, width, cell=0., stigma=None):
    left, top, px = shape.WING_RECT[kind][name]
    x0, y0, x1, y1 = shape.wing_box(kind, name)
    w, h = int((x1 - x0) * px), int((y0 - y1) * px)
    j, i = np.meshgrid(np.arange(w), np.arange(h))
    X, Y = x0 + (j + .5) / px, y0 - (i + .5) / px
    lead, trail, lines = shape.WINGS[kind][name]
    rim = distance(X, Y, shape.spline(lead + trail, 1.))
    front = distance(X, Y, shape.spline(lead, 1.))
    d = np.min([distance(X, Y, shape.spline(l, 1.5)) for l in lines], 0)
    line = 1 - smooth(width * .7, width * 1.3, d)
    line = np.maximum(line, 1 - smooth(width * 1.2, width * 1.9, front))
    line = np.maximum(line, 1 - smooth(width * .6, width * 1.1, rim))
    if cell:            # the net of a dragonfly: Voronoi cells, small towards the rim, brick-like along the front
        pts = []
        while len(pts) < 5200:
            q = rng.uniform((x0, y1), (x1, y0), (4000, 2))
            for p in q: pts.append(p)
        pts = np.array(pts[:int((x1 - x0) * (y0 - y1) / cell ** 2)])
        grid = np.stack([X.ravel(), Y.ravel()], 1)
        for _ in range(3):                       # relax to even cells
            sample = rng.uniform((x0, y1), (x1, y0), (60000, 2))
            near = cKDTree(pts).query(sample)[1]
            n = np.bincount(near, minlength=len(pts)).clip(1)
            pts = np.stack([np.bincount(near, sample[:, k], len(pts)) / n for k in (0, 1)], 1)
        dist, idx = cKDTree(pts).query(grid, 2)
        a, b = pts[idx[:, 0]], pts[idx[:, 1]]
        edge = ((dist[:, 1] ** 2 - dist[:, 0] ** 2) / (2 * np.linalg.norm(a - b, axis=1) + 1e-9)).reshape(X.shape)
        net = 1 - smooth(width * .22, width * .5, edge)
        rung = np.abs(((X + .25 * np.floor(Y)) / 1.15) % 1 - .5) * 1.15
        net = np.where(front < 1.1, 1 - smooth(width * .25, width * .5, rung), net)
        line = np.maximum(line, net * .9)
    col = mix(np.ones((h, w, 3)) * membrane, vein, line)
    sheen = .5 + .5 * np.sin(X * 1.1 + Y * 2.3 + noise((h, w), 90))
    col = np.where(line[..., None] < .3, mix(col, c(190, 220, 235), sheen * .35), col)
    al = np.maximum(alpha * (1 + .15 * noise((h, w), 60)), line)
    if stigma:
        a, b = stigma
        s = smooth(a, a + .2, X) * smooth(b, b - .2, X) * (1 - smooth(.95, 1.1, front))
        col, al = mix(col, c(64, 38, 20), s), np.maximum(al, s * .97)
    for box in shape.PARTS[kind].values():
        assert top + h <= box[1] or left + w <= box[0], (name, 'covers a body part', top + h, box)
    atlas[top:top + h, left:left + w, :3] = col
    atlas[top:top + h, left:left + w, 3] = al.clip(0, 1)


def facets(colour, dark, n):
    def paint(u, v, size):
        gx, gy = u * n, v * n / .87
        gx = gx + .5 * (np.floor(gy) % 2)
        r = np.hypot(gx % 1 - .5, gy % 1 - .5)
        col = mix(np.ones(size + (3,)) * colour, dark, smooth(.32, .6, r) * .75)
        return col * (1 + .12 * noise(size, 30))[..., None].clip(.6, 1.5)
    return paint


def plain(colour, amount=.12, cell=8):
    return lambda u, v, size: np.ones(size + (3,)) * colour * (1 + amount * noise(size, cell))[..., None].clip(.4, 1.7)


def legs(joints, a, b):
    """Two colours alternating along the leg."""
    def paint(u, v, size):
        k = sum(smooth(j - .015, j + .015, v) for j in joints) % 2
        return mix(np.ones(size + (3,)) * a, b, k) * (1 + .1 * noise(size, 10))[..., None].clip(.5, 1.5)
    return paint


back = lambda u: .5 + .5 * np.cos((u - .5) * 2 * np.pi)       # 1 on top, 0 below

if kind == 'ladybug':
    def elytron(u, v, size):
        lift = np.vectorize(shape.dome)
        x, y, z = lift(u[::8, ::8], v[::8, ::8])
        f = lambda q: zoom(q, (size[0] / q.shape[0], size[1] / q.shape[1]), order=1)[:size[0], :size[1]]
        x, y, z = f(x), f(y), f(z)
        col = np.ones(size + (3,)) * c(196, 26, 12)
        col = mix(col, c(224, 62, 18), smooth(.2, .9, u) * .5)
        col *= (1 + .05 * noise(size, 40) + .03 * noise(size, 5))[..., None]
        spots = [(0, -1.75, .78, 1), (1.45, -.55, .74, 1), (1.05, 1.75, .80, 1), (2.45, 1.15, .62, 1)]
        for sx, sy, r, _ in spots:
            top = 1.05 + 2.75 * np.sqrt(max(0, 1 - (sx / 3) ** 2 - ((sy - .75) / 3.55) ** 2))
            d = np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + (z - top) ** 2) + .035 * noise(size, 18)
            col = mix(col, c(20, 13, 12), 1 - smooth(r - .05, r + .05, d))
        shoulder = np.sqrt((x - .62) ** 2 + (y + 2.05) ** 2)
        col = mix(col, c(242, 226, 200), (1 - smooth(.22, .34, shoulder)) * (np.abs(x - .62) < .5) * .0)
        col = mix(col, c(90, 10, 8), (1 - smooth(.0, .018, u)) * .8 + smooth(.965, .99, u) * .6)
        pit = noise(size, 3)
        return col * (1 - .10 * smooth(1.2, 2.2, pit))[..., None]
    part('elytron', elytron)
    def pronotum(u, v, size):
        side = np.abs(u - .5)
        white = smooth(.13, .17, side) * smooth(.34, .30, side) * smooth(.62, .5, v + .02 * noise(size, 20)) * smooth(.02, .1, v)
        return mix(np.ones(size + (3,)) * c(20, 15, 14), c(240, 230, 208), white) * (1 + .05 * noise(size, 6))[..., None]
    part('pronotum', pronotum)
    def head(u, v, size):
        spot = np.minimum(np.hypot((u - .40) / .055, (v - .45) / .16), np.hypot((u - .60) / .055, (v - .45) / .16))
        return mix(np.ones(size + (3,)) * c(20, 15, 14), c(238, 228, 206), 1 - smooth(.8, 1.1, spot))
    part('head', head)
    part('belly', lambda u, v, s: mix(plain(c(26, 18, 16))(u, v, s), c(70, 30, 18), smooth(.4, .5, np.abs((v * 6) % 1 - .5)) * .5))
    part('dark', plain(c(24, 18, 16))); part('eye', facets(c(26, 22, 22), c(8, 7, 7), 14))
    part('leg', legs([.62], c(24, 18, 16), c(84, 48, 26)))
    clear_wing('hind', c(70, 44, 24), c(150, 120, 86), .34, .07)

if kind == 'bee':
    part('thorax', lambda u, v, s: mix(np.ones(s + (3,)) * c(52, 36, 22), c(152, 106, 50), smooth(.1, .8, back(u)) * .8) * (1 + .22 * noise(s, 22, 2))[..., None].clip(.4, 1.7))
    def abdomen(u, v, size):
        k = v * 6.0 + .05 * noise(size, 24)
        seg, t = np.floor(k), k % 1
        amber, dark = c(188, 104, 28), c(30, 19, 13)
        share = np.select([seg < 1, seg < 2, seg < 3, seg < 4, seg < 5], [.62, .60, .48, .34, .24], .0)
        col = mix(np.ones(size + (3,)) * amber, dark, smooth(share - .07, share + .07, t))
        col = mix(col, c(214, 176, 112), smooth(.13, .04, t) * smooth(.4, 1, k) * .75)       # felt rows
        col = mix(col, c(122, 78, 36), smooth(.4, .05, back(u)) * .55)
        return col * (1 + .10 * noise(size, 16, 2))[..., None].clip(.5, 1.5)
    part('abdomen', abdomen)
    part('head', lambda u, v, s: mix(plain(c(34, 25, 19))(u, v, s), c(150, 112, 62), smooth(.5, .9, v) * .55))
    part('eye', facets(c(46, 32, 26), c(14, 10, 9), 26)); part('dark', plain(c(30, 21, 16))); part('hair', plain(c(176, 128, 64), .2))
    part('leg', legs([.45, .55], c(40, 27, 18), c(92, 58, 28))); part('basket', plain(c(232, 158, 34), .22, 6))
    clear_wing('fore', c(82, 52, 26), c(196, 184, 160), .13, .075); clear_wing('hind', c(82, 52, 26), c(196, 184, 160), .13, .07)

if kind == 'dragonfly':
    green, blue, black = c(112, 152, 44), c(48, 124, 196), c(18, 17, 16)
    def thorax(u, v, size):
        side = np.abs(u - .5) * 2
        wob = .015 * noise(size, 40)
        col = np.ones(size + (3,)) * green
        for at, w in ((.0, .03), (.20, .035), (.47, .045), (.70, .04)):
            col = mix(col, black, 1 - smooth(w, w + .025, np.abs(side - at - .10 * (v - .5) + wob)))
        col = mix(col, blue, smooth(.72, .9, v) * smooth(.3, .1, side) * .8)
        return mix(col, c(92, 80, 50), smooth(.8, .95, side) * .7) * (1 + .07 * noise(size, 12))[..., None]
    part('thorax', thorax)
    def abdomen(u, v, size):
        side, k = np.abs(u - .5) * 2, v * 10
        t = k % 1
        wob = .02 * noise(size, 26)
        col = mix(np.ones(size + (3,)) * blue, c(96, 160, 90), smooth(.18, .02, v))
        width = .10 + .16 * smooth(.55, 1., t) + .10 * smooth(.25, .0, t)
        col = mix(col, black, 1 - smooth(width, width + .05, side + wob))
        col = mix(col, black, smooth(.955, .985, t) + smooth(.03, .01, t))
        col = mix(col, black, smooth(.62, .74, side + wob))
        col = mix(col, black, smooth(.93, .97, v))
        return col * (1 + .07 * noise(size, 14))[..., None]
    part('abdomen', abdomen)
    part('head', lambda u, v, s: mix(plain(c(176, 182, 84))(u, v, s), black, smooth(.25, .15, v)))
    def eye(u, v, size):
        col = facets(c(70, 120, 150), c(30, 56, 76), 54)(u, v, size)
        return mix(col, c(120, 138, 60), smooth(.5, .85, v) * .8)
    part('eye', eye); part('dark', plain(black)); part('leg', legs([.3], c(70, 50, 30), black))
    clear_wing('fore', c(34, 26, 20), c(214, 212, 190), .07, .13, 1.0, (37.5, 41.8))
    clear_wing('hind', c(34, 26, 20), c(214, 212, 190), .07, .13, 1.15, (35.5, 39.8))

if kind == 'grasshopper':
    green, pale, brown = c(98, 134, 42), c(176, 184, 98), c(110, 82, 46)
    def speck(col, size, k=1.):
        col = mix(col, c(60, 74, 26), smooth(1.0, 2.2, noise(size, 7)) * .5 * k)
        return col * (1 + .06 * noise(size, 26) + .04 * noise(size, 3))[..., None].clip(.5, 1.5)
    def body(u, v, size):
        side = np.abs(u - .5) * 2
        col = mix(np.ones(size + (3,)) * green, pale, smooth(.55, .9, side))
        ring = smooth(.40, .49, np.abs((v * 11) % 1 - .5))
        return speck(mix(col, c(66, 80, 28), ring * .6), size)
    part('body', body)
    def pronotum(u, v, size):
        side = np.abs(u - .5) * 2
        col = mix(np.ones(size + (3,)) * green, brown, 1 - smooth(.20, .26, side + .01 * noise(size, 20)))
        col = mix(col, c(222, 214, 150), 1 - smooth(.02, .045, np.abs(side - .27 - .05 * np.cos(v * 6))))
        col = mix(col, c(40, 34, 22), (1 - smooth(.0, .05, np.abs(side - .36 - .05 * np.cos(v * 6)))) * .8)
        col = mix(col, c(54, 60, 26), (1 - smooth(.004, .014, np.abs(v - .55 - .04 * side))) * .8)
        return speck(mix(col, pale, smooth(.7, .95, side) * .6), size)
    part('pronotum', pronotum)
    def head(u, v, size):
        side = np.abs(u - .5) * 2
        col = mix(np.ones(size + (3,)) * green, pale, smooth(.45, .9, v) * .6)
        return speck(mix(col, brown, (1 - smooth(.12, .2, side)) * smooth(.5, .2, v) * .8), size)
    part('head', head)
    def femur(u, v, size):
        side = np.abs(u - .5) * 2                    # chevrons on the flat outer face
        chev = np.abs(((v * 15 + 2.2 * np.abs(((u * 2) % 1) - .5)) % 1) - .5)
        col = mix(np.ones(size + (3,)) * c(122, 150, 56), c(66, 86, 30), smooth(.30, .46, chev) * .75)
        col = mix(col, pale, (1 - smooth(.05, .12, np.abs(((u * 2) % 1) - .5))) * .6)
        return speck(mix(col, c(52, 38, 24), smooth(.90, .94, v)), size, .5)
    part('femur', femur)
    part('shin', lambda u, v, s: mix(plain(c(186, 74, 40))(u, v, s), c(40, 28, 20), smooth(.06, .03, v)))
    part('leg', legs([.5], c(116, 140, 60), c(128, 104, 58))); part('dark', plain(c(38, 28, 20)))
    part('eye', facets(c(112, 78, 46), c(54, 36, 22), 18))
    clear_wing('hind', c(76, 60, 36), c(196, 196, 160), .22, .10)
    clear_wing('fore', c(86, 96, 38), c(118, 132, 58), 1., .10, .55)
    left, top, px = shape.WING_RECT[kind]['fore']
    x0, y0, x1, y1 = shape.wing_box(kind, 'fore')
    w, h = int((x1 - x0) * px), int((y0 - y1) * px)
    tile = atlas[top:top + h, left:left + w]
    tile[..., 3] = 1
    blot = smooth(.9, 1.5, noise((h, w), 46, 80)); tile[..., :3] = mix(tile[..., :3], c(74, 56, 32), blot * .75)

im = Image.fromarray((atlas.clip(0, 1) * 255 + .5).astype('uint8'), 'RGBA')
im.save(out, optimize=False)
