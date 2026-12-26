"""Paints the wing atlas: python butterfly_textures.py out.png"""
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom, map_coordinates
from butterfly_shape import *

rng = np.random.default_rng(7)
atlas = np.zeros((ATLAS, ATLAS, 3)) + [.05, .035, .025]
c = lambda r, g, b: np.array([r, g, b]) / 255.


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(shape, cell):
    small = rng.standard_normal((int(shape[0] / cell) + 4, int(shape[1] / cell) + 4))
    big = zoom(small, cell, order=3)[:shape[0], :shape[1]]
    return big / big.std()


def distance(X, Y, line):
    best, where = np.full(X.shape, 1e9), np.zeros(X.shape)
    s = 0.
    for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
        dx, dy = bx - ax, by - ay
        length = np.hypot(dx, dy) + 1e-9
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / length ** 2, 0, 1)
        d = np.hypot(X - ax - t * dx, Y - ay - t * dy)
        where = np.where(d < best, s + t * length, where)
        best = np.minimum(best, d)
        s += length
    return best, where


def paint(name, under):
    w = wing(name)
    width, height = (int(v * PX) for v in SIZE[name])
    j, i = np.meshgrid(np.arange(width), np.arange(height))
    cx, cy = CORNER[name]
    x, y = cx + (j + .5) / PX, cy - (i + .5) / PX
    shape = x.shape
    vein = np.min([distance(x, y, spline(v, 1.5))[0] for v in w['veins']], 0)
    # Scales end in ragged edges: patterns are looked up through a fine wobble.
    x = x + .05 * noise(shape, 9) + .03 * rng.standard_normal(shape)
    y = y + .05 * noise(shape, 9) + .03 * rng.standard_normal(shape)
    pts, a, b = outline(name)
    margin = pts[a:b + 1]
    d, s = distance(x, y, margin)
    ends = np.array([distance(np.array([[q[0]]]), np.array([[q[1]]]), margin)[1][0, 0] for q in w['ends']])
    ends = np.unique(np.concatenate([[0.], ends, [s.max()]]))
    k = np.clip(np.searchsorted(ends, s) - 1, 0, len(ends) - 2)
    t = (s - ends[k]) / np.maximum(ends[k + 1] - ends[k], 1e-3)      # 0..1 between two veins
    col = np.zeros(shape + (3,))

    def lay(mask, colour):
        col[:] = col * (1 - mask[..., None]) + np.asarray(colour) * mask[..., None]

    def spot(px, py, rx, ry, angle=0., soft=.18):
        q = np.radians(angle)
        u, v = (x - px) * np.cos(q) + (y - py) * np.sin(q), (y - py) * np.cos(q) - (x - px) * np.sin(q)
        r = (np.abs(u / rx) ** 2.6 + np.abs(v / ry) ** 2.6) ** (1 / 2.6)
        return 1 - smooth(1 - soft, 1 + soft, r)

    arc = np.abs(2 * t - 1)
    black, blue = c(24, 17, 15), c(92, 142, 205)
    if not under:
        orange = c(216, 92, 24)
        col[:] = orange
        lay(np.clip(.5 + .28 * noise(shape, 60), 0, 1) * .35, c(232, 122, 38))
        if name == 'fore':
            lay(spot(4, 1.2, 4.6, 2.8, 25, .5) * .75, c(120, 62, 30))
            yellow = c(240, 190, 84)
            for px, py, rx, ry in ((7.3, 4.0, 1.5, 1.9), (11.3, 6.6, 1.45, 2.3), (15.6, 8.9, 1.5, 2.3)):
                lay(spot(px, py, rx, ry, 28, .3), yellow)
            lay(spot(4.7, 2.7, 1.25, 1.7, 28), black)
            lay(spot(9.3, 5.5, 1.25, 2.0, 28), black)
            lay(spot(13.6, 8.1, 1.35, 2.7, 25), black)
            lay(spot(18.1, 10.3, 1.6, 2.6, 28), black)
            lay(spot(20.4, 11.0, .75, 1.35, 20, .25), c(247, 241, 226))
            lay(spot(10.4, -.4, 2.3, 1.5, -4), black)
            lay(spot(13.4, -.6, .9, 1.2, 0, .4), yellow)
            lay(spot(15.6, 2.7, .85, .75), black)
            lay(spot(15.2, .7, .8, .7), black)
        else:
            dark = 1 - smooth(-.5, .9, np.hypot(x * .95, y * .8) - 8.6 - .35 * noise(shape, 40))
            lay(dark, c(44, 30, 24))
            lay(spot(11.2, 2.6, 2.6, 1.2, 5, .4), c(240, 190, 84))
            lay(smooth(3.4, 1.4, x) * .8, c(116, 92, 66))
        # border, from the inside out
        lay(1 - smooth(-.12, .12, d - (2.75 + .45 * (1 - arc ** 2))), black)
        moon = np.hypot((t - .5) * 2 / .62, (d - 1.72 - .28 * (1 - arc)) / .47)
        lay(1 - smooth(.72, 1.1, moon), blue * (.92 + .16 * noise(shape, 14).clip(-1, 1))[..., None].mean())
        lay((1 - smooth(-.05, .08, d - 1.02)) * 1., c(92, 62, 42))
        lay((1 - smooth(.03, .10, np.abs(d - .66))) * .85, black)
        lay((1 - smooth(-.03, .05, d - .3)), c(58, 42, 32))
        lay((1 - smooth(-.03, .05, d - .26)) * smooth(.75, .35, arc) * .8, c(196, 172, 140))
        lay((1 - smooth(.05, .13, vein)) * .55 * smooth(2, 4, d), c(110, 44, 14))
    else:
        # Folded, it is a dead leaf: this is what one sees of a butterfly at rest.
        grain = noise((shape[0], shape[1] // 4 + 8), 2)
        streak = zoom(grain, (1, 4), order=1)[:shape[0], :shape[1]]
        pale, brown = c(176, 146, 104), c(62, 44, 32)
        if name == 'fore':
            col[:] = c(190, 142, 82)
            for px, py, rx, ry in ((4.7, 2.7, 1.3, 1.9), (9.3, 5.5, 1.3, 2.1), (14.2, 8.3, 1.6, 2.9)):
                lay(spot(px, py, rx, ry, 28, .3), brown)
            lay(smooth(17.4, 19.6, x + .15 * y) * smooth(4, 8, y), c(96, 72, 52))
            lay(spot(20.4, 11.0, .8, 1.3, 20, .4) * .7, c(214, 196, 162))
            lay(spot(3, .6, 4, 2.2, 25, .5) * .7, c(104, 76, 52))
        else:
            inner = 1 - smooth(-.35, .35, np.hypot(x * .95, y * .8) - 9.0 - .5 * noise(shape, 30))
            col[:] = pale
            lay(inner, brown)
            lay((1 - smooth(.05, .4, np.abs(np.hypot(x * .95, y * .8) - 9.2 - .5 * noise(shape, 30)))) * .6, c(28, 19, 15))
        lay((1 - smooth(-.2, .25, d - 2.3 - .3 * (1 - arc))) * .8, c(74, 54, 40))
        moon = np.hypot((t - .5) * 2 / .7, (d - 1.75) / .28)
        lay((1 - smooth(.6, 1.2, moon)) * .7, c(66, 82, 100))
        lay((1 - smooth(-.03, .06, d - .75)) * .8, c(140, 112, 80))
        lay((1 - smooth(-.03, .05, d - .28)), c(66, 48, 36))
        col *= (1 + .085 * streak + .10 * noise(shape, 22) + .07 * noise(shape, 7))[..., None].clip(.45, 1.6)
        lay((1 - smooth(.05, .14, vein)) * .45, c(52, 37, 28))
        lay((1 - smooth(.10, .32, np.abs(vein - .2))) * .16, c(214, 190, 150))
    # Rows of scales across the wing, 0.11 mm apart, each scale a touch different.
    r, q = np.hypot(x, y - 1), np.arctan2(y - 1, x + 2)
    row = r / .115
    scale = np.floor(row) * 131 + np.floor(q * r / .085 + .5 * (np.floor(row) % 2)) * 17
    tone = np.modf(np.abs(np.sin(scale) * 43758.5453))[0]
    col *= (1 + .16 * (tone - .5) + .10 * (np.modf(np.abs(row))[0] - .5))[..., None]
    relief = gaussian_filter(np.exp(-(vein / .11) ** 2), 1.2)
    col *= (1 + 1.6 * (relief - np.roll(relief, (3, 2), (0, 1))))[..., None].clip(.7, 1.35)
    return col


for (name, under), (left, top) in RECT.items():
    tile = paint(name, under)
    atlas[top:top + tile.shape[0], left:left + tile.shape[1]] = tile

# Body: dark, olive-brown hair on the thorax, faint rings on the abdomen.
bx, by, bw, bh = BODY
v, u = np.mgrid[0:bh, 0:bw] / [[[bh]], [[bw]]]
hair = zoom(rng.standard_normal((bh // 14 + 2, bw)), (14, 1), order=1)[:bh, :bw]
hair /= hair.std()
back = .5 + .5 * np.cos((u - .5) * 2 * np.pi)
body = c(46, 34, 27) * np.ones((bh, bw, 1))
body += (c(128, 100, 66) - body) * (smooth(.12, .2, v) * smooth(.52, .40, v) * (.45 + .4 * back))[..., None]
ring = smooth(.35, .5, np.abs(np.modf((v - .46) * 13)[0] - .5)) * (v > .46)
body += (c(118, 92, 66) - body) * (ring * .45)[..., None]
body += (c(150, 122, 90) - body) * (smooth(.3, .5, v) * smooth(.45, .0, back) * .4)[..., None]
atlas[by:by + bh, bx:bx + bw] = body * (1 + .22 * hair)[..., None].clip(.4, 1.8)


def flat(key, colour, r=60):
    px, py = FLAT[key][:2]
    atlas[py - r:py + r, px - r:px + r] = colour


flat('black', c(38, 29, 24))
flat('bone', c(150, 122, 88))
ex, ey, ew, eh = FLAT['eye']
yy, xx = np.mgrid[0:eh, 0:ew].astype(float)
gx, gy = xx / 9, yy / 7.8
gx += .5 * (np.floor(gy) % 2)
facet = np.hypot(np.modf(gx)[0] - .5, np.modf(gy)[0] - .5)
eye = c(74, 52, 40) * (1.25 - .9 * smooth(.3, .62, facet))[..., None]
atlas[ey:ey + eh, ex:ex + ew] = eye * (1 + .25 * noise((eh, ew), 40))[..., None].clip(.5, 1.5)
ax, ay, aw, ah = FLAT['antenna']
bands = smooth(.55, .7, np.modf(np.arange(ah) / ah * 16)[0])
ant = c(34, 26, 22) + (c(214, 200, 176) - c(34, 26, 22)) * bands[:, None]
ant[int(ah * .88):] = c(30, 22, 18)
ant[int(ah * .97):] = c(226, 172, 96)
atlas[ay:ay + ah, ax - 20:ax + aw + 20] = ant[:, None]

Image.fromarray((atlas.clip(0, 1) * 255 + .5).astype('uint8')).save(sys.argv[1], optimize=True)
