"""House sparrow colours as functions of the place on the body, so the texture has no seams. Needs only numpy.

Body coordinates: the source model's own units (1 = 73 mm), facing -y, feet at z = 0.
"""
import numpy as np
C = lambda r, g, b: np.array((r, g, b)) / 255.
FEATHERS = ('tertial', 'secondary', 'primary', 'greater', 'median', 'lesser', 'tail', 'under', 'rump')   # columns of the feather strip
STRIP = .36                                                                                        # its share of the atlas height


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def _hash(i):
    i = i.astype(np.int64); n = (i[..., 0] * 73856093) ^ (i[..., 1] * 19349663) ^ (i[..., 2] * 83492791)
    n = (n ^ (n >> 13)) * 1274126177 & 0x7fffffff; return ((n ^ (n >> 16)) & 0xffff) / 65535.


def noise(p):
    i = np.floor(p); f = p - i; f = f * f * (3 - 2 * f); out = 0.
    for c in np.ndindex(2, 2, 2):
        out = out + _hash(i + np.array(c)) * np.prod(np.where(np.array(c) == 1, f, 1 - f), -1)
    return out


def mix(a, b, t): return a + (b - a) * t[..., None]


def body(P):
    """Colour of body points (N, 3)."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    rough = noise(P * 22) - .5; edge = (noise(P * 60) - .5) * .05 + rough * .05
    # plumage runs back from the bill on the head and along the back on the body
    head = smooth(1.02, 1.24, z - y * .15)
    d = np.stack([0 * x, .72 + 0 * x, -.69 + .45 * head], 1); d /= np.linalg.norm(d, axis=1)[:, None]
    along = (P * d).sum(1); across = np.stack([P[:, 0], P[:, 1] * -d[:, 2] + P[:, 2] * d[:, 1]], 1)
    hair = noise(np.stack([across[:, 0] * 150, across[:, 1] * 150, along * 9], 1)) * .6 + noise(np.stack([across[:, 0] * 330, across[:, 1] * 330, along * 20], 1)) * .4
    # height over the axis hip -> neck: > 0 on the back
    back = (y - (.42 - .62 * (z - .4) - .30)) * .75
    belly, breast = C(176, 168, 154), C(158, 152, 142)
    col = mix(np.broadcast_to(belly, P.shape), breast, smooth(.6, 1.0, z))
    col = mix(col, C(140, 128, 112), smooth(.13, .25, x) * .55)
    # mantle: warm brown, one dark drop per feather
    cell = across[:, 0] * 19 + (noise(P * 9) - .5) * 1.1; lane = np.floor(cell); row = along * 6.5 + _hash(np.stack([lane, lane * 0, lane * 0 + 2], 1))
    drop = smooth(.36, .10, np.abs(cell - lane - .5 + rough * .25)) * smooth(.0, .35, row % 1) * smooth(1.0, .72, row % 1 + rough * .2)
    mantle = mix(np.broadcast_to(C(150, 98, 58), P.shape), C(186, 142, 98), smooth(.55, .8, noise(P * 14)))
    mantle = mix(mantle, C(38, 30, 26), drop * smooth(.52, .72, z + rough * .1) * .92)
    mantle = mix(mantle, C(124, 112, 98), smooth(.72, .52, z + rough * .1))        # greyer rump
    col = mix(col, mantle, smooth(-.03, .05, back + edge) * smooth(1.24, 1.14, z))
    # head
    cheek = C(190, 184, 172)
    side = mix(np.broadcast_to(C(176, 170, 158), P.shape), cheek, smooth(1.2, 1.35, z))
    col = mix(col, side, smooth(1.05, 1.18, z + edge) * smooth(-.18, -.30, y + edge))
    line = z - 1.418 + (y + .52) * .10                                              # 0 at the eye, straight back
    chest = smooth(-.03, .03, line + edge) * smooth(-.545, -.49, y + edge * .4)
    down = smooth(-.36, -.24, y + edge) * smooth(1.0, 1.12, z + edge)               # the band turns down behind the cheek
    col = mix(col, C(118, 58, 30), np.maximum(chest, down) * smooth(.98, 1.08, z))
    crown = np.maximum(smooth(.125, .095, x + edge * .7) * smooth(1.44, 1.47, z + edge), smooth(-.49, -.52, y + edge * .5) * smooth(1.43, 1.445, z))
    nape = smooth(.10, .07, x + edge * .7) * smooth(-.40, -.30, y) * smooth(1.02, 1.12, z)
    col = mix(col, C(116, 112, 108), np.maximum(crown, nape))
    lores = smooth(.05, .02, np.abs(z - 1.412 + (y + .56) * .12) + np.clip(y + .49, 0, 1) * .8) * smooth(-.46, -.50, y)
    col = mix(col, C(26, 22, 21), lores)
    bib = smooth(.115, .085, x + edge * 1.2 + smooth(1.0, 1.3, z) * .01) * smooth(-.33, -.40, y) * smooth(.88, .99, z + edge * 1.6) * smooth(1.40, 1.37, z)
    col = mix(col, C(25, 22, 21), bib)
    spot = smooth(.024, .012, np.hypot((y + .45) * .6, z - 1.450) + edge * .1) * smooth(.1, .13, x)
    col = mix(col, C(214, 208, 196), spot)
    col = col * (.70 + .60 * hair)[:, None] * (1 + rough * .16)[:, None]
    # bill, legs
    bill = smooth(-.585, -.61, y + (np.abs(z - 1.395) * .25)) * smooth(1.28, 1.31, z)
    horn = mix(np.broadcast_to(C(34, 31, 32), P.shape), C(74, 68, 66), smooth(1.41, 1.45, z) * .6) * (.92 + .16 * noise(P * np.array((90, 20, 90))))[:, None]
    col = mix(col, horn, bill)
    leg = smooth(.31, .27, z + rough * .03)
    ring = np.where((z * 46) % 1 < .14, .72, 1.) * np.where((z < .06) & ((np.hypot(P[:, 0] * 1.0, y) * 34) % 1 < .16), .75, 1.)
    col = mix(col, C(166, 116, 94) * (ring * (.85 + .3 * noise(P * 70)))[:, None], leg)
    return np.clip(col, 0, 1)


def fluff(P):
    """Loose plumage in metres for the fur shells."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    f = .0006 + .0010 * smooth(1.2, .8, z)
    return f * smooth(-.585, -.53, y) * smooth(.29, .36, z) * smooth(.60, .45, y)


def feather(kind, u, v):
    """u across (0.5 = shaft, 1 = visible outer edge), v root to tip."""
    s = np.abs(u - .5) * 2; barb = v * 70 - s * 12
    fine = noise(np.stack([barb * 1.1, u * 5, 0 * u + 3], -1)); wide = noise(np.stack([barb * .22, u * 3, 0 * u + 9], -1))
    P = u.shape + (3,); full = lambda c: np.broadcast_to(c, P)
    outer = smooth(.50, .62, u)
    dark, brown, buff = C(48, 40, 35), C(158, 98, 54), C(200, 160, 112)
    if kind == 'under': col = mix(full(C(150, 144, 136)), C(178, 170, 158), smooth(.3, .9, s))
    elif kind == 'rump': col = mix(full(C(104, 92, 80)), C(142, 128, 110), smooth(.4, .95, s))
    elif kind == 'tail': col = mix(full(C(72, 62, 54)), C(132, 112, 92), smooth(.72, .95, s))
    elif kind == 'primary': col = mix(full(dark), C(176, 132, 88), smooth(.70, .84, u) * (.35 + .65 * smooth(.62, .3, v)))
    elif kind == 'secondary': col = mix(full(dark), C(170, 108, 62), smooth(.60, .80, u))
    elif kind == 'tertial': col = mix(full(C(42, 34, 30)), brown, smooth(.55, .80, s + (wide - .5) * .2)); col = mix(col, buff, smooth(.84, .95, s))
    elif kind == 'greater': col = mix(full(C(40, 32, 28)), brown, smooth(.42, .70, s + v * .12 + (wide - .5) * .2)); col = mix(col, C(206, 170, 126), smooth(.88, .97, v + s * .05))
    elif kind == 'median': col = mix(full(C(44, 36, 32)), C(236, 230, 216), smooth(.52, .64, v + (wide - .5) * .1))
    else: col = mix(full(C(134, 68, 36)), C(84, 42, 26), smooth(.75, .1, s + (wide - .5) * .5) * smooth(1., .6, v)); col = mix(col, C(164, 104, 66), smooth(.78, 1., v + s * .12 + (wide - .5) * .2))
    shaft = smooth(.055, .02, s) * smooth(1., .8, v)
    col = mix(col, C(28, 22, 20) if kind != 'under' else C(206, 198, 186), shaft * .8)
    split = smooth(.80, .86, noise(np.stack([barb * .30, 0 * u, 0 * u + 5.], -1))) * smooth(.35, .8, s)
    return np.clip(col * (.80 + .40 * fine)[..., None] * (1 - .35 * split)[..., None], 0, 1)


def strip(size):
    """The feather columns, bottom rows of the atlas (row 0 = lowest)."""
    h, w = int(size * STRIP), size // len(FEATHERS)
    v, u = np.meshgrid((np.arange(h) + .5) / h, (np.arange(w) + .5) / w, indexing='ij')
    return np.concatenate([feather(k, u, v) for k in FEATHERS], 1)


def feather_uv(kind, u, v):
    i = FEATHERS.index(kind); return ((i + .03 + .94 * u) * (2048 // len(FEATHERS)) / 2048, STRIP * (.012 + .97 * v))
