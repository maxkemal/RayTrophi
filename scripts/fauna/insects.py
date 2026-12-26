"""blender -b --factory-startup -P insects.py -- bee|ladybug|dragonfly|grasshopper atlas.png out_dir"""
import math, os, sys
from types import SimpleNamespace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import insect_kit as kit
from insect_kit import V, W, Mesh, bump, ease, flap, rot, with_legs
from insect_shape import dome
kind, atlas, out = sys.argv[sys.argv.index('--') + 1:][:3]
SIDES = (('L', 1), ('R', -1))


def both(name, make): return {f'{name}.{tag}': make(side) for tag, side in SIDES}


def ladybug():
    H, sp = 1.05, SimpleNamespace(KIND='ladybug', MATERIAL=.2, STRIDE=2.2)
    sp.LEGS = [((1.1, -1.9, .75), (2.5, -2.7, 1.25), (3.3, -3.6, .06)), ((1.3, -.1, .75), (3.0, -.1, 1.3), (4.2, .2, .06)),
               ((1.1, 1.6, .75), (2.6, 2.5, 1.25), (3.5, 3.9, .06))]
    sp.TUCK = lambda i, s: (V(s * 2.4, sp.LEGS[i][0][1] + (-1, .4, 1.8)[i], -.2), V(s, 0, .4))
    B = {'root': (None, (0, 0, 0)), 'thorax': ('root', (0, 0, H)), 'head': ('thorax', (0, -3.3, 1.2))}
    for tag, s in SIDES:
        B[f'elytron.{tag}'] = ('thorax', (s * .75, -2.45, 2.2)); B[f'hind.{tag}'] = ('thorax', (s * 1.0, -1.5, 2.3))
        B[f'antenna.{tag}'] = ('head', (s * .55, -4.0, 1.15))
    sp.BONES = with_legs(B, sp.LEGS)

    def build(lod):
        m = Mesh('ladybug', lod)
        n, r = ((22, 12), (8, 5), (4, 3))[lod]
        m.ball((0, .55, 1.15), (2.72, 3.25, .62), 'belly', 'thorax', n, r, pole='y')
        if lod < 2: m.ball((0, .8, 1.6), (2.45, 2.85, 1.55), 'belly', 'thorax', n, r, pole='y')      # back under the cases
        nu, nv = ((16, 22), (5, 6), (2, 3))[lod]
        for tag, s in SIDES:
            for inside in ((0, 1) if lod < 2 else (0,)):
                k, first = (.965 if inside else 1.), len(m.v)
                for j in range(nv + 1):
                    for i in range(nu + 1):
                        x, y, z = dome(i / nu, j / nv)
                        gap = .012 if i == 0 else 0
                        m.add((s * (x * k + gap), .75 + (y - .75) * k, 1.05 + (z - 1.05) * k), m.at('dark', .5, .5) if inside else m.at('elytron', i / nu, j / nv), f'elytron.{tag}')
                for j in range(nv):
                    for i in range(nu):
                        q = [first + j * (nu + 1) + i, first + j * (nu + 1) + i + 1, first + (j + 1) * (nu + 1) + i + 1, first + (j + 1) * (nu + 1) + i]
                        m.face(*(q if (s > 0) != bool(inside) else q[::-1]))
            m.wing('hind', s, (1.0, -1.5, 2.3), f'hind.{tag}', grid=(.9, 4.), step=(.35, 2.2))
        m.ball((0, -2.75, 1.42), (2.12, 1.02, 1.32), 'pronotum', 'thorax', *((24, 14), (8, 5), (4, 3))[lod], pole='y', power=.8)
        if lod == 2: return m
        m.ball((0, -3.75, 1.12), (1.12, .78, .82), 'head', 'head', *((20, 12) if lod == 0 else (6, 4)), pole='y')
        for tag, s in SIDES:
            if lod == 0:
                m.ball((s * .92, -3.72, 1.28), (.26, .36, .36), 'eye', 'head', 10, 7)
                m.tube([(s * .55, -4.0, 1.15), (s * .85, -4.5, 1.25), (s * 1.3, -4.85, 1.2), (s * 1.6, -5.0, 1.1), (s * 1.78, -5.05, 1.02), (s * 1.92, -5.05, .95)],
                       [.08, .06, .06, .12, .15, .06], 6, 'leg', f'antenna.{tag}', .7, .98)
                m.tube([(s * .3, -4.35, .8), (s * .42, -4.75, .62), (s * .5, -4.9, .5)], [.08, .1, .12], 5, 'leg', 'head', .7, .98)
            for i, leg in enumerate(sp.LEGS): m.leg(i, tag, *leg, (.24, .15, .08), bristles=5)
        return m
    sp.build = build

    def pose(open_=0., beat=None, head=0., turn=0., ant=0., **more):
        up = beat if beat is not None else 0
        return dict(bones={'thorax': rot('X', more.pop('pitch', 0.)), 'head': rot('Z', turn) @ rot('X', head),
                           **both('elytron', lambda s: rot('Z', -s * 58 * open_) @ rot('Y', -s * 40 * open_) @ rot('X', 26 * open_)),
                           **both('hind', lambda s: flap(s, up, 4 if open_ > .5 else 80, 12 * more.get('twist', 0))),
                           **both('antenna', lambda s: rot('Z', s * ant * 14) @ rot('X', ant * 9))},
                    scale={} if open_ > .5 else {f'hind.{t}': (.42, .42, .1) for t, _ in SIDES}, **more)
    sp.CLIPS = dict(idle=(lambda t: pose(head=4 * W(2, t), turn=5 * W(1, t), ant=W(5, t), foot={0: (0, -.5 * bump(t, .3, .6), .7 * bump(t, .3, .6))}), 3.),
                    rest=(lambda t: pose(head=10, ant=-1 + .1 * W(1, t)), 2.),
                    walk=(lambda t: pose(step=t, ant=W(2, t), turn=3 * W(1, t)), .5),
                    alert=(lambda t: pose(open_=ease(t / .3) * (1 - ease((t - .75) / .2)) * .49, ant=-1), 1.4),
                    graze=(lambda t: pose(head=12 + 7 * W(4, t), turn=4 * W(1, t), ant=.6 * W(3, t)), 2.),
                    fly=(lambda t: pose(open_=1, beat=18 + 62 * W(1, t, .25), twist=-W(1, t), tuck=1, pitch=14, move={'thorax': (0, 0, -.35 * W(1, t, .2))}), 1.),
                    glide=(lambda t: pose(open_=1, beat=24 + 3 * W(2, t), tuck=1, pitch=8), 1.))
    return sp


def bee():
    H, sp = 3.4, SimpleNamespace(KIND='bee', MATERIAL=.55, STRIDE=3.4)
    sp.LEGS = [((.9, -1.6, 2.2), (2.3, -2.9, 2.9), (2.9, -4.3, .08)), ((1.2, -.2, 2.0), (3.2, -.2, 3.0), (4.4, .4, .08)),
               ((1.1, 1.2, 2.1), (2.9, 2.6, 3.4), (3.7, 5.4, .08))]
    sp.TUCK = lambda i, s: (V(s * (1.2, 1.7, 1.9)[i], sp.LEGS[i][0][1] + (-1.2, 2.2, 5.0)[i], (1.1, .2, -.2)[i]), V(s * .8, 0, -.6))
    B = {'root': (None, (0, 0, 0)), 'thorax': ('root', (0, 0, H)), 'head': ('thorax', (0, -2.3, H)), 'abdomen': ('thorax', (0, 1.9, H - .1)),
         'abdomen2': ('abdomen', (0, 5.2, H - .5)), 'tongue': ('head', (0, -3.2, 2.2))}
    for tag, s in SIDES:
        B[f'fore.{tag}'] = ('thorax', (s * 1.35, -.7, H + 1.15)); B[f'hind.{tag}'] = ('thorax', (s * 1.35, .35, H + .95))
        B[f'antenna.{tag}'] = ('head', (s * .35, -3.55, H + .15))
    sp.BONES = with_legs(B, sp.LEGS)

    def build(lod):
        m = Mesh('bee', lod)
        n, r = ((22, 14), (7, 5), (4, 3))[lod]
        m.ball((0, -.35, H), (1.95, 2.15, 1.9), 'thorax', 'thorax', n, r, pole='y', fur=.0009 if lod == 0 else 0)
        prof = [(1.5, .45, 0), (1.9, .9, 0), (2.4, 1.75, 0), (3.2, 2.15, -.1), (4.2, 2.3, -.25), (5.4, 2.2, -.45), (6.6, 1.85, -.7), (7.7, 1.3, -.95), (8.6, .65, -1.2), (9.1, .12, -1.35)]
        if lod: prof = [prof[i] for i in ((0, 2, 4, 6, 8, 9) if lod == 1 else (0, 4, 9))]
        if lod == 0: prof = [tuple(a + (b - a) * k / 2 for a, b in zip(p, q)) for p, q in zip(prof, prof[1:]) for k in (0, 1)] + [prof[-1]]
        bones = lambda k: {'abdomen': 1.} if lod == 2 or prof[k][0] < 4.4 else ({'abdomen': .5, 'abdomen2': .5} if prof[k][0] < 5.6 else {'abdomen2': 1.})
        m.tube([(0, p[0], H + p[2]) for p in prof], [(p[1], p[1] * .94) for p in prof], (22, 7, 4)[lod], 'abdomen', bones, fur=.0003 if lod == 0 else 0, cap=lod < 2)
        for tag, s in SIDES:
            m.wing('hind', s, (1.35, .35, H + .95), f'hind.{tag}', grid=(.9, 4.), step=(.35, 2.2))
            m.wing('fore', s, (1.35, -.7, H + 1.15), f'fore.{tag}', grid=(.9, 4.), step=(.35, 2.4))
        if lod == 2: return m
        m.ball((0, -2.95, H - .25), (1.62, .78, 1.45), 'head', 'head', *((18, 12) if lod == 0 else (6, 4)), pole='y', fur=.0004 if lod == 0 else 0)
        m.hair(1500, (0, -.35, H), (1.95, 2.15, 1.9), -2.1, 1.7, 'hair', 'thorax', .8, .013)
        m.hair(170, (0, -2.95, H - .25), (1.62, .78, 1.45), -3.6, -2.4, 'hair', 'head', .5, .011)
        m.hair(260, (0, 3.2, H - .1), (2.1, 1.6, 2.0), 2.1, 3.6, 'hair', 'abdomen', .55, .012)
        for tag, s in SIDES:
            m.ball((s * 1.28, -2.95, H - .1), (.52, .62, 1.12), 'eye', 'head', *((14, 10) if lod == 0 else (5, 4)), turn=rot('Y', s * 10))
            a = [(s * .35, -3.6, H + .15), (s * .75, -4.0, H + 1.0), (s * .85, -4.2, H + 1.15), (s * 1.3, -5.0, H + .75), (s * 1.75, -5.7, H + .25)]
            m.tube(a, [.12, .11, .13, .14, .12], 6 if lod == 0 else 3, 'dark', f'antenna.{tag}', cap=lod == 0)
            for i, leg in enumerate(sp.LEGS):
                m.leg(i, tag, *leg, (.25, .18 if i < 2 else .24, .08), bristles=(16, 16, 34)[i])
            if lod == 0:
                k, f = V(2.9, 2.6, 3.4), V(3.7, 5.4, .08); p = k.lerp(f, .40)
                m.ball((s * (p.x + .22), p.y, p.z), (.42, .62, .85), 'basket', f'shin2.{tag}', 12, 8, turn=rot('X', 38))
                m.tube([(s * .22, -3.4, 2.2), (s * .3, -3.75, 1.75)], [.18, .08], 6, 'leg', 'head', .5, .6)
        if lod == 0: m.tube([(0, -3.3, 2.25), (0, -3.5, 1.7), (0, -3.5, 1.2)], [.12, .1, .04], 6, 'leg', 'tongue', .46, .54)
        return m
    sp.build = build

    def pose(wings, breathe=0., head=0., turn=0., ant=0., tongue=.3, curl=0., **more):
        up, back, twist = wings
        return dict(bones={'thorax': rot('X', more.pop('pitch', 0.)), 'head': rot('Z', turn) @ rot('X', head),
                           'abdomen': rot('X', -2 * breathe - curl), 'abdomen2': rot('X', -3 * breathe - curl * 1.4),
                           **both('fore', lambda s: flap(s, up, back, twist)), **both('hind', lambda s: flap(s, up - 1.5, back * 1.02, twist)),
                           **both('antenna', lambda s: rot('X', 10 * ant * (1 + .3 * s)) @ rot('Z', s * 8 * ant))},
                    scale={'tongue': (1, 1, max(tongue, .05))}, **more)
    fold = (5, 71, 0)
    sp.CLIPS = dict(idle=(lambda t: pose(fold, W(6, t), head=3 * W(1, t), turn=6 * W(1, t, .3), ant=W(4, t), foot={0: (-1.2 * bump(t, .5, .8), -.4 * bump(t, .5, .8), 1.7 * bump(t, .5, .8))}), 3.),
                    rest=(lambda t: pose(fold, W(3, t), head=9, ant=-1.2 + .1 * W(1, t)), 2.),
                    graze=(lambda t: pose(fold, W(5, t), head=16 + 5 * W(3, t), turn=8 * W(1, t), ant=.8 * W(5, t), tongue=1.9 + .5 * W(6, t), curl=3), 2.),
                    walk=(lambda t: pose(fold, 0, step=t, ant=W(2, t), turn=3 * W(1, t)), .4),
                    alert=(lambda t: pose((5 + 14 * bump(t, .1, .9), 71 - 30 * bump(t, .1, .9), 0), W(4, t), ant=-1), 1.),
                    fly=(lambda t: pose((10 + 58 * W(1, t, .25), 8 + 10 * W(1, t, .25), -34 * W(1, t)), .5 * W(1, t), curl=5, tuck=1, pitch=10, ant=.3, move={'thorax': (0, 0, -.2 * W(1, t, .2))}), 1.),
                    glide=(lambda t: pose((12 + 3 * W(2, t), 6, 0), 0, tuck=1, pitch=4), 1.))
    return sp


def dragonfly():
    H, sp = 7.0, SimpleNamespace(KIND='dragonfly', MATERIAL=.32, STRIDE=4.)
    sp.LEGS = [((1.0, -5.6, 5.0), (3.2, -8.0, 5.6), (3.6, -9.6, .1)), ((1.2, -4.4, 4.7), (4.6, -6.2, 5.8), (6.2, -7.0, .1)), ((1.2, -3.0, 4.6), (5.0, -2.4, 6.2), (6.8, -1.2, .1))]
    sp.TUCK = lambda i, s: (V(s * 1.0, sp.LEGS[i][0][1] - (2.4, 2.6, 2.4)[i], 2.6), V(s, .4, -.7))
    B = {'root': (None, (0, 0, 0)), 'thorax': ('root', (0, -2, H)), 'head': ('thorax', (0, -7.2, H + .6))}
    last = 'thorax'
    for i, y in enumerate((3.2, 15., 30.)): B[f'tail{i}'] = (last, (0, y, H + .9 - .012 * y)); last = f'tail{i}'
    JF, JH = (1.5, -2.6, H + 3.0), (1.5, .6, H + 2.8)
    for tag, s in SIDES:
        B[f'fore.{tag}'] = ('thorax', (s * JF[0], *JF[1:])); B[f'hind.{tag}'] = ('thorax', (s * JH[0], *JH[1:]))
    sp.BONES = with_legs(B, sp.LEGS)

    def build(lod):
        m = Mesh('dragonfly', lod)
        prof = [(-7.0, .8, .9, -.1), (-6.2, 1.9, 2.0, .0), (-4.6, 2.9, 3.4, .2), (-2.4, 3.3, 3.9, .3), (0, 3.2, 3.7, .35), (2.0, 2.6, 2.9, .5), (3.6, 1.7, 1.9, .7)]
        if lod: prof = [prof[i] for i in ((0, 2, 4, 6) if lod == 1 else (0, 3, 6))]
        m.tube([(0, p[0], H + p[3]) for p in prof], [(p[1], p[2]) for p in prof], (24, 7, 3)[lod], 'thorax', 'thorax', cap=lod < 2)
        ys = {0: [3.0 + 46 * k / 40 for k in range(41)], 1: [3., 7., 20., 40., 49.], 2: [3., 49.]}[lod]
        def radius(y):
            t = (y - 3) / 46
            base = 1.55 + .75 * math.exp(-((t - .06) / .07) ** 2) - .35 * math.exp(-((t - .22) / .08) ** 2) + .25 * math.exp(-((t - .72) / .18) ** 2)
            seg = (t * 10) % 1
            return max(.25, base * (1 - .10 * math.exp(-(min(seg, 1 - seg) / .07) ** 2)) * (1 if t < .93 else 1 - (t - .93) * 6))
        def tail(k):
            y = ys[k]
            if lod == 2: return 'tail0'
            for i, at in enumerate((15., 30.)):
                if abs(y - at) < 2.5: return {f'tail{i}': .5, f'tail{i + 1}': .5}
            return f'tail{0 if y < 15 else 1 if y < 30 else 2}'
        m.tube([(0, y, H + .9 - .012 * y) for y in ys], [radius(y) for y in ys], (16, 5, 3)[lod], 'abdomen', tail, cap=lod < 2)
        for tag, s in SIDES:
            m.wing('hind', s, JH, f'hind.{tag}', camber=.02, relief=.09, grid=(1.7, 8.), step=(.8, 7.))
            m.wing('fore', s, JF, f'fore.{tag}', camber=.02, relief=.09, grid=(1.7, 8.), step=(.8, 7.))
        if lod == 2:
            m.ball((0, -8.6, H + .8), (3.6, 1.9, 2.3), 'eye', 'thorax', 4, 3); return m
        m.ball((0, -8.7, H + .1), (2.6, 1.6, 2.3), 'head', 'head', *((18, 12) if lod == 0 else (6, 4)), pole='y')
        for tag, s in SIDES:
            m.ball((s * 1.72, -8.5, H + 1.0), (1.95, 2.0, 2.25), 'eye', 'head', *((24, 18) if lod == 0 else (7, 5)), turn=rot('Y', s * 24))
            for i, leg in enumerate(sp.LEGS): m.leg(i, tag, *leg, (.34, .2, .1), bristles=26)
            if lod == 0:
                m.tube([(s * .5, -10.1, H + 1.3), (s * .8, -11.2, H + 1.9), (s * 1.0, -12.2, H + 2.2)], [.1, .06, .02], 5, 'dark', 'head')
                m.tube([(s * .5, 48.6, H + .3), (s * .9, 50.5, H + .35), (s * .7, 52.4, H + .3)], [.18, .32, .08], 6, 'dark', 'tail2')
        m.hair(160, (0, -2.6, H + .3), (3.3, 4.4, 3.9), -5.4, 1.4, 'thorax', 'thorax', .8, .03)
        return m
    sp.build = build

    def pose(fore, hind, head=0., turn=0., tail=0., sway=0., **more):
        return dict(bones={'thorax': rot('X', more.pop('pitch', 0.)) @ rot('Y', more.pop('roll', 0.)), 'head': rot('Y', turn) @ rot('X', head) @ rot('Z', turn * .6),
                           **{f'tail{i}': rot('X', -tail * (i + 1) * .5) @ rot('Z', sway * (i + 1) * .5) for i in range(3)},
                           **both('fore', lambda s: flap(s, *fore)), **both('hind', lambda s: flap(s, *hind))}, **more)
    # The two pairs beat almost against each other: the mark of a dragonfly.
    beat = lambda t, p: (6 + 34 * W(1, t, p + .25), -4 + 5 * W(1, t, p + .25), -30 * W(1, t, p))
    still = lambda t: ((3 + 1.2 * W(2, t), -7, 0), (1 + 1.2 * W(2, t, .1), 4, 0))
    sp.CLIPS = dict(idle=(lambda t: pose(*still(t), turn=16 * (bump(t, .2, .34) - bump(t, .6, .74)), head=4 * W(1, t), tail=1.5 * W(3, t)), 4.),
                    rest=(lambda t: pose((-13 + .6 * W(1, t), -20, 0), (-11 + .6 * W(1, t), -4, 0), tail=2 + .8 * W(2, t)), 3.),
                    graze=(lambda t: pose(*still(t), head=9 + 6 * W(4, t), turn=5 * W(2, t), tail=2), 2.),
                    walk=(lambda t: pose(*still(t), step=t), .8),
                    alert=(lambda t: pose((3 + 20 * bump(t, .1, .5), -7 - 12 * bump(t, .1, .5), 0), (1 + 16 * bump(t, .15, .6), 4, 0), head=-6 * bump(t, 0, .6)), 1.2),
                    fly=(lambda t: pose(beat(t, 0.), beat(t, .42), tail=1.5, sway=1.2 * W(1, t), pitch=5, tuck=1, move={'thorax': (0, 0, -.3 * W(1, t, .2))}), 1.),
                    glide=(lambda t: pose((7 + 1.5 * W(2, t), -5, 0), (5 + 1.5 * W(3, t), 4, 0), roll=3 * W(1, t), tail=1, tuck=1), 2.))
    return sp


def grasshopper():
    H, sp = 6.0, SimpleNamespace(KIND='grasshopper', MATERIAL=.5, STRIDE=5.)
    sp.LEGS = [((1.7, -6.0, 4.0), (4.2, -7.6, 5.4), (5.0, -9.6, .12)), ((1.9, -3.4, 3.8), (4.9, -3.0, 5.4), (6.4, -2.4, .12)), ((2.5, .6, 5.0), (4.0, 12.4, 12.2), (4.9, 9.8, .15))]
    sp.TUCK = lambda i, s: ((V(s * 1.6, -5.4 + 2.2 * i, 2.0), V(s, 0, .3)) if i < 2 else (V(s * 2.6, 23.5, 4.0), V(s * .2, 0, 1)))
    B = {'root': (None, (0, 0, 0)), 'thorax': ('root', (0, -2, H)), 'head': ('thorax', (0, -8.0, H + .6)), 'abdomen': ('thorax', (0, 3., H)), 'abdomen2': ('abdomen', (0, 10., H - .1))}
    JF, JH = (1.6, -2.6, H + 2.6), (1.4, -1.0, H + 2.3)
    for tag, s in SIDES:
        B[f'fore.{tag}'] = ('thorax', (s * JF[0], *JF[1:])); B[f'hind.{tag}'] = ('thorax', (s * JH[0], *JH[1:])); B[f'antenna.{tag}'] = ('head', (s * .7, -11.0, H + 2.5))
    sp.BONES = with_legs(B, sp.LEGS)

    def build(lod):
        m = Mesh('grasshopper', lod)
        prof = [(-7.4, 1.9, 2.2, .2), (-5, 2.3, 2.7, .1), (-1.5, 2.4, 2.8, 0), (2, 2.3, 2.6, 0), (6, 2.1, 2.4, 0), (10, 1.8, 2.1, 0), (13.5, 1.35, 1.6, .1), (16, .8, .95, .25), (17.2, .15, .2, .35)]
        if lod == 0: prof = [tuple(a + (b - a) * k / 3 for a, b in zip(p, q)) for p, q in zip(prof, prof[1:]) for k in range(3)] + [prof[-1]]
        else: prof = [prof[i] for i in ((0, 2, 5, 8) if lod == 1 else (0, 3, 8))]
        bones = lambda k: 'thorax' if lod == 2 or prof[k][0] < 1.5 else ({'thorax': .5, 'abdomen': .5} if prof[k][0] < 4 else 'abdomen' if prof[k][0] < 9 else 'abdomen2')
        m.tube([(0, p[0], H + p[3]) for p in prof], [(p[1], p[2]) for p in prof], (20, 6, 4)[lod], 'body', bones, cap=lod < 2)
        for tag, s in SIDES:
            if lod < 2: m.wing('hind', s, JH, f'hind.{tag}', camber=.02, relief=.07, grid=(1.6, 7.), step=(.8, 6.))
            m.wing('fore', s, JF, f'fore.{tag}', camber=.05, relief=.08, clear=False, grid=(1.1, 6.), step=(.6, 5.))
            leg = sp.LEGS[2]
            hip, knee, foot = (V(s * p[0], p[1], p[2]) for p in leg)
            if lod < 2:
                for i in (0, 1): m.leg(i, tag, *sp.LEGS[i], (.42, .28, .15), bristles=10)
            # the jumping leg: a thick thigh with chevrons, a thin spined shin
            ts = [0, .06, .16, .3, .45, .6, .74, .86, .94, 1.] if lod == 0 else ([0, .3, 1.] if lod == 1 else [0, 1.])
            thick = lambda t: .55 + 1.25 * math.exp(-((t - .24) / .22) ** 2) + (.35 * math.exp(-((t - 1.) / .06) ** 2)) - .12 * t
            m.tube([hip.lerp(knee, t) for t in ts], [(thick(t) * .52, thick(t)) for t in ts], (12, 4, 3)[lod], 'femur', f'leg2.{tag}', cap=lod == 0)
            run = foot - knee
            if lod == 0:
                m.tube([knee, knee + run * .04, knee + run * .4, knee + run * .8, foot, foot + V(s * .1, -1.7, 0), foot + V(s * .5, -2.7, .05)], [.3, .36, .26, .26, .26, .2, .08], 7, 'shin', f'shin2.{tag}')
                back = V(0, 1, .12).normalized()
                for k in range(11):
                    p = knee + run * (.22 + .066 * k)
                    for x in (-1, 1):
                        q = [m.add(p + V(x * .1, .1, .14), m.at('shin', .5, 0), f'shin2.{tag}'), m.add(p + V(x * .1, .1, -.14), m.at('shin', .5, 0), f'shin2.{tag}'),
                             m.add(p + back * .95 + V(x * .45, 0, -.35), m.at('shin', .5, 0), f'shin2.{tag}')]
                        m.both(q)
            elif lod == 1: m.tube([knee, foot], [.32, .2], 3, 'shin', f'shin2.{tag}', cap=False)
        sad = [(-8.1, 1.9, 2.2, .75), (-7.4, 2.45, 2.75, .6), (-5.5, 2.65, 2.95, .45), (-3.4, 2.7, 3.0, .45), (-1.6, 2.75, 3.05, .45), (-.6, 2.3, 2.7, .55)]
        m.tube([(0, p[0], H + p[3]) for p in (sad if lod == 0 else [sad[0], sad[3], sad[5]] if lod == 1 else [sad[0], sad[5]])],
               [(p[1], p[2]) for p in (sad if lod == 0 else [sad[0], sad[3], sad[5]] if lod == 1 else [sad[0], sad[5]])], (22, 7, 4)[lod], 'pronotum', 'thorax', cap=lod < 2)
        n, r = ((20, 14), (6, 5), (4, 3))[lod]
        m.ball((0, -9.6, H + .35), (2.05, 2.0, 3.0), 'head', 'head' if lod < 2 else 'thorax', n, r, turn=rot('X', -16), pole='y')
        if lod == 2: return m
        for tag, s in SIDES:
            m.ball((s * 1.62, -9.9, H + 1.7), (.62, .85, 1.1), 'eye', 'head', *((14, 10) if lod == 0 else (5, 4)), turn=rot('X', -14))
            a = [(s * (.7 + 2.6 * t), -11.0 - 6.6 * t, H + 2.5 + 3.4 * t - 1.0 * t * t) for t in ([k / 9 for k in range(10)] if lod == 0 else (0, 1))]
            m.tube(a, [.2 - .06 * k / len(a) for k in range(len(a))], 6 if lod == 0 else 3, 'leg', f'antenna.{tag}', .6, .95, cap=lod == 0)
            if lod == 0: m.tube([(s * .5, -10.7, H - 2.2), (s * .75, -11.1, H - 3.0), (s * .7, -10.8, H - 3.6)], [.2, .2, .12], 6, 'leg', 'head', .6, .9)
        return m
    sp.build = build

    fold = lambda s: rot('Z', s * 87) @ rot('X', -62)              # roof over the back
    def pose(wings=None, head=0., turn=0., ant=0., breathe=0., **more):
        fore = both('fore', (lambda s: flap(s, *wings[0])) if wings else (lambda s: rot('Y', s * 2) @ fold(s)))
        hind = both('hind', (lambda s: flap(s, *wings[1])) if wings else (lambda s: rot('Y', s * 4) @ fold(s)))
        return dict(bones={'thorax': rot('X', more.pop('pitch', 0.)), 'head': rot('Z', turn) @ rot('X', head), 'abdomen': rot('X', -1.2 * breathe), 'abdomen2': rot('X', -2.2 * breathe),
                           **fore, **hind, **both('antenna', lambda s: rot('X', 9 * ant * (1 + .4 * s)) @ rot('Z', s * 9 * ant))},
                    scale={} if wings else {f'hind.{t}': (.7, .10, .3) for t, _ in SIDES}, **more)
    chirp = lambda t: {2: (0, 0, 0)}
    sp.CLIPS = dict(idle=(lambda t: pose(breathe=W(4, t), ant=W(3, t), turn=2 * W(1, t), head=2 * W(1, t, .3)), 3.),
                    rest=(lambda t: pose(breathe=.6 * W(3, t), ant=-1.5 + .1 * W(1, t), head=4), 3.),
                    graze=(lambda t: pose(head=8 + 5 * W(5, t), ant=.5 * W(3, t), breathe=W(3, t)), 2.),
                    walk=(lambda t: pose(step=t, ant=W(1, t), turn=2 * W(1, t)), .9),
                    alert=(lambda t: pose(pitch=-5 * ease(t / .2) * (1 - ease((t - .7) / .3)), ant=-1.2, breathe=W(6, t)), 1.2),
                    fly=(lambda t: pose(((16 + 34 * W(1, t, .25), 0, -18 * W(1, t)), (10 + 46 * W(1, t, .2), 0, -16 * W(1, t, -.05))), pitch=6, tuck=1, move={'thorax': (0, 0, -.6 * W(1, t, .2))}), 1.),
                    glide=(lambda t: pose(((18 + 2 * W(2, t), 0, 0), (10 + 2 * W(2, t), 0, 0)), tuck=1), 1.))
    return sp


kit.run(dict(ladybug=ladybug, bee=bee, dragonfly=dragonfly, grasshopper=grasshopper)[kind](), atlas, out)
