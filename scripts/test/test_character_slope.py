"""Offline slope checks, or --live for an idle Player on a static Y-up incline."""
import argparse
import math
import time
import unittest
from pathlib import Path


def tangent(v, n):
    dot = sum(a*b for a, b in zip(v, n))
    return tuple(a-dot*b for a, b in zip(v, n))


class RestTests(unittest.TestCase):
    def test_projection_and_recovery(self):
        for degrees in (0, 2, 8.897, 25, 40):
            angle = math.radians(degrees)
            for up, normal in [((0, 1, 0), (math.sin(angle), math.cos(angle), 0)),
                               ((0, 0, 1), (0, math.sin(angle), math.cos(angle)))]:
                falling = tuple(-9.81*x/60 for x in up)
                slide = tangent(falling, normal)
                for recovery in (0., .003):
                    solved = tuple(v+recovery*n for v, n in zip(slide, normal))
                    correction = tangent(solved, normal)
                    self.assertLess(math.dist(correction, slide), 1e-6)
                    result = tuple(v-c for v, c in zip(solved, correction))
                    self.assertLess(math.dist(result, [recovery*n for n in normal]), 1e-7)

    def test_listener_guards(self):
        path = Path(__file__).resolve().parents[2] / 'RayTrophiStudio/source/src/Physics/Jolt/JoltWorld.cpp'
        source = path.read_text(encoding='utf8')
        rest = source.split('class CharacterRestContacts final')[1].split('class CharacterPushContacts')[0]
        for token in ('IsSlopeTooSteep(normal)', 'GetGroundBodyID()', 'contact_velocity.IsNearZero()',
                      'vertical >= 0.0f', '(tangent - slide).IsNearZero()', 'solved -= tangent'):
            self.assertIn(token, rest)
        self.assertIn('resting = grounded && !jumped && horizontal.IsNearZero()', source)
        self.assertIn('ground_velocity.IsNearZero()', source)
        self.assertIn('(pushing || resting) && ch->GetListener() == nullptr', source)


def probe(seconds):
    from rt_ipc import RtIpc, PLAYER_PIPE_NAME
    ipc = RtIpc(PLAYER_PIPE_NAME)
    try:
        start = time.monotonic()
        samples = []
        while True:
            state = ipc.call('game.input_inject', status_only=True)
            if not state['on_ground'] or state['on_steep'] or state['active']:
                raise RuntimeError('Expected idle grounded character on a walkable incline')
            if math.hypot(state['velocity'][0], state['velocity'][2]) > .001:
                raise RuntimeError('Movement detected. Release controls on static terrain')
            samples.append(state)
            if time.monotonic()-start >= seconds:
                break
            time.sleep(.15)
    finally:
        ipc.close()
    first = samples[0]
    slope = math.degrees(math.acos(max(-1, min(1, first['ground_normal'][1]))))
    ticks = samples[-1]['ticks']-first['ticks']
    if slope < 2 or ticks < 10:
        raise RuntimeError(f'Need a running Player on a slope of at least 2 degrees ({slope=}, {ticks=})')
    maximum = max(math.dist(first['position'], s['position']) for s in samples)
    print(f'{slope:.2f} degrees, {ticks} ticks, max displacement {maximum*1000:.2f} mm')
    if maximum > .001:
        raise AssertionError('Idle displacement exceeds 1 mm')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--seconds', type=float, default=5)
    args = parser.parse_args()
    if args.live:
        probe(args.seconds)
    else:
        unittest.main(argv=[__file__])
