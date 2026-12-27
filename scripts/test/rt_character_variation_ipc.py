"""Live IPC P8 checks; run only with Studio open.

    python -B scripts/test/rt_character_variation_ipc.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'character'))
from rt_ipc import RtIpc  # noqa: E402

RIG = 'VariationCheckWolf'


def main():
    ipc = RtIpc()
    results = []

    def check(name, ok, detail=''):
        results.append(bool(ok))
        print(('PASS ' if ok else 'FAIL ') + name + ((' | ' + detail) if detail else ''))

    ipc.call('rig.create', character=RIG, template_id='wolf', height=0.925)
    base = ipc.call('rig.preview_motion', character=RIG, pose_seconds=.31, motion='walk', variation=0,
                    seed=0, cycles=1)
    off_seed = ipc.call('rig.preview_motion', character=RIG, pose_seconds=.31, motion='walk', variation=0,
                        seed=2147483647, cycles=64)
    check('variation off is seed/cycle independent', base['pose'] == off_seed['pose'])

    varied = ipc.call('rig.preview_motion', character=RIG, pose_seconds=.31, motion='walk', variation=.7,
                      seed=11, cycles=3)
    other = ipc.call('rig.preview_motion', character=RIG, pose_seconds=.31, motion='walk', variation=.7,
                     seed=12, cycles=3)
    check('variation changes pose', varied['pose'] != base['pose'])
    check('seed changes varied pose', varied['pose'] != other['pose'])
    check('cycles reported', varied.get('cycles') == 3)
    check('variation metrics expose slip', varied.get('metrics', {}).get('slip_per_frame', 99) < 0.001)

    mirrored = ipc.call('rig.preview_motion', character=RIG, pose_seconds=.31, motion='walk', variation=.7,
                        seed=11, cycles=3, mirror=True)
    check('mirror is reported', mirrored.get('mirror') is True)
    check('mirror preserves finite pose', all(all(abs(float(v)) < 1e6 for v in p)
                                               for p in mirrored['pose'].values()))

    for action in ('leap', 'lie', 'roll'):
        a = ipc.call('rig.preview_motion', character=RIG, pose_seconds=.31, motion=action, mirror=False)
        b = ipc.call('rig.preview_motion', character=RIG, pose_seconds=.31, motion=action, mirror=True)
        for joint, (x, y, z) in a["pose"].items():
            twin = joint.replace("left_", "right_", 1) if joint.startswith("left_") else joint.replace("right_", "left_", 1)
            assert all(abs(v - q) < 1e-5 for v, q in zip(b["pose"][twin], (-x, y, z)))
        check(action + " mirror action", True)

    for params in ({'variation': -1}, {'variation': 1.01}, {'seed': -1},
                   {'seed': 2147483648}, {'cycles': 0}, {'cycles': 65}):
        ok, error = ipc.try_call('rig.preview_motion', character=RIG, motion='walk', **params)
        check('reject invalid ' + json.dumps(params), not ok and bool(error))

    for args in (dict(slope_degrees=20), dict(turn_radius=3), dict(turn_radius=-3),
                 dict(transition="gallop"), dict(motion="gallop", transition="leap")):
        request = {"motion": "walk", "character": RIG, **args}
        result = ipc.call("rig.preview_motion", **request)
        metrics = result["metrics"]
        check(str(args), metrics["slip_per_frame"] * result["size"] <= .0005 and
              metrics["transition_hold_slip"] * result["size"] <= .0005 and
              metrics["route_frames"] > 1 and not result["loops"], str(metrics))
    print('%d/%d PASS' % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
