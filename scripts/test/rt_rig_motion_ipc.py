"""Anatomical rig motions in the running Studio, checked against the Python reference.

    python -B scripts/test/rt_rig_motion_ipc.py

Creates its own rigs (names below) next to whatever is in the scene; run it in an empty scene.
Needs numpy and the repository checkout (scripts/character).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for root in (os.path.join(HERE, '..'), os.path.join(HERE, '..', '..', '..', '..', 'scripts')):
    if os.path.isfile(os.path.join(root, 'character', 'rig_actions.py')):
        sys.path.insert(0, os.path.join(root, 'character'))
from rt_ipc import RtIpc  # noqa: E402
import rig_actions as ra  # noqa: E402
import rig_motion as rm  # noqa: E402

RIG, OLD = 'MotionCheck', 'MotionCheckOld'


def main():
    ipc = RtIpc()
    checks = []

    def check(name, ok, detail=''):
        checks.append(bool(ok))
        print(('PASS ' if ok else 'FAIL ') + name + (' | %s' % detail if detail else ''))

    shared = {row['motion'] for row in ipc.call('rig.list_motions')}
    core = {'walk', 'trot', 'gallop', 'sprint', 'stalk', 'lie', 'roll', 'leap', 'recoil', 'death'}
    check('shared motions found', core <= shared, ', '.join(sorted(shared)))
    for species in sys.argv[1:] or ('wolf', 'puma'):
        name_of = RIG + species.capitalize()
        rig = rm.Rig(json.loads((rm.ASSETS / ('rigs/%s.json' % species)).read_text(encoding='utf-8')))
        motions = {row['motion']: row for row in ipc.call('rig.list_motions', definition=species)}
        ipc.call('rig.create', character=name_of, template_id=species,
                 height=max(p[1] for p in rig.rest.values()))  # reference size: falls take real gravity
        want = {name: rm.measure(rig, gait, 48)[0] for name, gait in rig.motions['gaits'].items()}
        want.update({name: [f['pos'] for f in ra.solve(rig, act)] for name, act in ra.actions(rig).items()})
        check('%s lists its own motions' % species, set(motions) == set(want), str(len(motions)))
        used = ipc.call('rig.preview_motion', character=name_of, motion='walk')
        check('%s moves with its own definition' % species, used['definition'] == species, used['definition'])
        for name, frames in want.items():
            gap, where = 0.0, ''
            for k in range(0, len(frames), max(1, len(frames) // 8)):
                at = k / 48 * motions[name]['seconds'] if motions[name]['loops'] else k / 60
                pose = ipc.call('rig.preview_motion', character=name_of, motion=name, pose_seconds=at)['pose']
                for joint, p in pose.items():
                    d = sum((a - b) ** 2 for a, b in zip(p, frames[k][joint])) ** .5
                    if d > gap:
                        gap, where = d, '%s frame %d' % (joint, k)
            check('%s %s matches the reference' % (species, name), gap < 1e-4, '%.4f mm %s' % (gap * 1000, where))
        ipc.call('rig.set_mode', mode='pose', character=name_of)
        for name in motions:
            ok, made = ipc.try_call('rig.create_motion_clip', character=name_of, name='Check_' + name, motion=name,
                                    rig_revision=used['rig_revision'])
            check('%s clip %s' % (species, name), ok, str(made)[:120])
        ipc.call('rig.set_mode', mode='scene')
    ipc.call('rig.create', character=OLD, template_id='quadruped', height=1.0)
    ok, refused = ipc.try_call('rig.preview_motion', character=OLD, motion='walk')
    check('a rig without the roles is refused', not ok and 'rig_motion_missing_role' in str(refused), str(refused)[:120])
    print('%d/%d PASS' % (sum(checks), len(checks)))
    return 0 if all(checks) else 1


if __name__ == '__main__':
    sys.exit(main())
