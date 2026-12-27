"""Generated character body in the running Studio: rig, meshes, authored weights, undo.

    python -B scripts/test/rt_rig_body_ipc.py

Run it in an empty scene; it leaves one wolf (BodyCheckWolf) with a walk clip to look at.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_ipc import RtIpc  # noqa: E402

NAME, SMALL = 'BodyCheckWolf', 'BodyCheckSmall'


def main():
    ipc = RtIpc()
    checks = []

    def check(name, ok, detail=''):
        checks.append(bool(ok))
        print(('PASS ' if ok else 'FAIL ') + name + (' | %s' % detail if detail else ''))

    bodies = {row['body']: row for row in ipc.call('rig.list_bodies')}
    check('wolf body listed with its rig', bodies.get('wolf', {}).get('rig_found'), str(bodies)[:120])
    ok, out = ipc.try_call('rig.create_body', character=NAME, body='no_such_body')
    check('unknown body is refused', not ok and 'unknown_body' in str(out), str(out)[:100])

    made = ipc.call('rig.create_body', character=NAME, body='wolf')
    points = {m['mesh']: m['vertices'] for m in made['meshes']}
    want = dict(Body=23230, Mouth=306, Nose=988, Eyes=444, Pupils=84, Claws=640, Teeth=1440, Tongue=120)
    check('eight meshes', points == {NAME + '_' + k: v for k, v in want.items()}, str(points))
    bound = ipc.call('rig.get_binding', character=NAME)
    check('bound with its own weights', bound['bound'] and bound['algorithm'] == 'authored' and
          all(p['present'] for p in bound['parts']) and len(bound['parts']) == 8, str(bound)[:160])
    for mesh in points:
        w = ipc.call('rig.weight_stats', mesh=mesh)
        check('weights of ' + mesh, w['contract_valid'] and w['bone_indices_verified'] and w['max_influences'] <= 4 and
              w['unweighted_vertices'] == 0, 'most bones per point %s' % w['max_influences'])
    for species in ('puma', 'lynx', 'cat', 'fox', 'jackal', 'dog'):
        ok, out = ipc.try_call('rig.create_body', character='BodyCheck_' + species, body=species)
        check('body of ' + species, ok and len(out['meshes']) == 8, str(out)[:100])
        if ok:
            ipc.call('undo')
    ok, out = ipc.try_call('rig.create_body', character=NAME, body='wolf')
    check('the same name is refused', not ok, str(out)[:100])

    small = ipc.call('rig.create_body', character=SMALL, body='wolf', height=0.5)
    check('other size', abs(small['height'] - 0.5) < 1e-5)
    ipc.call('undo')
    names = ipc.call('rig.list_characters')
    gone = not ipc.try_call('rig.weight_stats', mesh=SMALL + '_Body')[0]
    check('one undo removes rig and meshes', SMALL not in names and gone and NAME in names, str(names)[:100])

    ipc.call('rig.set_mode', mode='pose', character=NAME)
    revision = ipc.call('rig.preview_motion', character=NAME, motion='walk')['rig_revision']
    ok, out = ipc.try_call('rig.create_motion_clip', character=NAME, name='BodyCheckWalk', motion='walk', rig_revision=revision)
    check('walk clip on the body', ok, str(out)[:120])
    ipc.call('rig.set_mode', mode='scene')
    print('%d/%d PASS' % (sum(checks), len(checks)))
    return 0 if all(checks) else 1


if __name__ == '__main__':
    sys.exit(main())
