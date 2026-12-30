"""Generated character body in the running Studio: rig, meshes, authored weights, undo.

    python -B scripts/test/rt_rig_body_ipc.py

Run it in an empty scene; it leaves one wolf (BodyCheckWolf) with a walk clip to look at.
"""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_ipc import RtIpc  # noqa: E402

NAME, SMALL = 'BodyCheckWolf', 'BodyCheckSmall'
BODIES = Path(__file__).resolve().parents[2] / 'RayTrophiStudio/assets/characters/bodies'


def expected_parts(character, species):
    eye = json.loads((BODIES / (species + '.json')).read_text(encoding='utf8'))['eye']
    parts = ['Body', 'Mouth', 'Nose', 'Eyes', 'Claws', 'Teeth', 'Tongue']
    if not eye.get('iris'):
        parts.append('Pupils')
    return {character + '_' + part: part for part in parts}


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
    counts = dict(Body=23230, Mouth=306, Nose=988, Eyes=444, Pupils=84, Claws=640, Teeth=1440, Tongue=120)
    want = {mesh: counts[part] for mesh, part in expected_parts(NAME, 'wolf').items()}
    check('%d wolf meshes' % len(want), len(made['meshes']) == len(want) and points == want, str(points))
    bound = ipc.call('rig.get_binding', character=NAME)
    check('bound with its own weights', bound['bound'] and bound['algorithm'] == 'authored' and
          all(p['present'] for p in bound['parts']) and len(bound['parts']) == len(points), str(bound)[:160])
    for mesh in points:
        w = ipc.call('rig.weight_stats', mesh=mesh)
        check('weights of ' + mesh, w['contract_valid'] and w['bone_indices_verified'] and w['max_influences'] <= 4 and
              w['unweighted_vertices'] == 0, 'most bones per point %s' % w['max_influences'])
    for species in ('puma', 'lynx', 'cat', 'fox', 'jackal', 'dog'):
        character = 'BodyCheck_' + species
        expected = expected_parts(character, species)
        ok, out = ipc.try_call('rig.create_body', character=character, body=species)
        check('body of ' + species, ok and len(out['meshes']) == len(expected) and
              {m['mesh'] for m in out['meshes']} == expected.keys(), str(out)[:100])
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
