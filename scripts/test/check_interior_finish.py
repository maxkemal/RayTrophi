"""Check scene offline. Optional --player or --studio uses an already running host."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son_sinyal'))
from interior_finish import RTP, SHARED, SLOTS, INPUT, RULE, LIGHT, HINT, configure


def offline():
    root = json.loads(RTP.read_bytes())
    shared = json.loads(SHARED.read_bytes())
    game = root['game_design']
    mats = shared['materials']['materials']
    rows = game['impact_paint']['surfaces'] + game['impact_paint']['additional_surfaces']
    profiles = {x['material_id']: x['profile'] for x in rows}
    for slot in SLOTS:
        m = mats[slot]
        assert profiles[slot] in ('painted_steel', 'rubber')
        assert 0 < m['microDetailStrength'] <= 1 and .1 <= m['microDetailScale'] <= 10
        assert m['tileBreakStrength'] == 0
        assert 'interior_' in m['normalProperty']['texture']
    assert [a['id'] for a in game['input_map'] for b in a['bindings']
            if b.get('key') == 'T'] == [INPUT]
    rule, = [r for r in game['rules_v2'] if r['id'] == RULE]
    event, state = rule['when']['conditions']
    assert event['event'] == 'input.pressed' and event['target'] == INPUT
    assert state['value'] == game['game_state']['initial'] == 'playing'
    action, = rule['actions']
    assert action['type'] == 'light.camera_spot' and action['mode'] == 'toggle'
    assert action['light'] == LIGHT and action['intensity'] > 0
    assert math.hypot(*action['offset']) < game['character_controller']['capsule_radius']
    lights = root['lights']
    spot, = [lamp for lamp in lights if lamp['name'] == LIGHT]
    assert lights.index(spot) < 32 and lights[31]['name'] == 'Sun'
    assert spot['type'] == 2 and spot['intensity'] == 0 and spot['cast_shadows']
    assert 10 <= spot['angle'] <= 16 and action['focus_m'] < spot['influence_range']
    assert len({x['id'] for x in lights}) == len(lights)
    assert any(x['id'] == HINT and '[T]' in x['text'] for x in game['hud'])
    copy_root, copy_shared = deepcopy(root), deepcopy(shared)
    configure(copy_root, copy_shared)
    assert copy_root == root and copy_shared == shared
    print('PASS offline: 17 finishes, light budget, bindings, rule, HUD, idempotence')


def player():
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc
    call = RtIpc(PLAYER_PIPE_NAME).call
    index, = [x['index'] for x in call('lights.list') if x['name'] == LIGHT]

    def read():
        return call('lights.get', index=index)

    def tap(on):
        assert call('game.input_map', operation='tap_key', config={'key': 'T'})['queued']
        deadline = time.monotonic()+5
        while time.monotonic() < deadline:
            lamp = read()
            if (lamp['intensity'] > 0) == on:
                return lamp
            time.sleep(.05)
        raise AssertionError('T did not change spot intensity in the active session')

    initial = read()
    assert initial['intensity'] == 0
    try:
        lit = tap(True)
        assert lit['visible'] and lit['position'] != initial['position']
        assert math.isclose(math.hypot(*lit['direction']), 1, abs_tol=.001)
    finally:
        if read()['intensity'] > 0:
            restored = tap(False)
            assert restored['position'] == initial['position']
            assert restored['direction'] == initial['direction']
    print('PASS Player on/off and pose restore')


def studio():
    from rt_ipc import RtIpc
    ipc = RtIpc()
    for key, value, invalid in [('micro_detail_strength', .36, 1.1),
                                ('micro_detail_scale', 1.4, .01)]:
        args = dict(material_name='ss_floor_impact_shell', param=key)
        old = ipc.call('material.get_param', **args)
        try:
            ipc.call('material.set_param', **args, value=value)
            ok, _ = ipc.try_call('material.set_param', **args, value=invalid)
            assert not ok
            assert math.isclose(ipc.call('material.get_param', **args), value, abs_tol=.0001)
        finally:
            ipc.call('material.set_param', **args, value=old)
    print('PASS Studio material validation and restore')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--player', action='store_true')
    parser.add_argument('--studio', action='store_true')
    args = parser.parse_args()
    offline()
    if args.player:
        player()
    if args.studio:
        studio()
