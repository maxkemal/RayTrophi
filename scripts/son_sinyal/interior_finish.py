"""Apply the indoor finish and camera light to the existing RoadValley RTP."""
import json
import shutil
from copy import deepcopy
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
RTP = BASE / 'RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Highlands_RoadValley.rtp'
SHARED = Path(str(RTP)+'.shared')
SLOTS = (101, 102, 103, 104, 105, 111, 112, *range(157, 167))
LIGHT = 'ss_view_spot'
INPUT = 'ss_view_light_toggle'
RULE = 'ss-view-light'
HINT = 'ss_view_light_hint'


def configure(root, shared):
    game = root['game_design']
    lights = root['lights']
    materials = shared['materials']['materials']
    for slot in SLOTS:
        mat = materials[slot]
        if not mat['normalProperty']['texture'].startswith('assets/station/interior_'):
            raise ValueError(f'Missing authored interior PBR at {slot}')
        strength, scale = (.68, 1.65) if slot == 101 else (.53, 1.27)
        if slot >= 157:
            strength = (.54, .62, .49, .58)[slot % 4]
            scale = (1.18, 1.42, 1.63)[slot % 3]
        mat.update(microDetailStrength=strength, microDetailScale=scale, tileBreakStrength=0.0)

    if any(b.get('key') == 'T' for item in game['input_map'] if item['id'] != INPUT
           for b in item['bindings']):
        raise ValueError('T already mapped')
    if any('T' in keys for keys in game['character_controller']['input_bindings'].values()
           if isinstance(keys, list)):
        raise ValueError('T already bound to the controller')
    # Keep the sun at 31 even when all room lights are visible. The outside-only
    # beacon is addressed by name and the outdoor zone hides 32 indoor lights.
    if not any(lamp['name'] == LIGHT for lamp in lights):
        if lights[30]['name'] != 'ss_ext_antenna_beacon_light' or lights[31]['name'] != 'Sun':
            raise ValueError('Unexpected preview light order')
        if any(a.get('index') == 30 for rule in game['rules_v2']
               for a in rule['actions'] if a['type'] == 'light.set'):
            raise ValueError('Beacon has an indexed action')
        beacon = lights[30]
        beacon['id'] = len(lights)
        lights.append(beacon)
        lights[30] = dict(id=30, name=LIGHT, type=2, angle=13.5, falloff=.2,
                          position=game['character_controller']['spawn'][:],
                          direction=[0, 0, -1], color=[1, 1, 1], intensity=0.0,
                          radius=.022, cast_shadows=True, distance_falloff=2.0,
                          influence_range=18.0, influence_box_enabled=False)

    def put(section, row):
        game[section][:] = [x for x in game[section] if x['id'] != row['id']]
        game[section].append(row)

    put('input_map', dict(id=INPUT, bindings=[dict(device='keyboard', key='T')]))
    when = dict(type='all', conditions=[
        dict(type='event', event='input.pressed', target=INPUT),
        dict(type='var', scope='scene', name='game_state.current', op='==', value='playing')])
    action = dict(type='light.camera_spot', mode='toggle', light=LIGHT,
                  offset=[.14, -.105, .16], focus_m=5.5, intensity=31.0)
    put('rules_v2', dict(id=RULE, when=when, actions=[action]))
    hint = deepcopy(next(x for x in game['hud'] if x['id'] == 'ss_fire_mode_single'))
    hint.pop('visible_expr', None)
    hint.update(id=HINT, text='FENER  [T]', offset=[-74.0, -137.0], color=[196, 214, 221, 230])
    put('hud', hint)


if __name__ == '__main__':
    files = [RTP, SHARED]
    raw = [p.read_bytes() for p in files]
    data = [json.loads(b) for b in raw]
    configure(*data)
    if all(json.loads(b) == obj for b, obj in zip(raw, data)):
        print('Already applied')
    else:
        backup = BASE / 'local_assets/RoadValleyInteriorPBR/before_detail_light'
        backup.mkdir(exist_ok=False)
        staged = []
        for p, obj in zip(files, data):
            shutil.copy2(p, backup/p.name)
            stage = p.with_name(p.name+'.detail-tmp')
            pretty = p == RTP
            stage.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                                        indent=2 if pretty else None,
                                        separators=(',', ': ' if pretty else ':')), encoding='utf8')
            assert json.loads(stage.read_bytes()) == obj
            staged.append(stage)
        if any(p.read_bytes() != b for p, b in zip(files, raw)):
            raise RuntimeError('Scene changed during update')
        staged[1].replace(SHARED)
        try:
            staged[0].replace(RTP)
        except OSError:
            shutil.copy2(backup/SHARED.name, SHARED)
            raise
        print('Updated', RTP, 'backup', backup)
