"""One-shot world services acceptance: msf.ignite and world.trigger_lightning.

Run on an EMPTY scene (the MSF half builds its own matter domain + wooden cube
and removes them; the lightning half edits clouds.lightning / clouds.storms and
restores them).

msf.ignite
  1. No object carries a Material State Field -> the call fails with
     "no MSF domain in scene" (an honest refusal, not a silent no-op).
  2. Build a matter domain + a cube collider with an Oak MSF shell, step the
     sim, record the shell temperature.
  3. Argument errors: a position without radius, an unknown entity.
  4. msf.ignite(entity=cube) -> the ephemeral Thermal field exists, and after
     a few steps the shell is clearly hotter than before.
  5. The field expires by itself and is swept on the next call.

world.trigger_lightning
  With lightning enabled, rate_per_minute = 0 (so NO time-driven flash exists)
  and a storm preset, trigger one strike, advance the timeline a little and
  poll world.cloud_stats: a lane must be active, and with no trigger none is.
  rate 0 + active lane = the flash can only be the forced one.
"""

import json
import time

from rt_ipc import RtIpc, RtIpcError

DOMAIN = 'T_Oneshot'
CUBE = 'T_OneshotCube'
COLLIDER = 'T_OneshotCollider'
DT = 1 / 60


def expect_error(call, needle, method, **params):
    try:
        call(method, **params)
    except RtIpcError as error:
        return needle.lower() in str(error).lower(), str(error)
    return False, 'no error raised'


def shell_max_kelvin(call):
    call('msf.fields')            # requests a host readback
    call('fluid.step', dt=DT)     # one more step lands it
    rows = [f for f in call('msf.fields')['fields'] if f['substance'].startswith('Wood')]
    return (rows[0].get('max_kelvin', 0.0), rows[0].get('temperature_fresh', False)) if rows else (0.0, False)


def msf_part(call, verdicts):
    ok, text = expect_error(call, 'no MSF domain', 'msf.ignite', position=[0, 1, 0], radius=1.0)
    verdicts['msf_refuses_without_field'] = ok
    print('empty-scene msf.ignite ->', text, flush=True)

    created_domain = False
    cube = None
    try:
        call('fluid.create_domain', name=DOMAIN, type='matter',
             domain_min=[-1, 0, -1], domain_max=[1, 2, 1], voxel_size=.05)
        created_domain = True
        call('fluid.set_param', domain=DOMAIN, enabled=True, visible=True, backend='vulkan',
             boundary='closed', default_substance='Water', thermal_liquid_enabled=True)
        cube = call('scene.add_primitive', type='cube', name=CUBE, size=0.6)
        cube = cube.get('name', CUBE) if isinstance(cube, dict) else (cube or CUBE)
        call('collider.create', name=COLLIDER, source_mode='mesh_sdf', source_object=cube,
             msf_substance='Wood (Oak)', gas_interaction_enabled=True,
             gas_ignite_on_contact=True)
        call('timeline.set_frame', frame=0)
        call('fluid.reset')
        for _ in range(60):
            call('fluid.step', dt=DT)
        before, fresh_before = shell_max_kelvin(call)
        print(json.dumps({'before_k': before, 'fresh': fresh_before}), flush=True)

        ok1, _ = expect_error(call, 'radius', 'msf.ignite', position=[0, 1, 0])
        ok2, _ = expect_error(call, 'no MSF field', 'msf.ignite', entity='T_NoSuchObject')
        verdicts['msf_argument_errors'] = ok1 and ok2

        reply = call('msf.ignite', entity=cube, delta_kelvin=900.0, duration_s=1.0)
        print(json.dumps(reply), flush=True)
        field = reply['field']
        names = {f['name'] for f in call('forcefield.list')}
        verdicts['msf_field_created'] = field in names and reply['fields_in_scene'] >= 1
        for _ in range(45):
            call('fluid.step', dt=DT)
        after, fresh_after = shell_max_kelvin(call)
        print(json.dumps({'after_k': after, 'fresh': fresh_after}), flush=True)
        verdicts['msf_shell_heated'] = fresh_after and after > before + 100.0
        # The pulse is 1 s; run past it, then the next call sweeps the field.
        for _ in range(90):
            call('fluid.step', dt=DT)
        second = call('msf.ignite', position=[5, 1, 5], radius=0.5, duration_s=0.1)
        print(json.dumps({'second': second}), flush=True)
        names = {f['name'] for f in call('forcefield.list')}
        # Fields reuse the base name ("MsfIgnite"), so judge the sweep by count:
        # the expired pulse is gone and only the new one remains.
        verdicts['msf_expired_field_swept'] = (second['field'] in names and
                                               second.get('fields_in_scene') == 1 and
                                               second['start_frame'] > reply['end_frame'])
        call('forcefield.remove', field=second['field'])
    finally:
        for method, params in (('collider.remove', {'name': COLLIDER}),
                               ('scene.delete', {'name': cube})):
            if params.get('name'):
                try:
                    call(method, **params)
                except Exception:  # noqa: BLE001 - best effort cleanup
                    pass
        if created_domain:
            try:
                call('fluid.remove_domain', domain=DOMAIN)
            except Exception:  # noqa: BLE001
                pass
        call('timeline.set_frame', frame=0)


def any_lane_active(call, tries=25):
    for _ in range(tries):
        stats = call('world.cloud_stats')
        for backend in stats.get('backends', []):
            if any(e.get('active') for e in backend.get('lightning', [])):
                return True
        time.sleep(0.05)
    return False


def lightning_part(call, verdicts):
    original = call('world.get_clouds')
    keep = {k: original[k] for k in ('lightning', 'storms') if k in original}
    try:
        call('world.apply_cloud_preset', preset='storm')
        call('world.set_clouds', lightning={'enabled': True, 'rate_per_minute': 0.0,
                                            'intensity': 30.0},
             # derive_from_climate=True lets the climate own storms.enabled and
             # silently overrides an explicit enabled=True; take manual control.
             storms={'enabled': True, 'derive_from_climate': False, 'intensity': 1.0,
                     'max_cells': 3})
        # Mature cells need cloud time: park the playhead well into the storm.
        # There is no timeline getter for fps; render settings carry animation_fps.
        # timeline.set_frame counts in the timeline's 24 fps (no getter for it);
        # 40 s of cloud time grows mature storm cells.
        fps = 24
        base = 40 * fps
        call('timeline.set_range', start_frame=0, end_frame=base + 240)
        call('timeline.set_frame', frame=base)
        time.sleep(0.5)
        verdicts['lightning_silent_without_trigger'] = not any_lane_active(call, 10)
        # Aimed strike: independent of cell maturity (a fresh project's timeline
        # ends at frame 250 = 10.4 s, before cells mature, and set_frame clamps).
        reply = call('world.trigger_lightning', position=[0, 0, 0], intensity=1.0)
        print(json.dumps(reply), flush=True)
        # Move the cloud clock forward inside the flash (duration ~0.8 s).
        call('timeline.set_frame', frame=base + max(2, fps // 6))
        verdicts['lightning_forced_flash_visible'] = any_lane_active(call)
        ok, text = expect_error(call, 'intensity', 'world.trigger_lightning', intensity=-1.0)
        verdicts['lightning_argument_error'] = ok
        call('world.set_clouds', lightning={'enabled': False})
        ok, text = expect_error(call, 'lightning is off', 'world.trigger_lightning')
        verdicts['lightning_off_is_explicit'] = ok
        print('lightning off ->', text, flush=True)
    finally:
        try:
            patch = {}
            for key, value in keep.items():
                patch[key] = {k: v for k, v in value.items()
                              if k != 'lightning_effective_rate_per_minute'}
            call('world.set_clouds', **patch)
        except Exception:  # noqa: BLE001
            pass
        call('timeline.set_frame', frame=0)


def main():
    client = RtIpc()
    call = client.call
    verdicts = {}
    try:
        assert not call('sim.control_state')['playing'], 'Pause first'
        msf_part(call, verdicts)
        lightning_part(call, verdicts)
    finally:
        client.close()
    for name, passed in verdicts.items():
        print('PASS' if passed else 'FAIL', name, flush=True)
    if not verdicts or not all(verdicts.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
