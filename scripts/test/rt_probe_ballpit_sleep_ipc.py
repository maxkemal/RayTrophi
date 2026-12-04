"""Probe (docs/dev/KIOSK_IKINCI_OYUN_FIZIK_OLCUMLERI.md): why does a resting DEM ball pit not fall asleep?

Same ball as probe_ballpit_dem.py (R 3.5 cm, ~10 g, k 300 N/m, e from argv).
Sleep on, contact probe on; after drop+settle, prints the final-substep sleep
blockers (speed / force balance / torque balance / coupling) every 60 frames.
Usage: probe_ballpit_sleep.py [restitution] [sleep_speed_m_s] [sleep_time_s]
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # noqa: E402

DT = 1 / 60
DOMAIN, SUB, SOURCE = 'T_BallPitSleep', 'T_BallPitBall', 'T_BallPitSleepSrc'
R = 0.035
OUT = Path(tempfile.gettempdir()) / 'rt_ballpit_sleep.json'


def find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def main():
    e = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    sleep_speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.002
    sleep_time = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    client = RtIpc()
    call = client.call
    assert not call('sim.control_state')['playing'], 'Pause first'
    assert not call('fluid.list_domains')['domains'], 'Use an empty scene'
    rows = []
    try:
        try:
            call('substance.derive', name=SUB, based_on='Gravel')
        except Exception:  # noqa: BLE001  (already derived in this session)
            pass
        call('substance.set', name=SUB, fields={
            'density': 58.0 * 0.6, 'grain_friction': 0.3, 'grain_rolling_friction': 0.02,
            'grain_restitution': e, 'grain_packing_fraction': 0.6, 'grain_real_radius_m': R})
        call('fluid.create_domain', name=DOMAIN, type='matter', domain_min=[-1.5, 0, -1.5],
             domain_max=[1.5, 2.6, 1.5], voxel_size=0.1)
        call('fluid.set_param', domain=DOMAIN, enabled=True, visible=False, backend='vulkan',
             boundary='closed', default_substance=SUB, solid_phase=False,
             thermal_liquid_enabled=False, max_particles=2000000)
        call('fluid.reset')
        call('fluid.set_grain_settings', domain=DOMAIN, radius_m=R,
             stiffness_scale=300.0 / (8.0e5 * R), contact_resolution=8, max_substeps=4096,
             sleep=True, sleep_speed_m_s=sleep_speed, sleep_time_s=sleep_time,
             contact_probe_enabled=True)
        call('flow_source.create', name=SOURCE, domain=DOMAIN, enabled=True, phase='liquid',
             source_mode='point', fluid_substance=SUB, position=[0, 1.9, 0], radius=0.6,
             velocity=[0, 0, 0], fluid_velocity_spread=0., limit_parcels=True, parcels=6000,
             use_mass_limit=False, use_time_limit=True, start_time=0., end_time=2.0,
             fluid_particles_per_second=3000.)
        call('flow_source.update', name=SOURCE, use_mass_limit=False, max_emitted_mass_kg=1.0e6)
        call('timeline.set_frame', frame=0)
        gpu = {}
        for frame in range(1, 601):
            timed = frame in (241, 242, 243, 561, 562, 563)
            if frame in (241, 561):
                call('perf.set_gpu_kernel_timing', enabled=True)
                call('perf.gpu_kernel_timings', reset=True)
            call('fluid.step', dt=DT)
            if frame in (243, 563):
                tm = call('perf.gpu_kernel_timings', reset=True)
                call('perf.set_gpu_kernel_timing', enabled=False)
                ks = sorted(tm.get('kernels', []), key=lambda q: -q['ms'])[:6]
                gpu[frame] = {'gpu_ms': (tm.get('total_ms') or 0) / 3,
                              'kernels': [(q['kernel'], round(q['ms'] / 3, 3), q['calls'] / 3) for q in ks]}
                print('GPU', frame, json.dumps(gpu[frame]), flush=True)
            if frame % 60 == 0:
                st = call('fluid.step_stats', domain=DOMAIN)
                mm = call('fluid.matter_models', domain=DOMAIN)
                rt = find(mm, 'runtime') or {}
                probe = find(mm, 'contact_probe') or {}
                sleep = probe.get('sleep', {})
                dom = [d for d in call('fluid.list_domains')['domains'] if d['name'] == DOMAIN][0]
                row = {'frame': frame, 'particles': dom.get('particle_count'),
                       'total_ms': st.get('total_ms'), 'substeps': rt.get('substeps'),
                       'sleeping': rt.get('sleeping_grains'),
                       'live_max_speed': dom.get('live_max_speed_m_s'),
                       'max_speed_probe': probe.get('max_speed_m_s') or probe.get('max_grain_speed_m_s'),
                       'sleep': {k: v for k, v in sleep.items() if isinstance(v, (int, float, bool))}}
                rows.append(row)
                print(json.dumps(row), flush=True)
        OUT.write_text(json.dumps({'e': e, 'rows': rows, 'gpu': gpu, 'last_probe': find(
            call('fluid.matter_models', domain=DOMAIN), 'contact_probe')}, indent=2), encoding='utf-8')
    finally:
        for fn, kw in (('flow_source.remove', {'name': SOURCE}), ('fluid.remove_domain', {'domain': DOMAIN})):
            try:
                call(fn, **kw)
            except Exception as ex:  # noqa: BLE001
                print('cleanup', fn, ex)
        call('timeline.set_frame', frame=0)
        client.close()


if __name__ == '__main__':
    main()
