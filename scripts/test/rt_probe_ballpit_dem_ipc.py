"""Probe (docs/dev/KIOSK_IKINCI_OYUN_FIZIK_OLCUMLERI.md): DEM ball pit (kids' mall kiosk) cost at 60 Hz.

Usage: probe_ballpit_dem.py <label> <stiffness_n_m> <contact_resolution> <parcels> [sleep 0|1]
Ball: radius 3.5 cm, hollow plastic (~10 g -> grain density ~58 kg/m3).
Phases: drop+settle (frames 0..119), rest (120..179), stir with two foot colliders (180..239).
"""
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # noqa: E402

DT = 1 / 60
DOMAIN = 'T_BallPit'
SUB = 'T_BallPitBall'
SOURCE = 'T_BallPitSrc'
R = 0.035
STIFF_PER_R = 8.0e5
OUT = Path(tempfile.gettempdir()) / 'rt_ballpit.json'
FOOT = [0.12, 0.10, 0.26]
KEYS = ['substeps', 'substep_limit', 'sleeping_grains', 'state_resident', 'host_ms', 'upload_bytes', 'download_bytes', 'contacts_last_substep']


def main():
    label, k, res, parcels = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    sleep = len(sys.argv) > 5 and sys.argv[5] == '1'
    client = RtIpc()

    def call(method, **p):
        r = client.call(method, **p)
        if isinstance(r, dict) and (r.get('ok') is False or '__error' in r):
            raise RuntimeError((method, r))
        return r

    assert not call('sim.control_state')['playing'], 'Pause first'
    assert not call('fluid.list_domains')['domains'], 'Use an empty scene'
    made = []
    data = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {}
    try:
        names = {s.get('name') for s in call('substance.list').get('substances', [])} \
            if isinstance(call('substance.list'), dict) else set()
        if SUB not in names:
            call('substance.derive', name=SUB, based_on='Gravel')
        # bulk density = grain density * packing
        call('substance.set', name=SUB, fields={
            'density': 58.0 * 0.6, 'grain_friction': 0.3, 'grain_rolling_friction': 0.02,
            'grain_restitution': float(sys.argv[6]) if len(sys.argv) > 6 else 0.5, 'grain_packing_fraction': 0.6, 'grain_real_radius_m': R})
        call('fluid.create_domain', name=DOMAIN, type='matter', domain_min=[-1.5, 0, -1.5],
             domain_max=[1.5, 2.6, 1.5], voxel_size=0.1)
        call('fluid.set_param', domain=DOMAIN, enabled=True, visible=False, backend='vulkan',
             boundary='closed', default_substance=SUB, solid_phase=False,
             thermal_liquid_enabled=False, max_particles=2000000)
        try:
            call('fluid.set_pore_exchange', domain=DOMAIN, enabled=False,
                 wet_response_enabled=False, wet_appearance_enabled=False)
        except Exception as e:  # noqa: BLE001
            print('pore_exchange', e)
        call('fluid.reset')
        call('fluid.set_grain_settings', domain=DOMAIN, radius_m=R,
             stiffness_scale=k / (STIFF_PER_R * R), contact_resolution=res,
             max_substeps=4096, sleep=sleep)
        gs = call('fluid.grain_settings', domain=DOMAIN)
        print('grain_settings', json.dumps(gs)[:600], flush=True)
        feet = []
        for i, x in enumerate((-0.4, 0.4)):
            n = 'T_BallFoot%d' % i
            obj = call('scene.add_primitive', type='cube', name=n, size=1.0)
            obj = obj.get('name', n) if isinstance(obj, dict) else (obj or n)
            call('scene.set_transform', name=obj, translation=[x, 0.25, 0], scale=FOOT)
            call('collider.create', name=n + '_C', source_mode='mesh_sdf', source_object=obj,
                 enabled=True, fluid_collision_enabled=True)
            t0 = time.time()
            while not call('collider.get', name=n + '_C').get('sdf_ready'):
                if time.time() - t0 > 60:
                    raise RuntimeError('sdf timeout')
                time.sleep(0.1)
            feet.append(obj)
            made.append((obj, n + '_C'))
        for si, sx in enumerate((-0.9, 0.0, 0.9)):
            call('flow_source.create', name=SOURCE + str(si), domain=DOMAIN, enabled=True, phase='liquid',
                 source_mode='point', fluid_substance=SUB, position=[sx, 1.9, 0], radius=0.45,
                 velocity=[0, 0, 0], fluid_velocity_spread=0., limit_parcels=True, parcels=parcels // 3, use_mass_limit=False,
                 use_time_limit=True, start_time=0., end_time=3.0,
                 fluid_particles_per_second=parcels / 3 / 2.5,
                 fluid_temperature_override=True, fluid_temperature_kelvin=293.15)
            call('flow_source.update', name=SOURCE + str(si), use_mass_limit=False, max_emitted_mass_kg=1.0e6)
        call('timeline.set_frame', frame=0)

        t = [0.0]

        def step(stir):
            if stir:
                t[0] += DT
                for i, obj in enumerate(feet):
                    ph = t[0] * 2 * math.pi * 1.2 + i * math.pi
                    call('scene.set_transform', name=obj,
                         translation=[-0.4 if i == 0 else 0.4, 0.25, 0.3 * math.sin(ph)], scale=FOOT)
            call('fluid.step', dt=DT)
            st = call('fluid.step_stats', domain=DOMAIN)
            return st

        phases = {}

        def run(name, frames, stir=False):
            tot, subs = [], []
            for _ in range(frames):
                st = step(stir)
                tot.append(st.get('total_ms') or 0.0)
            rt = call('fluid.matter_models', domain=DOMAIN).get('grain_diagnostics', {}).get('runtime', {})
            dig = call('fluid.state_digest', domain=DOMAIN)
            phases[name] = {'median_ms': statistics.median(tot), 'max_ms': max(tot),
                            'particles': dig.get('particles'), 'runtime': rt}
            print(name, json.dumps({k2: v for k2, v in phases[name].items() if k2 != 'runtime'}),
                  json.dumps({q: rt.get(q) for q in KEYS}), flush=True)

        run('drop', 200)
        run('settle', 120)
        run('rest', 60)
        run('stir', 60, stir=True)
        call('perf.set_gpu_kernel_timing', enabled=True)
        call('perf.gpu_kernel_timings', reset=True)
        for _ in range(3):
            step(True)
        tm = call('perf.gpu_kernel_timings', reset=True)
        call('perf.set_gpu_kernel_timing', enabled=False)
        ks = sorted(tm.get('kernels', []), key=lambda q: -q['ms'])[:8]
        phases['stir_gpu_ms'] = (tm.get('total_ms') or 0) / 3
        phases['stir_kernels'] = [{'k': q['kernel'], 'ms': q['ms'] / 3, 'calls': q['calls'] / 3} for q in ks]
        print('stir_gpu_ms', phases['stir_gpu_ms'], json.dumps(phases['stir_kernels']), flush=True)
        data[label] = {'k': k, 'res': res, 'parcels': parcels, 'sleep': sleep, 'phases': phases}
    finally:
        OUT.write_text(json.dumps(data, indent=2), encoding='utf-8')
        for obj, col in made:
            try:
                call('collider.remove', name=col)
                call('scene.delete', name=obj)
            except Exception as e:  # noqa: BLE001
                print('cleanup', e)
        for fn, kw in (('flow_source.remove', {'name': SOURCE + '0'}), ('flow_source.remove', {'name': SOURCE + '1'}), ('flow_source.remove', {'name': SOURCE + '2'}),
                       ('fluid.remove_domain', {'domain': DOMAIN})):
            try:
                call(fn, **kw)
            except Exception as e:  # noqa: BLE001
                print('cleanup', fn, e)
        call('timeline.set_frame', frame=0)
        client.close()


if __name__ == '__main__':
    main()
