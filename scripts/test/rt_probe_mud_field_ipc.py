"""Probe (docs/dev/KIOSK_IKINCI_OYUN_FIZIK_OLCUMLERI.md): can a low-voxel MPM mud field run at 60 Hz for a kids' mud-splash game?

Arms (all Vulkan, closed 6x6 m domain, mud layer 0.2 m, Dense 'Mud' preset, sleep off):
  tiny       0.3 m block, 1 ppc        -> chain latency control
  h10_rest   h 0.10, 8 ppc, no motion  -> resting field cost
  h10_stomp  h 0.10, two feet colliders sweeping through the mud at ~2 m/s
  h05_stomp  h 0.05, same feet
Prints wall/GPU ms per frame, substeps, gpu_status and the top kernels.
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # noqa: E402

DT = 1 / 60
DOMAIN = 'T_MudField'
OUT = Path(tempfile.gettempdir()) / 'rt_mud_field.json'
FRAMES = 30
WARM = 5
FOOT = [0.12, 0.10, 0.26]


def main():
    client = RtIpc()
    call = client.call
    assert not call('sim.control_state')['playing'], 'Pause first'
    assert not call('fluid.list_domains')['domains'], 'Use an empty scene'
    data = {}

    def make_foot(name, x):
        obj = call('scene.add_primitive', type='cube', name=name, size=1.0)
        obj = obj.get('name', name) if isinstance(obj, dict) else (obj or name)
        call('scene.set_transform', name=obj, translation=[x, 0.12, 0.0], scale=FOOT)
        call('collider.create', name=name + '_Collider', source_mode='mesh_sdf',
             source_object=obj, enabled=True, fluid_collision_enabled=True,
             contact_friction=0.5, contact_adhesion_pa=0.0)
        start = time.time()
        while not call('collider.get', name=name + '_Collider').get('sdf_ready'):
            if time.time() - start > 120:
                raise RuntimeError(name + ': SDF cook timeout')
            call('fluid.step', dt=1e-4)
            time.sleep(0.1)
        return obj, name + '_Collider'

    def arm(label, voxel, ppc, size_xz, depth, stomp):
        made = []
        call('fluid.create_domain', name=DOMAIN, type='fluid', domain_min=[-3.0, 0.0, -3.0],
             domain_max=[3.0, 1.0, 3.0], voxel_size=voxel)
        try:
            call('fluid.set_param', domain=DOMAIN, enabled=True, visible=False,
                 backend='vulkan', boundary='closed', default_substance='Mud',
                 thermal_liquid_enabled=False, max_particles=2000000)
            call('fluid.set_grain_settings', domain=DOMAIN, sleep=False)
            feet = []
            if stomp:
                feet.append(make_foot('T_MudFootL', -0.6))
                feet.append(make_foot('T_MudFootR', 0.6))
                made.extend(feet)
            call('timeline.set_frame', frame=0)
            h = size_xz / 2
            call('fluid.seed', domain=DOMAIN, seed_min=[-h, 0.0, -h],
                 seed_max=[h, depth, h], particles_per_cell=ppc, replace=True)
            t = [0.0]

            def step():
                if stomp:
                    t[0] += DT
                    for i, (obj, _) in enumerate(feet):
                        ph = t[0] * 2.0 * math.pi * 1.2 + i * math.pi
                        x = (-0.6 if i == 0 else 0.6)
                        z = 0.3 * math.sin(ph)               # peak sweep ~2.3 m/s (0.3 * 7.5 rad/s)
                        y = 0.10 + 0.12 * max(0.0, math.cos(ph))  # lift and stamp down
                        call('scene.set_transform', name=obj, translation=[x, y, z], scale=FOOT)
                call('fluid.step', dt=DT)

            for _ in range(WARM):
                step()
            call('perf.set_gpu_kernel_timing', enabled=True)
            call('perf.gpu_kernel_timings', reset=True)
            for _ in range(3):
                step()
            gpu_timing = call('perf.gpu_kernel_timings', reset=True)
            call('perf.set_gpu_kernel_timing', enabled=False)
            # Wall cost with timing OFF (timing makes async submit synchronous).
            wall = []
            last = {}
            t0 = time.perf_counter()
            for _ in range(FRAMES):
                step()
                last = call('fluid.step_stats', domain=DOMAIN)
                wall.append(last.get('total_ms') or 0.0)
            client_ms = (time.perf_counter() - t0) * 1000.0 / FRAMES
            n = 3
            kernels = sorted(({'kernel': k['kernel'], 'ms': k['ms'] / n, 'calls': k['calls'] / n}
                              for k in gpu_timing.get('kernels', [])), key=lambda k: -k['ms'])
            d = call('fluid.state_digest', domain=DOMAIN)
            row = {
                'particles': d.get('particles'),
                'solver_total_ms_avg': sum(wall) / max(len(wall), 1),
                'solver_total_ms_max': max(wall) if wall else None,
                'client_ms_per_frame': client_ms,
                'gpu_ms': (gpu_timing.get('total_ms') or 0.0) / n,
                'dispatches': sum(k['calls'] for k in kernels),
                'common_substeps': last.get('mixed_common_substeps'),
                'grid_steps': last.get('granular_solver_substeps'),
                'gpu_status': last.get('gpu_status'),
                'stats': {k: v for k, v in last.items() if not isinstance(v, list) or len(v) < 64},
                'kernels': kernels[:15],
            }
            data[label] = row
            OUT.write_text(json.dumps(data, indent=2), encoding='utf-8')
            print(label, json.dumps({k: v for k, v in row.items()
                                     if k not in ('kernels', 'stats')}), flush=True)
            for k in kernels[:10]:
                print(f"    {k['kernel']:<44} {k['ms']:8.2f} ms {k['calls']:7.1f} calls", flush=True)
        finally:
            call('fluid.remove_domain', domain=DOMAIN)
            for obj, col in made:
                try:
                    call('collider.remove', name=col)
                    call('scene.delete', name=obj)
                except Exception as e:  # noqa: BLE001
                    print('cleanup', obj, e, flush=True)

    only = sys.argv[1:] or ['tiny', 'h10_rest', 'h10_stomp', 'h05_stomp']
    arms = {
        'tiny': (0.1, 1, 0.3, 0.3, False),
        'h10_rest': (0.1, 8, 6.0, 0.2, False),
        'h10_stomp': (0.1, 8, 6.0, 0.2, True),
        'h05_stomp': (0.05, 8, 6.0, 0.2, True),
        'game': (0.1, 4, 4.0, 0.2, True),
    }
    try:
        for name in only:
            arm(name, *arms[name])
    finally:
        OUT.write_text(json.dumps(data, indent=2), encoding='utf-8')
        call('timeline.set_frame', frame=0)
        client.close()


if __name__ == '__main__':
    main()
