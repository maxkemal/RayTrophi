"""Per-block GPU cost of the raster material shader (viewport.set_shading_profile).

Usage: python scripts/test/measure_shading_profile.py [--player] [--settle 3]
Prints main_pass / frame GPU ms for the production shader and for each block
compiled out on its own; the delta is that block's cost. Always restores the
production shader (off=[]) at the end, also on error.
"""
import argparse, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_ipc import RtIpc, PLAYER_PIPE_NAME

ap = argparse.ArgumentParser()
ap.add_argument('--player', action='store_true', help='talk to RayTrophiPlayer instead of Studio')
ap.add_argument('--settle', type=float, default=3.0, help='seconds of frames per sample')
ap.add_argument('--blocks', default='', help='comma list; default = every available block')
a = ap.parse_args()
i = RtIpc(PLAYER_PIPE_NAME) if a.player else RtIpc()


def apply(off):
    i.call('viewport.set_shading_profile', off=off)
    for _ in range(100):
        time.sleep(0.1)
        if i.call('viewport.shading_profile')['applied']:
            return True
    return False


def sample():
    time.sleep(1.0)
    i.call('viewport.reset_frame_timings')
    time.sleep(a.settle)
    t = i.call('viewport.frame_timings')
    st = {s['name']: s['gpu_mean_ms'] for s in t['stages']}
    return st.get('main_pass', 0.0), t.get('frame_gpu_mean_ms', 0.0)


avail = i.call('viewport.shading_profile')['available']
blocks = [b for b in a.blocks.split(',') if b] or avail
fails = 0
try:
    if not apply([]):
        print('FAIL production profile never applied'); sys.exit(1)
    base_main, base_gpu = sample()
    print('%-14s main %6.2f ms  gpu %6.2f ms' % ('production', base_main, base_gpu))
    for b in blocks:
        if not apply([b]):
            print('%-14s FAIL pipeline not rebuilt' % b); fails += 1; continue
        m, g = sample()
        print('%-14s main %6.2f ms  gpu %6.2f ms  block cost %+6.2f ms' % (b, m, g, base_main - m))
finally:
    ok = apply([])
    print('restored production shader' if ok else 'FAIL restore not applied'); fails += 0 if ok else 1
sys.exit(1 if fails else 0)
