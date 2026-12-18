"""Run the fused DEM shader on a synthetic swept tree, without Studio."""
from pathlib import Path
from statistics import median
import struct
import sys
from time import perf_counter

import numpy as np

from test_dem_supports_vulkan import exercise, SOURCE


def run(shader, benchmark=False, near=False, packed=False):
    def case(make, record):
        n, steps = (50000, 32) if benchmark else (3, 2)
        state = np.zeros((n, 3), '<f4')
        state[:, 1] = .019 if near else 1.
        velocity = np.zeros_like(state)
        if not benchmark:
            # The second grain crosses the surface radius within half a skin.
            state[:, 1] = [.026, .023, .019]
            velocity[1, 1] = -4.
        mass = np.ones(2*n + 8, '<f4')
        mass[n:2*n] = .02
        mass[2*n:] = [0, .02, 1, 8, 0, 0, 0, 0]
        blocks = np.zeros(8*n, '<u4')
        blocks[:n] = np.arange(n, dtype='<u4') | 0x80000000
        diag = np.zeros(48, '<u4')
        diag[12] = 1
        # Internal boxes straddle the grains. Leaves are all below them.
        nodes = np.zeros((31, 8), '<f4')
        nodes[:, :3] = [-2, 0, -2]
        nodes[:, 4:7] = [2, 0, 2]
        nodes[:15, 5] = 2
        indices = nodes.view('<u4')
        indices[:15, 3] = 2*np.arange(15)+1
        indices[:15, 7] = 2*np.arange(15)+2
        indices[15:, 3] = 0x80000000
        indices[15, 7] = 1
        tri = np.array([-2, 0, -2, 2, 0, -2, 0, 0, 2], '<f4')
        affine = np.zeros((n, 9), '<f4')
        if packed:
            affine[0] = [0, 3, 2, -3, 0, 1, -2, -1, 0]
        data = [state, velocity, affine, mass, np.arange(1, n+1, dtype='<u4'),
                bytes(4), bytes(12*n), bytes(40*n), bytes(8*7*4*n), blocks, diag, tri,
                nodes, bytes(4), bytes(48*n), bytes(8*n), state]
        buffers = [make(bytes(a)) for a in data]
        headers = np.frombuffer(buffers[15][1], '<u4')[::2]
        stats = np.frombuffer(buffers[10][1], '<u4')
        marker = 0x80000000 if packed else 0
        constants = [struct.pack('<4I16f4I8f', n, 1 | (marker if k == steps-1 else 0), 0, len(nodes),
                     -5, -5, -5, .02, 5, 5, 5, 1000, .001, 1, 1, .5, 0, 0, 0, 0,
                     k, n, 0, steps-1, .05, 0, 0, 0, 10, 0, 0, 1) for k in range(steps)]
        replay = record(buffers, constants, ((n+255)//256, 1, 1))
        times = []
        for _ in range(8 if benchmark else 1):
            headers[:] = 0
            if not benchmark:
                # Keep a skin-only neighbour across the cached substep.
                state_view = np.frombuffer(buffers[0][1], '<f4').reshape(-1, 3)
                state_view[0, 0] = .043
                np.frombuffer(buffers[16][1], '<f4')[0] = .043
                headers[0] = 1
                np.frombuffer(buffers[15][1], '<u4')[1] = 1
            else:
                buffers[0][1][:] = state.tobytes()
                buffers[1][1][:] = velocity.tobytes()
                buffers[9][1][:] = blocks.tobytes()
            stats[:] = diag
            start = perf_counter()
            replay()
            times.append((perf_counter()-start)*1000)
            assert stats[0] == 0 and stats[1] == (43 | marker), stats
            if packed:
                spin = np.frombuffer(buffers[6][1], '<f4').reshape(-1, 3)
                assert list(spin[0]) == [1, -2, 3]
                x, y, z = spin.T
                zeros = np.zeros(n, '<f4')
                rebuilt = np.column_stack([zeros, z, -y, -z, zeros, x, y, -x, zeros])
                assert rebuilt.tobytes() == bytes(buffers[2][1])
        if benchmark:
            print(shader.name, '50k / 32 fused dispatches, ms', round(median(times[1:]), 3),
                  'last node visits', stats[11])
            return
        assert list(headers) == [0x80000001, 0, 0] and stats[7] == 1, headers
        assert stats[11] == 62 and stats[4] == 2, stats
        # Simulate list_build writing fresh counts after the mesh moves up.
        headers[:] = 0
        stats[:] = diag
        np.frombuffer(buffers[12][1], '<f4').reshape(-1, 8)[15:, 5] = .01
        np.frombuffer(buffers[11][1], '<f4')[1::3] = .01
        replay()
        assert not any(headers) and stats[0] == 0 and stats[4] == 3, stats
        print('PASS DEM clearance, approaching contact and list invalidation')

    exercise(shader, case)


if __name__ == '__main__':
    path = next((Path(s) for s in sys.argv[1:] if not s.startswith('--')),
                SOURCE.with_name('sim_matter_grain_step.spv'))
    run(path, '--bench' in sys.argv, '--near' in sys.argv)
    if '--bench' not in sys.argv:
        run(path, packed=True)
        print('PASS DEM angular readback, bitwise affine parity')
