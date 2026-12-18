"""Check the actual linked-label shader's compact and full publication modes."""
from pathlib import Path
import struct
import sys

import numpy as np

from test_dem_supports_vulkan import SOURCE, exercise


def check(make, record):
    n = 128
    for capacity, changes in [(0, 17), (32, 0), (32, 4), (32, 32), (32, 33), (32, n)]:
        # Empty neighbour list means spray. Include frozen and mist branches
        # and unrelated per-parcel bits that must survive the update.
        flags = (np.arange(n, dtype='<u4') << 16) | 2
        flags[0] |= 8
        mass = np.ones(n, '<f4')
        mass[1] = .1
        labels = np.full(n, 2, '<u4')
        labels[:2] = [6, 5]
        expected = flags | (labels << 8)
        flags[changes:] = expected[changes:]
        header = np.zeros(5 + 2 * capacity, '<u4')
        header[4] = 3  # clear and scatter already ran
        buffers = [make(bytes(a)) for a in (bytes(12*n), flags, bytes.fromhex('ffffffff'),
                                            bytes(4*n), header, mass)]
        push = struct.pack('<9if6If3I', 1, 1, 1, n, 0, 0, 0, 0, 1, 1.,
                           0xf00, 8, 8, 1, 2, 6, .15, 5, 1, capacity)
        replay = record(buffers, [push], (1, 1, 1))
        replay()
        stats = np.frombuffer(buffers[4][1], '<u4')
        assert stats[0] == 0 and stats[2] == changes
        assert stats[4] == (15 if capacity else 7)
        full = np.frombuffer(buffers[1][1], '<u4')
        np.testing.assert_array_equal(full, expected)
        if capacity and changes <= capacity:
            delta = stats[5:5+2*changes].reshape(-1, 2)
            flags[delta[:, 0]] = delta[:, 1]
            np.testing.assert_array_equal(flags, full)
    print('PASS Vulkan labels: legacy, unchanged, sparse, capacity and full fallback')


if __name__ == '__main__':
    path = SOURCE.with_name('sim_fluid_label_link_classify.spv')
    exercise(Path(sys.argv[1]) if len(sys.argv) > 1 else path, check)
