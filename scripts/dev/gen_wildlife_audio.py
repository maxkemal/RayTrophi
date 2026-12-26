"""Synthesize the wildlife clips that have no clean public-domain recording (gnat).

Writes <out>/gnat_<n>.wav (mono PCM16 48 kHz, peak -6 dBFS). Deterministic per seed.
Usage: python scripts/dev/gen_wildlife_audio.py [out_dir]
"""
import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

SR = 48000


def drift(rng, n, rate_hz):
    """Smooth random curve with unit standard deviation."""
    x = sosfiltfilt(butter(2, rate_hz, fs=SR, output="sos"), rng.standard_normal(n + SR))[SR // 2:][:n]
    return x / (x.std() + 1e-12)


def gnat(seed, seconds, base_hz):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    # Wing-beat frequency: slow flight manoeuvres plus fast jitter.
    f0 = base_hz * np.exp(0.07 * drift(rng, n, 0.9) + 0.025 * drift(rng, n, 7.0) + 0.006 * drift(rng, n, 60.0))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(n)
    for k, gain in enumerate([1.0, 0.75, 0.5, 0.28, 0.2, 0.1, 0.07], start=1):
        wobble = np.clip(1 + 0.3 * drift(rng, n, 11.0), 0.1, None)
        y += gain * wobble * np.sin(k * phase + rng.uniform(0, 2 * np.pi) + 0.25 * drift(rng, n, 25.0))
    # Breath of air noise modulated by each wing stroke.
    air = sosfiltfilt(butter(2, [1500, 7000], "bandpass", fs=SR, output="sos"), rng.standard_normal(n))
    y += 0.9 * air * (0.5 + 0.5 * np.sin(phase)) ** 2
    # Distance changes as the insect circles the listener.
    near = drift(rng, n, 1.3)
    y *= np.exp(0.42 * near) * np.minimum(1.0, np.linspace(0, seconds / 0.35, n)) \
        * np.minimum(1.0, np.linspace(seconds / 0.45, 0, n))
    y = sosfiltfilt(butter(4, 180, "highpass", fs=SR, output="sos"), y)
    fade = int(0.012 * SR)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    return y * (10 ** (-6 / 20) / np.abs(y).max())


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "RayTrophiStudio", "assets", "audio", "wildlife")
    for i, (seed, seconds, base) in enumerate([(11, 2.6, 610.0), (23, 3.1, 540.0), (47, 3.6, 690.0)], start=1):
        y = gnat(seed, seconds, base)
        wavfile.write(os.path.join(out, f"gnat_{i}.wav"), SR, np.round(y * 32767).astype(np.int16))


if __name__ == "__main__":
    main()
