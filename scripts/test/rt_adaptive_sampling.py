"""Offline regression for raygen's Welford stop rule, not a GPU benchmark."""

from pathlib import Path

import numpy as np


def warmup(lights, minimum=1):
    return max(minimum, 4 if lights <= 1 else min(10 * lights, 64))


def simulate(minimum, threshold, lights=3):
    # Uniform non-fill selection. One visible key, two occluded lights and
    # faint indirect noise. Rewind the stream for each comparison.
    rng = np.random.default_rng(2812)
    mean = np.zeros(200_000, dtype=np.float32)
    m2 = np.zeros_like(mean)
    count = np.zeros_like(mean)
    active = np.ones(mean.shape, dtype=bool)
    for n in range(1, 65):
        sample = 0.01 + 0.0001 * rng.random(mean.shape, dtype=np.float32)
        sample += rng.integers(lights, size=mean.shape) == 0
        delta = sample - mean
        m2 += active * delta * delta * (n - 1) / n
        mean += active * delta / n
        count += active
        if threshold > 0 and n >= minimum:
            error = np.sqrt(m2 / (n - 1) / n) / mean
            active &= ~((m2 > 0) & (mean > 1e-5) & (error < threshold))
    # A single key hit even on the last draw takes the mean above 0.02.
    return np.count_nonzero(mean < 0.02), count


if __name__ == "__main__":
    old, _ = simulate(4, 0.01)
    off, full = simulate(4, 0)
    print(f"Unlit pixels per {full.size}: old={old}, threshold=0: {off}")
    assert old > full.size // 10 and off == 0 and np.all(full == 64)

    source = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders/raygen.rgen"
    shader = source.read_text(encoding="utf-8")
    assert "cam.lightCount <= 1u ? 4u : min(10u * cam.lightCount, 64u)" in shader
    assert "max(cam.minSamples, warmup)" in shader
    assert "cam.varianceThreshold > 0.0" in shader
    assert warmup(0) == warmup(1) == 4
    assert warmup(100) == 64 and warmup(3, 128) == 128
    fixed, counts = simulate(warmup(3), 0.01)
    print(f"New rule: {fixed}, earliest stop: {counts.min():g}")
    assert fixed <= full.size // 10_000 and counts.min() >= warmup(3)
    _, single = simulate(warmup(1), 0.01, lights=1)
    assert np.all(single == 4)
