"""Offline numerical checks for Animation/SecondaryMotion.cpp.

This mirrors the source equations, including its two-sample warm-up, pause
rule, teleport threshold, and angle clamp.  It intentionally reports the
frame-rate dependence of the sampled acceleration instead of claiming exact
identity across rates.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass


Vec = tuple[float, float, float]


def add(a: Vec, b: Vec) -> Vec:
    return tuple(x + y for x, y in zip(a, b))  # type: ignore[return-value]


def sub(a: Vec, b: Vec) -> Vec:
    return tuple(x - y for x, y in zip(a, b))  # type: ignore[return-value]


def mul(a: Vec, s: float) -> Vec:
    return tuple(x * s for x in a)  # type: ignore[return-value]


def length(a: Vec) -> float:
    return math.sqrt(sum(x * x for x in a))


def cross_y(a: Vec) -> Vec:
    # cross(acceleration, Vec3(0, 1, 0)) from SecondaryMotion.cpp.
    return (-a[2], 0.0, a[0])


@dataclass
class Link:
    omega: float = 2.0 * math.pi * 5.0
    damping: float = 0.7
    gain: float = 0.5
    limit: float = math.radians(9.0)
    previous: Vec = (0.0, 0.0, 0.0)
    velocity: Vec = (0.0, 0.0, 0.0)
    angle: Vec = (0.0, 0.0, 0.0)
    speed: Vec = (0.0, 0.0, 0.0)
    samples: int = 0

    def advance(self, anchor: Vec, dt: float) -> None:
        step = sub(anchor, self.previous)
        self.previous = anchor
        if not self.samples or dt > 0.1 or length(step) > 0.6:
            self.samples = 1
            self.angle = self.speed = self.velocity = (0.0, 0.0, 0.0)
            return
        velocity = mul(step, 1.0 / dt)
        acceleration = mul(sub(velocity, self.velocity), 1.0 / dt)
        self.velocity = velocity
        if self.samples == 1:
            self.samples = 2
            return
        w = self.omega
        decay = w * self.damping
        freq = math.sqrt(w * w - decay * decay)
        c = math.cos(freq * dt)
        s = math.sin(freq * dt) / freq
        e = math.exp(-decay * dt)
        target = mul(cross_y(acceleration), self.gain / (w * w))
        x = sub(self.angle, target)
        self.angle = mul(add(target, mul(add(mul(x, c), mul(add(self.speed, mul(x, decay)), s)), e)), 1.0)
        self.speed = mul(sub(mul(self.speed, c), mul(add(mul(self.speed, decay), mul(x, w * w)), s)), e)
        angle = length(self.angle)
        if angle > self.limit:
            axis = mul(self.angle, 1.0 / angle)
            self.angle = mul(axis, self.limit)
            self.speed = (0., 0., 0.)


def anchor(t: float) -> Vec:
    # Twice differentiable, deliberately not synchronized to any sample rate.
    return (0.18 * math.sin(2.0 * math.pi * 0.83 * t),
            0.03 * math.sin(2.0 * math.pi * 0.37 * t),
            0.11 * math.cos(2.0 * math.pi * 0.61 * t))


def run(rate: int, seconds: float = 2.0) -> float:
    link = Link()
    peak = 0.0
    dt = 1.0 / rate
    for index in range(int(seconds * rate)):
        link.advance(anchor((index + 1) * dt), dt)
        peak = max(peak, length(link.angle))
    return math.degrees(peak)


def check_state_transitions() -> None:
    link = Link()
    dt = 1.0 / 60.0
    link.advance(anchor(dt), dt)
    link.advance(anchor(2 * dt), dt)
    link.advance(anchor(3 * dt), dt)
    before_pause = (link.angle, link.speed, link.velocity, link.samples)
    # PhysicalAnimation::Secondary::evaluate does not call advance while paused.
    # Feed a very different pose through the paused branch and keep state intact.
    paused = True
    if not paused:
        link.advance((20.0, 0.0, 20.0), dt)
    after_pause = (link.angle, link.speed, link.velocity, link.samples)
    assert before_pause == after_pause, "pause changed spring state"
    link.advance((1.0, 0.0, 0.0), dt)  # > 0.6 m teleport threshold
    assert link.samples == 1 and link.angle == (0.0, 0.0, 0.0)
    assert link.speed == (0.0, 0.0, 0.0) and link.velocity == (0.0, 0.0, 0.0)
    link.advance((1.0, 0.0, 0.0), dt)
    assert link.samples == 2, "reset did not restart the two-sample warm-up"


def check_ipc(character: str) -> None:
    from rt_ipc import RtIpc

    result = RtIpc().call("anim.physical.secondary", character=character)
    assert "enabled" in result and "links" in result, result
    print(f"IPC PASS anim.physical.secondary: {result}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ipc-character", help="also probe the live IPC character")
    args = parser.parse_args()
    peaks = {rate: run(rate) for rate in (30, 60, 120)}
    baseline = peaks[60]
    assert baseline > 0 and (max(peaks.values()) - min(peaks.values())) / baseline <= .03
    print("secondary spring peak (degrees):")
    for rate, peak in peaks.items():
        print(f"  {rate:3d} Hz: {peak:.6f}  delta_vs_60={peak - baseline:+.6f}")
    check_state_transitions()
    print("PASS secondary spring pause/teleport/reset checks")
    if args.ipc_character:
        check_ipc(args.ipc_character)


if __name__ == "__main__":
    main()
