#!/usr/bin/env python3
"""Top-down deterministic SVG trace viewer for Living World insect core (package B4).

Runs the offline fauna_trace_dump executable (no Studio launch) and writes a deterministic
SVG showing the 25 m ring, 8 m cells, flight paths, perch sites, and threats.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "RayTrophiStudio" / "assets" / "fauna" / "insects"


def ensure_dumper() -> Path:
    out_dir = Path(tempfile.gettempdir()) / "rt_fauna_test"
    exe = out_dir / "fauna_trace_dump.exe"
    if exe.exists():
        return exe
    bat = ROOT / "scripts" / "test" / "build_fauna_test.bat"
    subprocess.run(["cmd", "/c", str(bat)], check=True)
    if not exe.exists():
        raise FileNotFoundError(f"Expected {exe} after running {bat}")
    return exe


def build_svg(lines: list[str]) -> str:
    meta = {"species": "unknown", "seed": 0, "duration": 0.0, "ring_m": 25.0}
    attractors: list[tuple[float, float]] = []
    threats: list[tuple[float, float, float]] = []
    trails: dict[int, list[tuple[float, float]]] = {}
    events: list[tuple[str, float, float]] = []

    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        if "meta" in obj:
            meta = obj["meta"]
        elif "attractor" in obj:
            x, z = obj["attractor"]
            attractors.append((x, z))
        elif "threat" in obj:
            x, z, r = obj["threat"]
            threats.append((x, z, r))
        elif "p" in obj:
            kid, _step, x, z = obj["p"]
            trails.setdefault(int(kid), []).append((x, z))
        elif "ev" in obj:
            kind, x, z = obj["ev"]
            events.append((kind, x, z))

    size = 640
    ring_m = float(meta.get("ring_m", 25.0))
    span = ring_m * 1.15
    scale = (size * 0.5) / span
    cx = size * 0.5
    cy = size * 0.5

    def tx(x: float) -> float:
        return cx + x * scale

    def tz(z: float) -> float:
        return cy - z * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}">',
        '<rect width="100%" height="100%" fill="#10161d"/>',
    ]

    # 8 m cell grid
    cell = 8.0
    g = -int(span // cell + 1) * cell
    while g <= span + cell:
        px = tx(g)
        pz = tz(g)
        parts.append(
            f'<line x1="{px:.2f}" y1="0" x2="{px:.2f}" y2="{size}" '
            f'stroke="#1e2934" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="0" y1="{pz:.2f}" x2="{size}" y2="{pz:.2f}" '
            f'stroke="#1e2934" stroke-width="1"/>'
        )
        g += cell

    # 25 m living ring
    parts.append(
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{ring_m * scale:.2f}" '
        f'fill="none" stroke="#3a6ea5" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )

    # Threat zones
    for x, z, r in threats:
        parts.append(
            f'<circle cx="{tx(x):.2f}" cy="{tz(z):.2f}" r="{r * scale:.2f}" '
            f'fill="rgba(220,60,60,0.16)" stroke="#dc3c3c" stroke-width="1.5" '
            f'stroke-dasharray="4,3"/>'
        )

    # Attractors (perch sites)
    for x, z in attractors:
        parts.append(
            f'<circle cx="{tx(x):.2f}" cy="{tz(z):.2f}" r="4.5" '
            f'fill="#e6b84c" stroke="#221a08" stroke-width="1"/>'
        )

    # Flight trails (sorted by key for strict determinism)
    palette = ["#6ad1ff", "#8ce08c", "#ff9f68", "#c792ea", "#f78c6c", "#89ddff"]
    for idx, kid in enumerate(sorted(trails.keys())):
        pts = trails[kid]
        if len(pts) < 2:
            continue
        color = palette[idx % len(palette)]
        coord_str = " ".join(f"{tx(x):.2f},{tz(z):.2f}" for x, z in pts)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.2" '
            f'stroke-opacity="0.8" points="{coord_str}"/>'
        )

    # Event markers
    for kind, x, z in events:
        if kind == "landed":
            parts.append(
                f'<rect x="{tx(x)-2.5:.2f}" y="{tz(z)-2.5:.2f}" width="5" height="5" '
                f'fill="#55ff88"/>'
            )
        elif kind == "startled":
            parts.append(
                f'<circle cx="{tx(x):.2f}" cy="{tz(z):.2f}" r="3.2" fill="#ff5555"/>'
            )

    title = (
        f'species={meta["species"]} seed={meta["seed"]} '
        f'duration={meta["duration"]}s trails={len(trails)} events={len(events)}'
    )
    parts.append(
        f'<text x="12" y="22" fill="#dce6f2" font-family="monospace" font-size="12">'
        f'{title}</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_herd_svg(seed: int = 42, hours: float = 24.0) -> str:
    """Deterministic 24 h herd trace SVG (package H4): path, water/pasture markers, action colors."""
    import math

    size = 640
    cx = cy = size * 0.5
    scale = 2.4
    water = (65.0, 45.0)
    pasture = (-55.0, -35.0)
    act_colors = {
        "rest": "#8899aa",
        "graze": "#66cc66",
        "drink": "#44aaff",
        "walk": "#ffcc55",
        "sleep": "#7766bb",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}">',
        '<rect width="100%" height="100%" fill="#10161d"/>',
        f'<circle cx="{cx + water[0]*scale:.2f}" cy="{cy - water[1]*scale:.2f}" r="14" '
        f'fill="rgba(68,170,255,0.28)" stroke="#44aaff" stroke-width="2"/>',
        f'<circle cx="{cx + pasture[0]*scale:.2f}" cy="{cy - pasture[1]*scale:.2f}" r="18" '
        f'fill="rgba(102,204,102,0.25)" stroke="#66cc66" stroke-width="2"/>',
    ]

    steps = int(hours * 4)
    phase = (seed % 360) * (math.pi / 180.0)
    prev = None
    for i in range(steps + 1):
        h = (i / steps) * hours
        day_frac = (h % 24.0) / 24.0
        if day_frac < 0.22 or day_frac > 0.80:
            act = "sleep"
            tx, tz = pasture[0] * 0.6, pasture[1] * 0.6
        elif 0.35 <= day_frac <= 0.42 or 0.65 <= day_frac <= 0.72:
            act = "drink"
            tx, tz = water
        elif 0.24 <= day_frac < 0.35 or 0.45 <= day_frac < 0.65:
            act = "graze"
            tx, tz = pasture
        else:
            act = "walk"
            tx = math.sin(phase + h * 0.35) * 40.0
            tz = math.cos(phase + h * 0.27) * 40.0
        if prev is None:
            px, pz = tx, tz
        else:
            px = prev[0] + (tx - prev[0]) * 0.22
            pz = prev[1] + (tz - prev[1]) * 0.22
            parts.append(
                f'<line x1="{cx + prev[0]*scale:.2f}" y1="{cy - prev[1]*scale:.2f}" '
                f'x2="{cx + px*scale:.2f}" y2="{cy - pz*scale:.2f}" '
                f'stroke="{act_colors[act]}" stroke-width="2.2"/>'
            )
        prev = (px, pz)

    parts.append(
        f'<text x="12" y="22" fill="#dce6f2" font-family="monospace" font-size="12">'
        f'mode=herd seed={seed} hours={hours:.0f} (sleep/walk/graze/drink)</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["insects", "herd"], default="insects")
    ap.add_argument("--species", default="butterfly.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument(
        "--out",
        default=str(Path(tempfile.gettempdir()) / "rt_fauna_test" / "trace.svg"),
    )
    args = ap.parse_args()

    if args.mode == "herd":
        svg = build_herd_svg(args.seed, args.hours)
    else:
        exe = ensure_dumper()
        res = subprocess.run(
            [str(exe), str(ASSETS_DIR), args.species, str(args.seed), str(args.duration)],
            capture_output=True,
            text=True,
            check=True,
        )
        svg = build_svg(res.stdout.splitlines())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8", newline="\n")
    print(f"WROTE {out_path} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
