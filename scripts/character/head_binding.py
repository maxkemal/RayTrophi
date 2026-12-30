"""ÖNB-1B: authored skull ownership before lip/eye/ear detail weights.

Head/neck ownership follows cage topology, not a nearest-centerline query.
No position changes and no generic reassignment of muscle or facial parts.
"""
import math


def ring_weights(original, row_from_skull, column, body):
    """Head sections are rigid. Only the last neck ring and first two
    ventral head arcs (gırtlak) transition; facial detail comes afterwards.
    """
    band = body.get("head_band")
    if band is None or row_from_skull < -1:
        return original
    if not isinstance(band, dict) or not isinstance(band.get("enabled", True), bool):
        raise ValueError("invalid_body_definition: head_band enabled")
    if not band.get("enabled", True):
        return original
    collar = band.get("neck_collar_head_share")
    release = band.get("throat_release", 1.0)
    if not all(isinstance(v, (int,float)) and math.isfinite(v) and 0 <= v <= 1
               for v in (collar, release)):
        raise ValueError("invalid_body_definition: head_band")
    # The lower four half-ring columns are the neck/throat surface. Avoid
    # swallowing that compliant tissue into the hard jaw as the head nods.
    u = min(max((column - 4) / 4, 0.), 1.)
    throat = release * u*u*(3-2*u)
    share = collar * (1-throat) if row_from_skull == -1 else (
        1-throat if row_from_skull <= 1 else 1.)
    if share >= 1:
        return {"head": 1.0}
    if share <= 0:
        return original
    out = {k: v * (1-share) for k,v in original.items()}
    out["head"] = out.get("head", 0.) + share
    return {k:v for k,v in out.items() if v > 1e-6}
