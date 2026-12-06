"""Create Hero cutouts only for detections that contributed to a fused track."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .backends import _compute_card_anchor_and_height, extract_hero_card
from .fusion import FusionPipeline
from .protocol import CardFrame
from .sensor_adapter import CameraObservation, SensorFrame


_DEMO_COLORS = (
    (56, 189, 248, 255), (251, 146, 60, 255),
    (74, 222, 128, 255), (232, 121, 249, 255),
)


def synthetic_card(person: dict[str, Any], seq: int) -> CardFrame:
    x, z, height = _compute_card_anchor_and_height(person)
    rgba = np.zeros((64, 32, 4), dtype=np.uint8)
    color = _DEMO_COLORS[person["id"] % len(_DEMO_COLORS)]
    rgba[3:15, 11:21] = (224, 242, 254, 255)
    rgba[15:39, 8:24] = color
    rgba[18:29, 3:29] = color
    rgba[39:63, 8:14] = color
    rgba[39:63, 18:24] = color
    return CardFrame(seq=seq, anchor_x=x, anchor_z=z, card_height=height, rgba=rgba)


def tracked_cards(
    pipeline: FusionPipeline,
    pose: dict[str, Any],
    observation: CameraObservation | None,
    make_card: Callable[[dict[str, Any], int], CardFrame | None],
    *,
    first_only: bool = False,
) -> list[tuple[int, CardFrame]]:
    if observation is None:
        return []
    local_by_track = {}
    for detected in observation.persons:
        track_id = pipeline.source_track(observation, detected.local_id)
        if track_id is not None:
            local_by_track[track_id] = detected.local_id
    cards = []
    for person in pose["persons"]:
        track_id = person["id"]
        if track_id not in local_by_track:
            continue
        card = make_card(person, local_by_track[track_id])
        if card is not None:
            cards.append((track_id, card))
            if first_only:
                break
    return cards


@dataclass(frozen=True)
class HeroSample:
    frame: SensorFrame
    observation: CameraObservation
    masks: Sequence[np.ndarray | None]

    def cards(
        self, pipeline: FusionPipeline, pose: dict[str, Any], seq: int, max_side: int,
        *, first_only: bool, include_depth: bool,
    ) -> list[tuple[int, CardFrame]]:
        def extract(person: dict[str, Any], local_id: int) -> CardFrame | None:
            if not 0 <= local_id < len(self.masks):
                return None
            mask = self.masks[local_id]
            if mask is None:
                return None
            return extract_hero_card(
                self.frame, person, mask, seq, max_side, include_depth=include_depth,
            )

        return tracked_cards(pipeline, pose, self.observation, extract, first_only=first_only)
