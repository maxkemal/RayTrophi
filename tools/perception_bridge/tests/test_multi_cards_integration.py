"""End-to-end synthetic acceptance test for native multi-person card batches."""
from __future__ import annotations

from pathlib import Path
import mmap
import os
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from multisensor.fusion import FusionPipeline
from multisensor.node_manager import PerceptionNodeManager
from multisensor.net_transport import PerceptionClient
from multisensor.protocol import CardBatch
from multisensor.sensor_adapter import SensorFrame, StreamConfig
from multisensor.synthetic import SyntheticRigProducer, default_kiosk_rig
from multisensor.tracked_cards import HeroSample
import multi_card_publisher
import video_card


class MultiCardsIntegrationTests(unittest.TestCase):
    """Exercise the manager, negotiated transport, and fused tracking IDs together."""

    def test_missing_mask_does_not_shift_other_person_cutouts(self):
        rig = default_kiosk_rig(camera_count=2)
        pipeline = FusionPipeline(rig)
        _, observations = SyntheticRigProducer(rig, child_count=4).step(0)
        hero = next(obs for obs in observations if obs.camera_id == rig.hero_camera_id)
        hero.persons.reverse()
        pose = pipeline.fuse(observations)
        self.assertEqual(len(hero.persons), 4)
        missing_id = hero.persons[1].local_id
        rgb = np.zeros((8, 16, 3), dtype=np.uint8)
        masks = [None] * (max(person.local_id for person in hero.persons) + 1)
        expected = {}
        for stripe, person in enumerate(hero.persons):
            track_id = pipeline.source_track(hero, person.local_id)
            self.assertIsNotNone(track_id)
            if person.local_id == missing_id:
                continue
            color = (30 + stripe * 30, 100, 240)
            rgb[:, stripe * 4:(stripe + 1) * 4] = color
            mask = np.zeros(rgb.shape[:2], dtype=np.float32)
            mask[:, stripe * 4:(stripe + 1) * 4] = 1
            masks[person.local_id] = mask
            expected[track_id] = color
        entry = rig.camera(hero.camera_id)
        frame = SensorFrame(
            hero.camera_id, hero.timestamp_ns, hero.frame_index, entry.intrinsics,
            entry.extrinsics_room, rgb=rgb,
        )
        cards = HeroSample(frame, hero, masks).cards(
            pipeline, pose, 1, 640, first_only=False, include_depth=False,
        )
        self.assertEqual(len(cards), 3)
        self.assertEqual({track: tuple(card.rgba[0, 0, :3]) for track, card in cards}, expected)
        _, observations = SyntheticRigProducer(rig, child_count=4).step(1)
        new_pose = pipeline.fuse(observations)
        self.assertEqual(HeroSample(frame, hero, masks).cards(
            pipeline, new_pose, 2, 640, first_only=False, include_depth=False,
        ), [])

    def test_synthetic_four_children_publish_one_four_card_frame(self):
        manager = PerceptionNodeManager()
        self.addCleanup(manager.shutdown)

        started = manager.start_server(
            {
                "mode": "synthetic",
                "cameras": 2,
                "children": 4,
                "host": "127.0.0.1",
                "control_port": 0,
                "card_port": 0,
                "fps": 30,
            }
        )
        poses: list[dict] = []
        batches: list[CardBatch] = []
        lock = threading.Lock()

        def on_pose(pose: dict) -> None:
            with lock:
                poses.append(pose)

        def on_card_batch(batch: CardBatch) -> None:
            with lock:
                batches.append(batch)

        client = PerceptionClient(
            server_host="127.0.0.1",
            control_port=started["control_port"],
            initial_streams=StreamConfig(want_skeleton=True, want_card=True),
            on_pose=on_pose,
            want_card_batches=True,
            on_card_batch=on_card_batch,
        )
        self.addCleanup(client.close)
        client.connect()
        self.assertTrue(client.card_batches_enabled())

        deadline = time.monotonic() + 5.0
        selected: tuple[set[int], set[int]] | None = None
        while time.monotonic() < deadline:
            with lock:
                latest_pose_ids = {
                    int(person["id"])
                    for person in poses[-1]["persons"]
                } if poses else set()
                for batch in batches:
                    card_ids = {int(track_id) for track_id, _card in batch.cards}
                    if len(card_ids) == 4 and card_ids == latest_pose_ids:
                        selected = (card_ids, latest_pose_ids)
                        break
            if selected is not None:
                break
            time.sleep(0.02)

        self.assertIsNotNone(selected, "did not receive a four-card batch matching fused pose IDs")
        assert selected is not None
        card_ids, pose_ids = selected
        self.assertEqual(len(card_ids), 4)
        self.assertEqual(card_ids, pose_ids)
        self.assertTrue(all(len(batch.cards) == 4 for batch in batches if batch.cards))
        with lock:
            matching = next(batch for batch in batches if {key for key, _ in batch.cards} == card_ids)
        colors = {tuple(card.rgba[22, 10]) for _key, card in matching.cards}
        anchors = {(card.anchor_x, card.anchor_z) for _key, card in matching.cards}
        self.assertEqual(len(colors), 4)
        self.assertEqual(len(anchors), 4)

    @unittest.skipUnless(os.name == "nt", "requires Windows named mappings")
    def test_synthetic_four_cards_reach_the_local_player_mailbox(self):
        manager = PerceptionNodeManager()
        self.addCleanup(manager.shutdown)
        started = manager.start_server(
            {"mode": "synthetic", "cameras": 2, "children": 4, "control_port": 0, "card_port": 0}
        )
        tag = "Local\\RayTrophiVideoCards.Test." + uuid4().hex
        ipc = Mock()
        ipc.call.return_value = {"video_card": False}
        with patch("transport.connect", return_value=ipc), patch.object(
            video_card, "FRAME_MAP", tag + ".legacy",
        ), patch.multiple(
            multi_card_publisher, FRAME_MAP=tag, FRAME_LOCK=tag + ".lock",
            WRITER_LOCK=tag + ".writer",
        ):
            manager.start_relay({
                "control_port": started["control_port"], "want_card": True,
                "representation": "hybrid",
            })
        ipc.call.assert_any_call("player.set_display", video_card=True)
        publisher = manager._relay._owned_publisher
        reader = mmap.mmap(-1, multi_card_publisher.MAPPING_SIZE, tag, access=mmap.ACCESS_READ)
        self.addCleanup(reader.close)
        header = multi_card_publisher.HEADER
        entry = multi_card_publisher.ENTRY
        deadline = time.monotonic() + 5.0
        observed = None
        while time.monotonic() < deadline:
            if publisher.kernel.WaitForSingleObject(publisher.lock, 10) == 0:
                try:
                    serial, _received, count, magic = header.unpack_from(reader)
                    if count == 4:
                        observed = [
                            entry.unpack_from(reader, header.size + index * entry.size)
                            for index in range(count)
                        ]
                        self.assertEqual(magic, multi_card_publisher.MAGIC)
                        self.assertGreater(serial, 0)
                        break
                finally:
                    publisher.kernel.ReleaseMutex(publisher.lock)
            time.sleep(0.02)

        self.assertIsNotNone(observed)
        self.assertEqual(len({item[0] for item in observed}), 4)
        self.assertEqual([item[6] for item in observed], [0, 8192, 16384, 24576])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            methods = [call.args[0] for call in ipc.call.call_args_list]
            if "input.set_body_poses" in methods:
                break
            time.sleep(0.02)
        self.assertIn("input.set_body_poses", methods)
        self.assertLess(methods.index("input.clear_body_poses"), methods.index("input.set_body_poses"))
        manager.stop_relay()
        ipc.call.assert_any_call("player.set_display", video_card=False)
        self.assertEqual(header.unpack_from(reader)[2], 0)


if __name__ == "__main__":
    unittest.main()
