import copy
from pathlib import Path
import socket
import struct
import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

import schema
from multisensor import (
    Capabilities,
    CardFrame,
    FusionConfig,
    FusionPipeline,
    LocalPlayerRelay,
    PerceptionClient,
    PerceptionServer,
    POSE_MAGIC,
    PROTOCOL_VERSION,
    StreamConfig,
    SyntheticRigProducer,
    decode_card_frame,
    decode_pose_datagram,
    default_kiosk_rig,
    encode_card_frame,
    encode_pose_datagram,
)


def _wait_until(predicate, timeout_s: float = 2.0, poll_s: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return bool(predicate())


def _make_sample_pose(frame_index: int = 0) -> dict:
    rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
    producer = SyntheticRigProducer(rig, child_count=2)
    pipeline = FusionPipeline(rig, FusionConfig(enable_smoothing=False))
    _, observations = producer.step(frame_index)
    pose = pipeline.fuse(observations)
    schema.validate_pose(pose)
    return pose


def _make_sparse_card(seq: int, with_depth: bool = False) -> CardFrame:
    rgba = np.zeros((240, 320, 4), dtype=np.uint8)
    rgba[60:180, 110:210] = np.array([40, 180, 220, 255], dtype=np.uint8)
    rgba[80:160, 130:190] = np.array([210, 90, 60, 255], dtype=np.uint8)

    depth_m = None
    if with_depth:
        depth_m = np.zeros((240, 320), dtype=np.float32)
        depth_m[60:180, 110:210] = np.float32(2.25)
        depth_m[80:160, 130:190] = np.float32(1.875)

    return CardFrame(
        seq=seq,
        anchor_x=0.25,
        anchor_z=-1.5,
        card_height=1.25,
        rgba=rgba,
        depth_m=depth_m,
    )


class Phase3TransportTests(unittest.TestCase):
    def test_pose_datagram_roundtrip_and_validation(self):
        pose = _make_sample_pose(frame_index=3)
        seq = 42
        datagram = encode_pose_datagram(pose, seq)
        decoded_seq, decoded_pose = decode_pose_datagram(datagram)

        self.assertEqual(decoded_seq, seq)
        self.assertEqual(decoded_pose, pose)
        schema.validate_pose(decoded_pose)

        # Corrupted magic
        bad_magic = b"BAD!" + datagram[4:]
        with self.assertRaises(ValueError):
            decode_pose_datagram(bad_magic)

        # Corrupted protocol version
        bad_version = datagram[:4] + struct.pack("<B", PROTOCOL_VERSION + 1) + datagram[5:]
        with self.assertRaises(ValueError):
            decode_pose_datagram(bad_version)

        # Invalid pose payload inside valid header
        header = struct.pack("<4sB3xQ", POSE_MAGIC, PROTOCOL_VERSION, seq)
        with self.assertRaises(ValueError):
            decode_pose_datagram(header + b'{"t": 0.0}')

        # Corrupt JSON bytes
        with self.assertRaises(ValueError):
            decode_pose_datagram(header + b"{not-json")

        # Encoding an invalid pose payload must also raise ValueError
        invalid_pose = copy.deepcopy(pose)
        del invalid_pose["persons"]
        with self.assertRaises(ValueError):
            encode_pose_datagram(invalid_pose, seq)

    def test_card_frame_roundtrip_rgba_and_depth(self):
        card_rgba = _make_sparse_card(seq=7, with_depth=False)
        encoded_rgba = encode_card_frame(card_rgba, compress_level=1)
        self.assertLess(len(encoded_rgba), 0.25 * card_rgba.rgba.nbytes)

        decoded_rgba = decode_card_frame(encoded_rgba)
        self.assertEqual(decoded_rgba.seq, card_rgba.seq)
        self.assertEqual(decoded_rgba.anchor_x, card_rgba.anchor_x)
        self.assertEqual(decoded_rgba.anchor_z, card_rgba.anchor_z)
        self.assertEqual(decoded_rgba.card_height, card_rgba.card_height)
        self.assertTrue(np.array_equal(decoded_rgba.rgba, card_rgba.rgba))
        self.assertIsNone(decoded_rgba.depth_m)

        card_depth = _make_sparse_card(seq=8, with_depth=True)
        encoded_depth = encode_card_frame(card_depth, compress_level=1)
        decoded_depth = decode_card_frame(encoded_depth)
        self.assertEqual(decoded_depth.seq, card_depth.seq)
        self.assertEqual(decoded_depth.anchor_x, card_depth.anchor_x)
        self.assertEqual(decoded_depth.anchor_z, card_depth.anchor_z)
        self.assertEqual(decoded_depth.card_height, card_depth.card_height)
        self.assertTrue(np.array_equal(decoded_depth.rgba, card_depth.rgba))
        self.assertIsNotNone(decoded_depth.depth_m)
        assert decoded_depth.depth_m is not None
        assert card_depth.depth_m is not None
        self.assertEqual(decoded_depth.depth_m.dtype, np.float32)
        self.assertTrue(np.array_equal(decoded_depth.depth_m, card_depth.depth_m))
        self.assertEqual(decoded_depth.depth_m.tobytes(), card_depth.depth_m.tobytes())

    def test_server_client_loopback_handshake_and_pose_stream(self):
        rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
        expected_caps = Capabilities.from_rig(rig, supports_card=True)
        producer = SyntheticRigProducer(rig, child_count=3)
        pipeline = FusionPipeline(rig, FusionConfig(enable_smoothing=False))

        with PerceptionServer(rig, host="127.0.0.1", control_port=0, card_port=0) as server:
            with PerceptionClient(
                server_host="127.0.0.1",
                control_port=server.control_port,
                initial_streams=StreamConfig(want_skeleton=True, want_card=False),
            ) as client:
                caps = client.capabilities()
                self.assertIsNotNone(caps)
                assert caps is not None
                self.assertEqual(caps.camera_count, expected_caps.camera_count)
                self.assertEqual(caps.kinds, expected_caps.kinds)
                self.assertEqual(caps.has_depth, expected_caps.has_depth)
                self.assertEqual(caps.supports_card, expected_caps.supports_card)
                self.assertEqual(caps.hero_camera_id, expected_caps.hero_camera_id)
                self.assertEqual(caps.room_bounds, expected_caps.room_bounds)

                final_pose = None
                for frame_idx in range(20):
                    _, observations = producer.step(frame_idx)
                    pose = pipeline.fuse(observations)
                    schema.validate_pose(pose)
                    self.assertTrue(server.publish_pose(pose))
                    final_pose = pose
                    time.sleep(0.002)

                self.assertTrue(
                    _wait_until(lambda: client.stats()["poses_received"] == 20, timeout_s=2.0)
                )
                latest = client.latest_pose()
                self.assertIsNotNone(latest)
                assert latest is not None and final_pose is not None
                self.assertEqual(latest["t"], final_pose["t"])
                self.assertEqual(
                    [p["id"] for p in latest["persons"]],
                    [p["id"] for p in final_pose["persons"]],
                )

    def test_udp_stale_out_of_order_packets_dropped(self):
        rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
        base_pose = _make_sample_pose(frame_index=0)
        pose_by_seq = {}
        for seq in (8, 9, 10, 11):
            pkt = copy.deepcopy(base_pose)
            pkt["t"] = float(seq)
            schema.validate_pose(pkt)
            pose_by_seq[seq] = pkt

        received_ts: list[float] = []
        cb_lock = threading.Lock()

        def on_pose(pose: dict) -> None:
            with cb_lock:
                received_ts.append(float(pose["t"]))

        with PerceptionServer(rig, host="127.0.0.1", control_port=0, card_port=0) as server:
            with PerceptionClient(
                server_host="127.0.0.1",
                control_port=server.control_port,
                initial_streams=StreamConfig(want_skeleton=True, want_card=False),
                on_pose=on_pose,
            ) as client:
                raw_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    for seq in (10, 8, 9, 11, 10):
                        raw_sock.sendto(
                            encode_pose_datagram(pose_by_seq[seq], seq),
                            ("127.0.0.1", client.udp_port),
                        )
                        time.sleep(0.005)
                finally:
                    raw_sock.close()

                self.assertTrue(
                    _wait_until(
                        lambda: (
                            client.stats()["poses_received"] + client.stats()["poses_dropped_stale"]
                            >= 5
                        ),
                        timeout_s=2.0,
                    )
                )
                stats = client.stats()
                self.assertGreaterEqual(stats["poses_dropped_stale"], 3)
                self.assertEqual(stats["last_pose_seq"], 11)
                latest = client.latest_pose()
                self.assertIsNotNone(latest)
                assert latest is not None
                self.assertEqual(latest["t"], 11.0)
                with cb_lock:
                    self.assertEqual(received_ts, [10.0, 11.0])

    def test_want_card_toggle_zero_bandwidth_when_disabled(self):
        rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
        card_rgba = _make_sparse_card(seq=1, with_depth=False)
        card_rgbd = _make_sparse_card(seq=2, with_depth=True)

        with PerceptionServer(rig, host="127.0.0.1", control_port=0, card_port=0) as server:
            with PerceptionClient(
                server_host="127.0.0.1",
                control_port=server.control_port,
                initial_streams=StreamConfig(want_skeleton=True, want_card=False),
            ) as client:
                self.assertFalse(server.publish_card(card_rgba))
                self.assertEqual(server.stats()["card_bytes_sent"], 0)

                client.set_streams(StreamConfig(want_skeleton=True, want_card=True))
                self.assertTrue(
                    _wait_until(lambda: server.stats()["has_card_conn"], timeout_s=1.0)
                )

                self.assertTrue(server.publish_card(card_rgba))
                self.assertTrue(
                    _wait_until(lambda: client.stats()["cards_received"] == 1, timeout_s=2.0)
                )
                recv_rgba = client.latest_card()
                self.assertIsNotNone(recv_rgba)
                assert recv_rgba is not None
                self.assertTrue(np.array_equal(recv_rgba.rgba, card_rgba.rgba))
                self.assertIsNone(recv_rgba.depth_m)

                self.assertTrue(server.publish_card(card_rgbd))
                self.assertTrue(
                    _wait_until(lambda: client.stats()["cards_received"] == 2, timeout_s=2.0)
                )
                recv_rgbd = client.latest_card()
                self.assertIsNotNone(recv_rgbd)
                assert recv_rgbd is not None
                self.assertTrue(np.array_equal(recv_rgbd.rgba, card_rgbd.rgba))
                self.assertIsNotNone(recv_rgbd.depth_m)
                assert recv_rgbd.depth_m is not None
                assert card_rgbd.depth_m is not None
                self.assertTrue(np.array_equal(recv_rgbd.depth_m, card_rgbd.depth_m))

                bytes_before_disable = server.stats()["card_bytes_sent"]
                self.assertGreater(bytes_before_disable, 0)

                client.set_streams(StreamConfig(want_skeleton=True, want_card=False))
                self.assertTrue(
                    _wait_until(lambda: not server.stats()["want_card"], timeout_s=1.0)
                )
                self.assertFalse(server.publish_card(card_rgba))
                self.assertEqual(server.stats()["card_bytes_sent"], bytes_before_disable)
                self.assertEqual(client.stats()["cards_received"], 2)

    def test_local_player_relay_with_mock_sinks(self):
        preloaded = {
            mod_name
            for mod_name in ("cv2", "mediapipe", "video_card", "tools.perception_bridge.video_card")
            if mod_name in sys.modules
        }
        rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
        pose = _make_sample_pose(frame_index=1)
        card = _make_sparse_card(seq=5, with_depth=True)

        relayed_poses: list[dict] = []
        relayed_cards: list[CardFrame] = []
        sink_lock = threading.Lock()

        def pose_sink(pkt: dict) -> None:
            with sink_lock:
                relayed_poses.append(pkt)

        def card_sink(frame: CardFrame) -> None:
            with sink_lock:
                relayed_cards.append(frame)

        with PerceptionServer(rig, host="127.0.0.1", control_port=0, card_port=0) as server:
            with PerceptionClient(
                server_host="127.0.0.1",
                control_port=server.control_port,
                initial_streams=StreamConfig(want_skeleton=True, want_card=True),
            ) as client:
                self.assertTrue(
                    _wait_until(lambda: server.stats()["has_card_conn"], timeout_s=1.0)
                )

                with mock.patch(
                    "transport.connect",
                    side_effect=AssertionError("transport.connect must not be called"),
                ):
                    with LocalPlayerRelay(
                        client,
                        pose_sink=pose_sink,
                        card_sink=card_sink,
                    ) as relay:
                        self.assertIsNone(relay._owned_pipe)
                        self.assertIsNone(relay._owned_publisher)
                        self.assertTrue(server.publish_pose(pose))
                        self.assertTrue(server.publish_card(card))

                        self.assertTrue(
                            _wait_until(
                                lambda: (
                                    relay.stats()["poses_relayed"] == 1
                                    and relay.stats()["cards_relayed"] == 1
                                ),
                                timeout_s=2.0,
                            )
                        )
                        self.assertEqual(relay.stats()["errors"], 0)

                with sink_lock:
                    self.assertEqual(len(relayed_poses), 1)
                    self.assertEqual(relayed_poses[0]["t"], pose["t"])
                    self.assertEqual(len(relayed_cards), 1)
                    self.assertTrue(np.array_equal(relayed_cards[0].rgba, card.rgba))
                    self.assertIsNotNone(relayed_cards[0].depth_m)
                    assert relayed_cards[0].depth_m is not None
                    assert card.depth_m is not None
                    self.assertTrue(np.array_equal(relayed_cards[0].depth_m, card.depth_m))

        for mod_name in ("cv2", "mediapipe", "video_card", "tools.perception_bridge.video_card"):
            if mod_name not in preloaded:
                self.assertNotIn(mod_name, sys.modules)


if __name__ == "__main__":
    unittest.main()
