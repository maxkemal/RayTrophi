import json
from pathlib import Path
import sys
import unittest
import urllib.request

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from multisensor import (
    PerceptionClient,
    PerceptionServer,
    PerceptionWebUI,
    default_kiosk_rig,
    is_private_or_loopback_host,
    require_private_host,
)
from multisensor.privacy import PRIVACY_POLICY


class PaketBPrivacyAndOperatorUiTests(unittest.TestCase):
    def test_privacy_host_validation_allows_lan_rejects_internet(self):
        allowed_hosts = [
            "localhost",
            "127.0.0.1",
            "10.0.0.5",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.1.50",
            "169.254.10.20",
            "::1",
            "[::1]",
            "fe80::1",
            "fd00::1",
        ]
        for host in allowed_hosts:
            with self.subTest(allowed=host):
                self.assertTrue(is_private_or_loopback_host(host, allow_bind_all=False))
                self.assertEqual(require_private_host(host, allow_bind_all=False), host)

        for bind_all_host in ("0.0.0.0", "::"):
            with self.subTest(bind_all=bind_all_host):
                self.assertTrue(is_private_or_loopback_host(bind_all_host, allow_bind_all=True))
                self.assertEqual(
                    require_private_host(bind_all_host, allow_bind_all=True),
                    bind_all_host,
                )
                self.assertFalse(is_private_or_loopback_host(bind_all_host, allow_bind_all=False))
                with self.assertRaises(ValueError):
                    require_private_host(bind_all_host, allow_bind_all=False)

        rejected_hosts = [
            "",
            "8.8.8.8",
            "1.1.1.1",
            "172.15.255.255",
            "172.32.0.1",
            "192.169.0.1",
            "100.64.0.1",
            "224.0.0.1",
            "example.com",
            "myserver.local.internet",
        ]
        for host in rejected_hosts:
            with self.subTest(rejected=host):
                self.assertFalse(is_private_or_loopback_host(host, allow_bind_all=False))
                self.assertFalse(is_private_or_loopback_host(host, allow_bind_all=True))
                with self.assertRaises(ValueError):
                    require_private_host(host, allow_bind_all=False)
                with self.assertRaises(ValueError):
                    require_private_host(host, allow_bind_all=True)

    def test_client_server_and_web_ui_privacy_enforcement(self):
        rig = default_kiosk_rig(1)

        with self.assertRaises(ValueError):
            PerceptionClient("8.8.8.8", 9700)
        with self.assertRaises(ValueError):
            PerceptionClient("0.0.0.0", 9700)
        with self.assertRaises(ValueError):
            PerceptionClient("example.com", 9700)

        with self.assertRaises(ValueError):
            PerceptionServer(rig, host="8.8.8.8")

        with self.assertRaises(ValueError):
            PerceptionWebUI(rig, host="8.8.8.8")

        dummy_jpeg = b"\xff\xd8\xff\xe0dummy-preview\xff\xd9"

        def _get_preview(camera_id: str) -> bytes | None:
            if camera_id == "cam_front":
                return dummy_jpeg
            return None

        with PerceptionWebUI(
            rig,
            host="127.0.0.1",
            port=0,
            get_preview_jpeg=_get_preview,
        ) as ui:
            base_url = ui.url.rstrip("/")

            with urllib.request.urlopen(f"{base_url}/api/status", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                cache_control = resp.headers.get("Cache-Control", "")
                self.assertIn("no-store", cache_control.lower())
                status_json = json.loads(resp.read().decode("utf-8"))

            expected_privacy = {
                "local_lan_only": True,
                "recording_disabled": True,
                "disk_image_writes_disabled": True,
            }
            self.assertEqual(PRIVACY_POLICY, expected_privacy)
            self.assertEqual(status_json.get("privacy"), expected_privacy)

            with urllib.request.urlopen(f"{base_url}/api/preview/cam_front.jpg", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                cache_control = resp.headers.get("Cache-Control", "")
                pragma = resp.headers.get("Pragma", "")
                self.assertIn("no-store", cache_control.lower())
                self.assertEqual(pragma.lower(), "no-cache")
                self.assertEqual(resp.read(), dummy_jpeg)

            with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Yalnız Yerel Ağ (LAN)", html)
                self.assertIn("Local LAN Only", html)

    def test_cpp_privacy_and_operator_multisensor_ui_contracts(self):
        files = {
            "perception_state": _REPO_ROOT / "RayTrophiStudio" / "source" / "src" / "Input" / "PerceptionState.cpp",
            "multisensor_ui": _REPO_ROOT / "RayTrophiStudio" / "source" / "src" / "UI" / "PlayerOperatorMultisensorUI.cpp",
            "camera_ui": _REPO_ROOT / "RayTrophiStudio" / "source" / "src" / "UI" / "PlayerOperatorCameraUI.cpp",
            "operator_ui": _REPO_ROOT / "RayTrophiStudio" / "source" / "src" / "UI" / "PlayerOperatorUI.cpp",
            "widgets_h": _REPO_ROOT / "RayTrophiStudio" / "source" / "src" / "UI" / "PlayerOperatorWidgets.h",
            "player_vcxproj": _REPO_ROOT / "RayTrophiStudio" / "RayTrophiPlayer.vcxproj",
            "studio_vcxproj": _REPO_ROOT / "RayTrophiStudio" / "RayTrophiStudio.vcxproj",
        }
        contents = {}
        for key, path in files.items():
            self.assertTrue(path.is_file(), f"Missing expected file: {path}")
            contents[key] = path.read_text(encoding="utf-8")

        perception_state = contents["perception_state"]
        self.assertIn("bool isPrivateOrLoopbackHost(", perception_state)
        self.assertIn("!isPrivateOrLoopbackHost(next.remote_host)", perception_state)
        self.assertIn('{"privacy", {{"local_lan_only", true}, {"recording_disabled", true}}}', perception_state)

        multisensor_ui = contents["multisensor_ui"]
        self.assertIn("void drawMultisensorCameraPanel()", multisensor_ui)
        self.assertIn("rtapi::getPerceptionStatus", multisensor_ui)
        self.assertIn("rtapi::setPerceptionStreams", multisensor_ui)
        self.assertIn("player.multisensor_privacy_notice", multisensor_ui)
        self.assertIn("Local LAN Only", multisensor_ui)
        self.assertIn('ui.page = "players"', multisensor_ui)
        self.assertNotIn("Paint/", multisensor_ui)
        self.assertNotIn("balloon", multisensor_ui.lower())
        self.assertNotIn("boyama", multisensor_ui.lower())

        en_catalog = json.loads((_REPO_ROOT / "RayTrophiStudio" / "assets" / "i18n" / "en.json").read_text(encoding="utf-8"))
        tr_catalog = json.loads((_REPO_ROOT / "RayTrophiStudio" / "assets" / "i18n" / "tr.json").read_text(encoding="utf-8"))
        required_i18n = (
            "player.camera_source_single",
            "player.camera_source_multisensor",
            "player.multisensor_privacy_heading",
            "player.multisensor_privacy_notice",
            "player.multisensor_topology",
            "player.topology_local",
            "player.topology_remote",
            "player.multisensor_remote_host",
            "player.multisensor_local_host_info",
            "player.multisensor_representation",
            "player.rep_proxy_only",
            "player.rep_card",
            "player.rep_avatar",
            "player.rep_hybrid",
            "player.multisensor_avatar_hint_ready",
            "player.multisensor_avatar_hint_empty",
            "player.multisensor_open_avatars",
            "player.multisensor_streams",
            "player.multisensor_want_skeleton",
            "player.multisensor_want_card",
            "player.multisensor_card_max_side",
            "player.multisensor_card_fps",
            "player.multisensor_apply",
            "player.multisensor_refresh",
            "player.multisensor_applied",
            "player.multisensor_live_status",
            "player.multisensor_connected",
            "player.connected",
            "player.disconnected",
            "player.multisensor_stream_mode",
            "player.multisensor_camera_count",
            "player.multisensor_kinds",
            "player.multisensor_has_depth",
            "player.multisensor_supports_card",
            "player.yes",
            "player.no",
            "player.multisensor_hero_camera",
            "player.multisensor_skeleton_fps",
            "player.multisensor_card_fps_actual",
            "player.multisensor_calibration_web_hint",
        )
        for k in required_i18n:
            self.assertIn(k, en_catalog, f"Missing {k} in en.json")
            self.assertIn(k, tr_catalog, f"Missing {k} in tr.json")

        camera_ui = contents["camera_ui"]
        self.assertIn("ui.camera_source_mode", camera_ui)
        self.assertIn("drawMultisensorCameraPanel()", camera_ui)

        self.assertIn("camera_source_mode", contents["widgets_h"])
        self.assertIn("void drawMultisensorCameraPanel();", contents["widgets_h"])
        self.assertIn("Input::perceptionState().statusJson()", contents["operator_ui"])

        expected_clcompile = r"source\src\UI\PlayerOperatorMultisensorUI.cpp"
        self.assertIn(expected_clcompile, contents["player_vcxproj"])
        self.assertIn(expected_clcompile, contents["studio_vcxproj"])


if __name__ == "__main__":
    unittest.main()
