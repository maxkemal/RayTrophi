from pathlib import Path
import unittest

_BRIDGE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]


class PaketCPackagingTests(unittest.TestCase):
    def test_launchers_exist_and_linux_script_uses_lf(self):
        launchers_dir = _BRIDGE_DIR / "launchers"
        expected_files = (
            "Test_Kamerasiz_Yerel.bat",
            "Baslat_Algi_Sunucusu_Windows.bat",
            "Baslat_Player_Kopru_Windows.bat",
            "start_perception_node_linux.sh",
            "requirements_linux_node.txt",
        )
        for filename in expected_files:
            with self.subTest(launcher=filename):
                self.assertTrue((launchers_dir / filename).is_file(), f"Missing launcher file: {filename}")

        linux_script_bytes = (launchers_dir / "start_perception_node_linux.sh").read_bytes()
        self.assertNotIn(b"\r", linux_script_bytes, "start_perception_node_linux.sh must use strict LF line endings")

        local_bat = (launchers_dir / "Test_Kamerasiz_Yerel.bat").read_text(encoding="utf-8")
        for token in ("--synthetic", "127.0.0.1", "9710", "relay"):
            with self.subTest(token=token):
                self.assertIn(token, local_bat)

    def test_package_runtime_includes_multisensor_and_launchers(self):
        package_runtime_path = _BRIDGE_DIR / "package_runtime.py"
        self.assertTrue(package_runtime_path.is_file())
        content = package_runtime_path.read_text(encoding="utf-8")

        self.assertIn('"fake_children.py"', content)
        self.assertIn('"multisensor"', content)
        self.assertIn('"launchers"', content)
        self.assertIn("import mediapipe,cv2,numpy,multisensor,", content)
        self.assertIn("portable bridge imports PASS", content)

    def test_field_guide_covers_local_test_scenarios_and_privacy(self):
        guide_path = _REPO_ROOT / "docs" / "dev" / "PERCEPTION_FIELD_GUIDE.md"
        self.assertTrue(guide_path.is_file())
        guide = guide_path.read_text(encoding="utf-8")

        for term in (
            "RayTrophi_Kontrol_Paneli.vbs",
            "9700/TCP",
            "9710/TCP",
            "Kamera PC'si",
            "Player PC'si",
            "Aynı PC",
            "Kamerasız Test (4 Çocuk)",
            "RGB",
            "RGB-D",
            "room_rig.v1.json",
            "dist\\RayTrophiPlayer.zip",
            "PERCEPTION_ARCHITECTURE.md",
            "PLAYER_PACKAGING.md",
        ):
            with self.subTest(term=term):
                self.assertIn(term, guide)

        self.assertIn("özel yerel ağ", guide.lower())


if __name__ == "__main__":
    unittest.main()
