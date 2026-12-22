"""Offline checks for Studio weather bridge, language keys and IPC probe safeguards."""
import json
import re
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rt_studio_atmosphere import STATUS_FIELDS, compare_player, exercise, read_only

ROOT = Path(__file__).resolve().parents[2] / "RayTrophiStudio"
SRC = ROOT / "source/src"


class AtmosphereContracts(unittest.TestCase):
    def test_registrations(self):
        bridge = (SRC / "Atmosphere/StudioAtmosphere.inl").read_text("utf8")
        self.assertIn("tickPlayerAtmosphere(ctx, delta)", bridge)
        self.assertIn("playerAtmosphereCommand(ctx,", bridge)
        self.assertNotIn("writeProject(", bridge)
        self.assertNotIn('"project_save"', bridge)
        for file in ("Api/RtPythonWeatherEffectsBindings.cpp", "Api/RtWeatherEffectsBindings.cpp",
                     "UI/PlayerAtmosphereUI.cpp"):
            self.assertIn("rtapi::studioAtmosphere(", (SRC / file).read_text("utf8"))
        self.assertIn("PlayerConsole::studioAtmospherePanel()", (SRC / "UI/scene_ui_world.cpp")
                      .read_text("utf8"))

    def test_presets(self):
        ui = (SRC / "UI/PlayerAtmosphereUI.cpp").read_text("utf8")
        impl = (SRC / "Core/PlayerAtmosphere.cpp").read_text("utf8")
        names = re.findall(r'\{"(\w+)", "(player\.atm\.preset_\w+)", "([^"]+)"', ui)
        self.assertGreaterEqual(len(names), 9)
        for lang in ("en", "tr"):
            strings = json.loads((ROOT / "assets/i18n" / (lang + ".json")).read_bytes())
            for name, key, text in names:
                self.assertIn(f'name == "{name}"', impl)
                self.assertTrue(strings[key].strip())
                if lang == "en":
                    self.assertEqual(strings[key], text)

    def test_exercise_refuses_open_project(self):
        client = Mock()
        client.call.side_effect = [{"playing": False, "script_driving": False}, "current.rtp"]
        with self.assertRaises(RuntimeError):
            exercise(client)
        self.assertEqual([c.args[0] for c in client.call.call_args_list],
                         ["timeline.transport", "project.path"])

    def test_read_and_compare(self):
        state = dict.fromkeys(STATUS_FIELDS, 0)
        state.update(project="scene.rtp", timeline=[], cycle=False, auto_surface=False,
                     preview=False, preview_seconds=0, surface_field={
                         "active": True, "rate_mm_h": 5, "object_snow_enabled": True})
        studio = Mock()
        studio.call.return_value = state
        read_only(studio)
        studio.call.assert_called_once_with("world.atmosphere", operation="status", config={})
        studio.call.side_effect = lambda method, **kw: {
            "world.atmosphere": state, "project.path": state["project"],
            "timeline.transport": {"playing": False}}[method]
        with patch("rt_ipc.RtIpc") as client:
            player = client.return_value
            player.call.return_value = dict(state, quality="medium")
            self.assertIn("quality", compare_player(studio)["device_overrides"])
            player.call.return_value = dict(state, rain_mm_h=17)
            with self.assertRaises(AssertionError):
                compare_player(studio)
            player.call.return_value = dict(state, project="other.rtp")
            with self.assertRaises(RuntimeError):
                compare_player(studio)


if __name__ == "__main__":
    unittest.main()
