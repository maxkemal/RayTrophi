"""Guard the Player scheduler against re-entering runtimeStatus through viewportStatus."""
from pathlib import Path
import unittest


class PlayerCaptureLoopTests(unittest.TestCase):
    def test_frame_decision_is_host_independent(self):
        src = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/src"
        viewer = (src / "Core/RuntimeSceneViewer.cpp").read_text(encoding="utf8")
        api = (src / "Api/RtApiViewport.cpp").read_text(encoding="utf8")
        decision = viewer.split("bool RuntimeSceneViewer::needsFrame() const {")[1].split("\n}")[0]
        capture = api.split("bool viewportCaptureNeedsFrame() {")[1].split("\n}")[0]
        self.assertIn("rtapi::viewportCaptureNeedsFrame()", decision)
        self.assertIn("lock(g_frame_mutex)", capture)
        self.assertIn("g_capture_enabled && !g_frame_available", capture)
        for call in ("viewportStatus(", "runtimeStatus(", "->status("):
            self.assertNotIn(call, decision + capture)


if __name__ == "__main__":
    unittest.main()
