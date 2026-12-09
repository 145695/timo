import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
from PySide6.QtWidgets import QApplication

from timo.config import ASSETS_DIR, IMAGE_MODEL_PATH, LANDMARKER_PATH, TABULAR_MODEL_PATH
from timo.dashboard import MainWindow
from timo.state import AppState, load_state, save_state
from timo.theme import fmt_time
from timo.vision import VisionWorker

_app = QApplication.instance() or QApplication([])


class TestConfigAndTheme(unittest.TestCase):
    def test_paths_resolve_to_repo_assets_and_models(self):
        self.assertTrue(ASSETS_DIR.is_dir())
        self.assertTrue(LANDMARKER_PATH.is_file())
        self.assertTrue(IMAGE_MODEL_PATH.is_file())
        self.assertTrue(TABULAR_MODEL_PATH.is_file())

    def test_fmt_time(self):
        self.assertEqual(fmt_time(0), "00:00")
        self.assertEqual(fmt_time(-5), "00:00")
        self.assertEqual(fmt_time(65), "01:05")
        self.assertEqual(fmt_time(1500), "25:00")


class TestStatePersistence(unittest.TestCase):
    def test_defensive_load_and_atomic_save(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.json"
            path.write_text(
                json.dumps({
                    "focus_min": -5,
                    "break_min": True,
                    "task": "A" * 100,
                    "todos": [
                        {"id": 5, "text": "Valid", "done": True},
                        {"id": 5, "text": "Duplicate", "done": False},
                        {"id": "bad", "text": "Invalid"},
                    ],
                    "next_id": 2,
                    "harvest_min": -10,
                    "completed": 3,
                    "sound": "invalid",
                }),
                encoding="utf-8",
            )

            loaded = load_state(path)
            self.assertEqual(loaded.focus_min, 25)
            self.assertEqual(loaded.break_min, 5)
            self.assertEqual(len(loaded.task), 60)
            self.assertEqual(loaded.todos, [{"id": 5, "text": "Valid", "done": True}])
            self.assertGreater(loaded.next_id, 5)
            self.assertEqual(loaded.harvest_min, 0)
            self.assertEqual(loaded.completed, 3)
            self.assertTrue(loaded.sound)

            save_state(loaded, path)
            self.assertFalse(path.with_suffix(".tmp").exists())
            reloaded = load_state(path)
            self.assertEqual(reloaded.to_dict(), loaded.to_dict())

    def test_missing_or_corrupt_file_returns_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            self.assertEqual(load_state(missing).to_dict(), AppState().to_dict())

            corrupt = Path(td) / "corrupt.json"
            corrupt.write_text("{not-json", encoding="utf-8")
            self.assertEqual(load_state(corrupt).to_dict(), AppState().to_dict())


class TestVisionLogic(unittest.TestCase):
    def test_hysteresis_dead_zone_preserves_state(self):
        vw = VisionWorker()
        vw.current_state = "FOCUSED"
        self.assertEqual(vw._classify_window(0.5), "FOCUSED")
        self.assertEqual(vw._classify_window(0.45), "FOCUSED")

        vw.current_state = "DISTRACTED"
        self.assertEqual(vw._classify_window(0.5), "DISTRACTED")
        self.assertEqual(vw._classify_window(0.55), "DISTRACTED")
        self.assertEqual(vw._classify_window(0.6), "FOCUSED")
        self.assertEqual(vw._classify_window(0.4), "DISTRACTED")

        vw.current_state = "AWAY"
        self.assertEqual(vw._classify_window(0.55), "FOCUSED")
        self.assertEqual(vw._classify_window(0.45), "DISTRACTED")

    def test_state_debounce_and_away_transitions(self):
        vw = VisionWorker()
        emitted = []
        vw.state_changed.connect(emitted.append)

        vw.current_state = "FOCUSED"
        vw._update_state("DISTRACTED", 10.0)
        vw._update_state("DISTRACTED", 12.9)
        self.assertEqual(vw.current_state, "FOCUSED")
        self.assertEqual(emitted, [])

        vw._update_state("DISTRACTED", 13.0)
        self.assertEqual(vw.current_state, "DISTRACTED")
        self.assertEqual(emitted, ["DISTRACTED"])

        vw._update_state("AWAY", 20.0)
        self.assertEqual(vw.current_state, "AWAY")
        self.assertEqual(emitted, ["DISTRACTED", "AWAY"])

        vw._update_state("FOCUSED", 21.0)
        vw._update_state("FOCUSED", 22.4)
        self.assertEqual(vw.current_state, "AWAY")
        vw._update_state("FOCUSED", 22.5)
        self.assertEqual(vw.current_state, "FOCUSED")
        self.assertEqual(emitted, ["DISTRACTED", "AWAY", "FOCUSED"])

    def test_euler_angles_identity_matrix(self):
        pitch, yaw = VisionWorker.get_euler_angles(np.eye(3))
        self.assertAlmostEqual(pitch, 0.0, places=5)
        self.assertAlmostEqual(yaw, 0.0, places=5)


class TestDashboardAndOverlay(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.state_file = Path(self._td.name) / "state.json"
        self.win = MainWindow(state_file=self.state_file, auto_load_models=False)

    def tearDown(self):
        self.win.shutdown()
        self._td.cleanup()

    def test_stage_ticker_tracks_visibility(self):
        self.assertFalse(self.win.stage.ticker.isActive())
        self.win.show()
        _app.processEvents()
        self.assertTrue(self.win.stage.ticker.isActive())
        self.win.hide()
        _app.processEvents()
        self.assertFalse(self.win.stage.ticker.isActive())

    def test_overlay_movie_lifecycle(self):
        self.win.overlay.show()
        _app.processEvents()
        self.win.overlay.set_animation("distracted")
        first = self.win.overlay.movie
        self.assertIsNotNone(first)
        self.win.overlay.set_animation("away")
        self.assertIsNotNone(self.win.overlay.movie)
        self.assertIsNot(self.win.overlay.movie, first)
        self.win.overlay.set_animation("focused")
        self.assertIsNone(self.win.overlay.movie)
        self.win.overlay.hide()

    def test_cancellable_completion_transition_and_immediate_save(self):
        self.win.mode = "focus"
        self.win.timer_state = "FOCUS"
        self.win.time_left = 1
        self.win._timer_deadline = time.monotonic() - 0.1
        self.win.pomodoro_timer.start(250)
        self.win.update_timer()

        self.assertEqual(self.win.timer_state, "COMPLETE")
        self.assertTrue(self.win._break_transition_timer.isActive())
        self.assertEqual(self.win.state.completed, 1)
        self.assertEqual(load_state(self.state_file).completed, 1)

        self.win.pause_from_overlay()
        self.assertFalse(self.win._break_transition_timer.isActive())
        self.assertEqual(self.win.timer_state, "IDLE")
        self.assertEqual(self.win.mode, "break")

    def test_camera_and_calibration_feedback(self):
        self.win.timer_state = "FOCUS"
        self.win.overlay.show()
        self.win.on_calibration_changed(True)
        self.assertIn("Calibrating", self.win.overlay.speech.text())
        self.win.on_calibration_changed(False)
        self.assertIn("Calibrated", self.win.overlay.speech.text())
        self.win.on_camera_error("Camera unavailable — timer only.")
        self.assertIn("Camera unavailable", self.win.overlay.speech.text())
        self.assertIn("Camera unavailable", self.win.status_label.text())


if __name__ == "__main__":
    unittest.main()
