from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import Settings
from core.camera import Camera
from core.face_tracking import CANONICAL_ANCHORS, LANDMARK_IDS, FaceState, FaceTracker
from core.anatomy3d import AnatomicalModels, HeadProjector
from core.hand_tracking import HandState, HandTracker
from core.pose_tracking import PoseState, PoseTracker
from core.xray_renderer import XRayRenderer


class TestSettings(unittest.TestCase):
    def test_defaults_and_roundtrip(self):
        s = Settings()
        self.assertEqual(s.mode, "xray")
        self.assertEqual(len(s.layers), len(Settings.LAYER_KEYS))
        self.assertEqual(len(Settings.SLIDER_SPECS), 11)
        data = s.to_dict()
        s2 = Settings.from_dict(data)
        self.assertEqual(s2.to_dict(), data)

    def test_unknown_keys_ignored(self):
        s = Settings.from_dict({"brightness": 1.4, "LAYER_KEYS": "bad", "unknown": 7})
        self.assertAlmostEqual(s.brightness, 1.4)
        self.assertFalse(hasattr(s, "unknown"))

    def test_v1_stale_config_migrates(self):
        s = Settings.from_dict({"version": 1, "layers": {"skull": False, "hand_bones": False}})
        self.assertTrue(s.layers["skull"])
        self.assertTrue(s.layers["jaw"])
        self.assertTrue(s.layers["teeth"])
        self.assertTrue(s.layers["hand_bones"])
        self.assertFalse(s.layers["full_body"])


class TestTrackers(unittest.TestCase):
    def test_models_load_and_detect_blank_frame(self):
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        face = FaceTracker()
        hand = HandTracker()
        pose = PoseTracker()
        self.assertIsNone(face.detect(blank))
        self.assertEqual(hand.detect(blank), [])
        self.assertIsNone(pose.detect(blank))
        face.close()
        hand.close()
        pose.close()


class TestRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings()
        cls.renderer = XRayRenderer()
        cls.frame = np.full((480, 640, 3), 95, dtype=np.uint8)
        lm = np.zeros((478, 3), dtype=np.float32)
        lm[:, :2] = CANONICAL_ANCHORS.mean(axis=0)
        for i, aid in enumerate(LANDMARK_IDS):
            lm[aid, 0], lm[aid, 1] = CANONICAL_ANCHORS[i]
        target = CANONICAL_ANCHORS * np.array([640, 480], dtype=np.float32)
        affine, _ = cv2.estimateAffine2D(target, target)
        cls.face = FaceState(lm, np.array([320.0, 240.0]), affine, 15.0, -5.0, 3.0, 1.0)
        cls.hands = [HandState(np.tile(np.array([0.5, 0.6, 0.0], np.float32), (21, 1)), "Right")]
        cls.pose = PoseState(
            np.tile(np.array([0.5, 0.5, 0.0], np.float32), (33, 1)),
            np.ones(33, dtype=np.float32),
        )

    def test_xray_and_solid_render(self):
        out = self.renderer.render(self.frame, self.settings, self.face, self.hands)
        self.assertEqual(out.shape, self.frame.shape)
        self.assertEqual(out.dtype, np.uint8)
        s = Settings()
        s.mode = "solid"
        out2 = self.renderer.render(self.frame, s, self.face, self.hands)
        self.assertEqual(out2.shape, self.frame.shape)

    def test_all_layers_and_sliders(self):
        s = Settings()
        for key in Settings.LAYER_KEYS:
            s.layers[key] = True
        s.edge_feather = 0.8
        s.reveal_intensity = 0.45
        s.pos_x = 0.2
        s.pos_y = -0.1
        s.pos_z = 0.3
        s.depth_effect = 0.9
        out = self.renderer.render(self.frame, s, self.face, self.hands, self.pose)
        self.assertGreater(out.max(), out.min())

    def test_3d_jaw_and_head_projection(self):
        models = AnatomicalModels()
        self.assertGreater(len(models.skull), 0)
        self.assertGreater(len(models.brain), 0)
        self.assertGreater(len(models.jaw.faces), 0)
        closed = models.jaw.verts
        opened = models.rotate_jaw(closed, 1.0)
        self.assertGreater(float(opened[:, 1].max()), float(closed[:, 1].max()))
        proj = HeadProjector(self.face, 640, 480, self.settings)
        xy, z = proj.project(models.jaw.verts)
        self.assertEqual(xy.shape, (len(closed), 2))
        self.assertEqual(z.shape, (len(closed),))
        self.assertTrue(np.all(np.isfinite(xy)))

    def test_no_face_fallback(self):
        out = self.renderer.render(self.frame, self.settings, None, [])
        self.assertEqual(out.shape, self.frame.shape)


class TestCamera(unittest.TestCase):
    def test_list_cameras_does_not_crash(self):
        cams = Camera.list_cameras(max_index=3)
        self.assertIsInstance(cams, list)
        for c in cams:
            self.assertIn("index", c)
            self.assertIn("label", c)


class TestUI(unittest.TestCase):
    def test_main_window_builds(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        self.assertEqual(len(win.sliders), 11)
        self.assertEqual(len(win.layer_toggles), 8)
        win._on_mode("solid")
        self.assertEqual(win.settings.mode, "solid")
        win._on_layer("skull", False)
        self.assertFalse(win.settings.layers["skull"])
        win._on_slider("brightness", 1.5)
        self.assertAlmostEqual(win.settings.brightness, 1.5)
        win._reset_settings()
        self.assertEqual(win.settings.mode, "xray")
        self.assertTrue(win.settings.layers["skull"])
        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
