from __future__ import annotations

import cv2
import numpy as np

from config.settings import Settings
from core.anatomy3d import (
    AnatomicalModels,
    HeadProjector,
    LandmarkProjector,
    body_meshes,
    hand_meshes,
    merge_meshes,
    render_meshes,
)
from core.face_tracking import FaceState
from core.hand_tracking import HandState
from core.pose_tracking import PoseState

HEAD_LAYER_CATEGORIES = {
    "skull": ("skull",),
    "brain": ("brain",),
    "muscles": ("muscle",),
    "eyes": ("eye",),
    "jaw": ("jaw",),
    "teeth": ("teeth",),
}


def _bgr_to_rgb(c):
    return (c[2], c[1], c[0])


class XRayRenderer:
    def __init__(self):
        self.models = AnatomicalModels()
        self._cache_size: tuple[int, int] | None = None
        self._base_lut: np.ndarray | None = None
        self._solid_lut: np.ndarray | None = None

    def _prepare_luts(self, w: int, h: int) -> None:
        if self._cache_size == (w, h):
            return
        self._cache_size = (w, h)
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt(((xx - w / 2) / (w * 0.62)) ** 2 + ((yy - h / 2) / (h * 0.62)) ** 2)
        vignette = np.clip(1.12 - 0.42 * dist, 0.55, 1.0)
        scan = 1.0 + np.sin(yy * 1.6) * 0.015
        self._base_lut = (vignette * scan).astype(np.float32)[..., None]
        self._solid_lut = np.zeros((h, w, 3), dtype=np.uint8)
        self._solid_lut[..., 0] = 15
        self._solid_lut[..., 1] = 23
        self._solid_lut[..., 2] = 33

    def render(
        self,
        frame_bgr: np.ndarray,
        settings: Settings,
        face: FaceState | None,
        hands: list[HandState],
        pose: PoseState | None = None,
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        rs = 0.48 if min(w, h) >= 360 else 1.0
        sw, sh = max(1, int(round(w * rs))), max(1, int(round(h * rs)))
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if rs != 1.0 else frame_bgr
        self._prepare_luts(sw, sh)
        solid = settings.mode == "solid"
        brightness = settings.brightness

        if solid:
            base = cv2.addWeighted(self._solid_lut, 0.78, small, 0.22, 0).astype(np.float32) * (brightness / 255.0)
        else:
            tint = cv2.transform(small, np.array(
                [[0.65, 0.0, 0.0], [0.0, 0.90, 0.0], [0.0, 0.0, 1.12]], dtype=np.float32
            ))
            mixed = cv2.addWeighted(small, 0.35, tint, 0.65, 0)
            base = mixed.astype(np.float32) * (self._base_lut * (brightness / 255.0))

        accum = np.zeros((sh, sw, 3), dtype=np.float32)
        reveal = self._reveal_mask(sw, sh, face, settings)

        head_enabled = any(settings.layers.get(k, False) for k in HEAD_LAYER_CATEGORIES)
        if face is not None and head_enabled:
            jaw_open = float(np.clip(getattr(face, "jaw_open", 0.0), 0.0, 1.0))
            meshes = self.models.head_meshes(jaw_open)
            allowed = {c for k, cats in HEAD_LAYER_CATEGORIES.items()
                       if settings.layers.get(k, False) for c in cats}
            meshes = merge_meshes([m for m in meshes if m.category in allowed])
            projector = HeadProjector(face, sw, sh, settings)
            col, alpha = render_meshes(meshes, projector, (sw, sh), solid, settings.transparency)
            a = (alpha.astype(np.float32) * (1.0 / 255.0) * reveal)
            if settings.edge_feather > 0.01:
                a = cv2.GaussianBlur(a, (0, 0), (0.5 + settings.edge_feather * 2.2) * rs)
            col_f = col.astype(np.float32)[..., ::-1] / 255.0
            if solid:
                accum *= (1.0 - a * 0.72)[..., None]
                accum += col_f * a[..., None] * 1.08
            else:
                accum += col_f * a[..., None] * 0.95

        lm_proj = LandmarkProjector(sw, sh, settings)
        if settings.layers.get("hand_bones", False) and hands:
            meshes = merge_meshes(hand_meshes(hands, settings))
            col, alpha = render_meshes(meshes, lm_proj, (sw, sh), solid, settings.transparency)
            a = alpha.astype(np.float32) * (1.0 / 255.0)
            accum += col.astype(np.float32)[..., ::-1] / 255.0 * a[..., None] * 0.95

        if settings.layers.get("full_body", False) and pose is not None:
            meshes = merge_meshes(body_meshes(pose, settings))
            col, alpha = render_meshes(meshes, lm_proj, (sw, sh), solid, settings.transparency)
            a = alpha.astype(np.float32) * (1.0 / 255.0)
            accum += col.astype(np.float32)[..., ::-1] / 255.0 * a[..., None] * 0.95

        accum += self._reveal_glow(sw, sh, face, settings)
        np.clip(accum * brightness, 0.0, 1.0, out=accum)

        if solid:
            out = base * (1.0 - 0.25 * settings.transparency) + accum
        else:
            out = 1.0 - (1.0 - base) * (1.0 - accum)
        out_u8 = (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)
        if rs != 1.0:
            out_u8 = cv2.resize(out_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        self._draw_hud(out_u8, w, h, face, hands, settings, solid, pose)
        return out_u8

    @staticmethod
    def _reveal_mask(w: int, h: int, face: FaceState | None, settings: Settings) -> np.ndarray:
        ri = settings.reveal_intensity
        if ri >= 0.99:
            return np.ones((h, w), dtype=np.float32)
        cx, cy = (float(face.center[0]), float(face.center[1])) if face is not None else (w * 0.5, h * 0.45)
        sw, sh = max(1, w // 4), max(1, h // 4)
        yy, xx = np.ogrid[:sh, :sw]
        radius = (0.35 + ri * 1.6) * max(w, h) * 0.55 / 4.0
        d = np.sqrt((xx - cx / 4.0) ** 2 + (yy - cy / 4.0) ** 2) / max(radius, 1.0)
        small = np.clip(1.25 - d * (0.85 - 0.55 * ri), 0.15, 1.0).astype(np.float32)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _reveal_glow(w: int, h: int, face: FaceState | None, settings: Settings) -> np.ndarray:
        ri = settings.reveal_intensity
        if ri < 0.05 or face is None:
            return np.zeros((h, w, 3), dtype=np.float32)
        cx, cy = float(face.center[0]) / 4.0, float(face.center[1]) / 4.0
        sw, sh = max(1, w // 4), max(1, h // 4)
        yy, xx = np.ogrid[:sh, :sw]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        r = face.scale * w * 0.32 / 4.0
        ring = np.exp(-((d - r) ** 2) / (2 * (3 + 4.5 * ri) ** 2)) * (0.12 * ri)
        small = np.zeros((sh, sw, 3), dtype=np.float32)
        small[..., 1] = ring * 0.8
        small[..., 2] = ring
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _draw_hud(frame: np.ndarray, w: int, h: int, face: FaceState | None,
                  hands: list[HandState], settings: Settings, solid: bool,
                  pose: PoseState | None = None) -> None:
        col = (110, 200, 245) if solid else (85, 165, 210)
        b = int(min(w, h) * 0.045)
        pad = 14
        for x, y, sx, sy in (
            (pad, pad, 1, 1), (w - pad, pad, -1, 1),
            (pad, h - pad, 1, -1), (w - pad, h - pad, -1, -1),
        ):
            cv2.line(frame, (x, y), (x + sx * b, y), col, 1, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + sy * b), col, 1, cv2.LINE_AA)
        if face is not None:
            jaw = getattr(face, "jaw_open", 0.0)
            label = f"FACE LOCK  YAW {face.yaw:+.0f}  PITCH {face.pitch:+.0f}  JAW {jaw * 100:.0f}%"
            cv2.putText(frame, label, (pad + 6, pad + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        if settings.layers.get("full_body", False):
            tag = "POSE TRACK" if pose is not None else "POSE SEARCH"
            cv2.putText(frame, tag, (pad + 6, pad + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
            cv2.putText(frame, "RIBS / SPINE / PELVIS: ESTIMATED", (pad + 6, pad + 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 145, 180), 1, cv2.LINE_AA)
        if hands:
            cv2.putText(frame, f"HAND TRACK: {len(hands)}", (pad + 6, h - pad - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
