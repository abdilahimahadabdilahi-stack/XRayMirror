from __future__ import annotations

import math

import cv2
import numpy as np

from config.settings import Settings
from core.face_tracking import FaceState
from core.hand_tracking import FINGER_CHAINS, PALM_CONTOUR, HandState

CAN = 600

LAYER_DEPTH = {
    "brain": 0.55,
    "eyes": 0.35,
    "skull": 0.15,
    "muscles": -0.15,
    "head_outline": 0.0,
}

BONE = (232, 246, 255)
BONE_EDGE = (120, 195, 235)
BRAIN = (140, 228, 255)
BRAIN_DARK = (48, 130, 175)
MUSCLE = (105, 180, 210)
EYE = (190, 240, 255)
OUTLINE = (110, 215, 255)


class Layer:
    def __init__(self, size: int = CAN):
        self.size = size
        self.bgr = np.zeros((size, size, 3), dtype=np.uint8)
        self.alpha = np.zeros((size, size), dtype=np.uint8)
        self.depth = 0.0

    def _p(self, pt: tuple[float, float]) -> tuple[int, int]:
        return int(round(pt[0] * self.size)), int(round(pt[1] * self.size))

    def _pts(self, pts) -> np.ndarray:
        return np.array([self._p(p) for p in pts], dtype=np.int32)

    def line(self, pts, color, width: int = 2, alpha: int = 220, closed: bool = False, glow: int = 0):
        arr = self._pts(pts).reshape((-1, 1, 2))
        cv2.polylines(self.bgr, [arr], closed, color, width, cv2.LINE_AA)
        cv2.polylines(self.alpha, [arr], closed, alpha, width, cv2.LINE_AA)
        if glow:
            cv2.polylines(self.alpha, [arr], closed, alpha // 3, width + glow, cv2.LINE_AA)

    def circle(self, center, radius: float, color, thickness: int = 2, alpha: int = 220,
               fill: bool = False, glow: int = 0):
        c = self._p(center)
        r = max(1, int(round(radius * self.size)))
        t = -1 if fill else thickness
        cv2.circle(self.bgr, c, r, color, t, cv2.LINE_AA)
        cv2.circle(self.alpha, c, r, alpha, t, cv2.LINE_AA)
        if glow:
            cv2.circle(self.alpha, c, r + glow, alpha // 4, thickness + glow, cv2.LINE_AA)

    def ellipse(self, center, axes, color, angle: float = 0, thickness: int = 2,
                alpha: int = 220, fill: bool = False, start: int = 0, end: int = 360, glow: int = 0):
        c = self._p(center)
        ax = (max(1, int(axes[0] * self.size)), max(1, int(axes[1] * self.size)))
        t = -1 if fill else thickness
        cv2.ellipse(self.bgr, c, ax, angle, start, end, color, t, cv2.LINE_AA)
        cv2.ellipse(self.alpha, c, ax, angle, start, end, alpha, t, cv2.LINE_AA)
        if glow:
            cv2.ellipse(self.alpha, c, (ax[0] + glow, ax[1] + glow), angle, start, end,
                        alpha // 4, thickness + glow, cv2.LINE_AA)

    def polygon(self, pts, color, alpha: int = 140, outline=None, outline_width: int = 2):
        arr = self._pts(pts)
        mask = np.zeros((self.size, self.size), dtype=np.uint8)
        cv2.fillPoly(mask, [arr], 255)
        self.bgr[mask > 0] = color
        self.alpha = np.maximum(self.alpha, (mask * (alpha / 255)).astype(np.uint8))
        if outline is not None:
            self.line(pts, outline, outline_width, min(255, alpha + 80), closed=True, glow=3)

    def soft_bloom(self, sigma: float = 5.0, strength: float = 0.4) -> None:
        blur = cv2.GaussianBlur(self.alpha, (0, 0), sigma)
        self.alpha = np.clip(self.alpha.astype(np.float32) + blur.astype(np.float32) * strength, 0, 255).astype(np.uint8)


def _arc(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int = 40):
    angles = np.linspace(math.radians(a0), math.radians(a1), n)
    return [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles]


def _build_skull() -> Layer:
    L = Layer()
    L.depth = LAYER_DEPTH["skull"]

    dome = _arc(0.50, 0.36, 0.285, 0.325, 190, 350, 60)
    outer = (
        dome
        + [(0.785, 0.40), (0.775, 0.50), (0.72, 0.56), (0.69, 0.66),
           (0.62, 0.78), (0.56, 0.87), (0.50, 0.90),
           (0.44, 0.87), (0.38, 0.78), (0.31, 0.66), (0.28, 0.56),
           (0.225, 0.50), (0.215, 0.40)]
    )
    L.polygon(outer, (34, 62, 82), alpha=52, outline=BONE_EDGE, outline_width=3)
    L.line(outer, BONE, 3, 235, closed=True, glow=6)
    L.line(_arc(0.50, 0.34, 0.245, 0.265, 185, 355, 55), BONE_EDGE, 2, 150, glow=4)

    L.line(_arc(0.50, 0.30, 0.26, 0.20, 200, 340, 40), BONE_EDGE, 1, 110)
    L.line([(0.50, 0.035), (0.50, 0.24)], BONE_EDGE, 1, 90)
    for side in (-1, 1):
        L.line(
            [(0.50 + side * 0.13, 0.075), (0.50 + side * 0.20, 0.14),
             (0.50 + side * 0.245, 0.22), (0.50 + side * 0.255, 0.30)],
            BONE_EDGE, 1, 100,
        )
        L.line(
            [(0.50 + side * 0.09, 0.30), (0.50 + side * 0.24, 0.31),
             (0.50 + side * 0.275, 0.37), (0.50 + side * 0.275, 0.46)],
            BONE, 2, 165, glow=3,
        )
        L.line(
            [(0.50 + side * 0.265, 0.45), (0.50 + side * 0.21, 0.50),
             (0.50 + side * 0.13, 0.53)],
            BONE, 3, 210, glow=4,
        )
        orbit_c = (0.50 + side * 0.135, 0.415)
        L.ellipse(orbit_c, (0.092, 0.072), BONE, angle=side * -8, thickness=3, alpha=235, glow=5)
        L.ellipse(orbit_c, (0.080, 0.060), (20, 38, 52), angle=side * -8, thickness=2, alpha=130, fill=True)
        L.line(_arc(orbit_c[0], orbit_c[1] - 0.045, 0.105, 0.055, 195, 345, 24), BONE, 2, 190, glow=3)
        L.line(_arc(orbit_c[0], orbit_c[1] + 0.065, 0.085, 0.035, 20, 160, 20), BONE_EDGE, 2, 160)
        L.line(
            [(0.50 + side * 0.245, 0.52), (0.50 + side * 0.20, 0.62),
             (0.50 + side * 0.16, 0.72), (0.50 + side * 0.13, 0.80)],
            BONE_EDGE, 2, 150,
        )

    nasal = [(0.50, 0.44), (0.465, 0.50), (0.455, 0.575),
             (0.475, 0.605), (0.50, 0.595), (0.525, 0.605),
             (0.545, 0.575), (0.535, 0.50)]
    L.polygon(nasal, (18, 34, 48), alpha=175, outline=BONE, outline_width=2)
    L.line([(0.50, 0.45), (0.50, 0.595)], BONE, 2, 200)
    for side in (-1, 1):
        L.line(_arc(0.50 + side * 0.022, 0.55, 0.018, 0.032, 270, 90, 14), BONE_EDGE, 1, 150)

    L.line(_arc(0.50, 0.695, 0.125, 0.045, 10, 170, 28), BONE, 2, 190)
    L.line(_arc(0.50, 0.795, 0.115, 0.042, 190, 350, 28), BONE, 2, 190)
    for i in range(10):
        t = (i - 4.5) / 4.5
        x = 0.50 + t * 0.105
        top_y = 0.685 + 0.022 * t * t
        bot_y = 0.785 - 0.018 * t * t
        h = 0.030 * (1 - 0.25 * abs(t))
        L.ellipse((x, top_y + h / 2), (0.010, h / 2), BONE, thickness=1, alpha=205, fill=True)
        L.ellipse((x, bot_y - h / 2), (0.009, h / 2), BONE, thickness=1, alpha=195, fill=True)

    mandible = [
        (0.275, 0.535), (0.29, 0.63), (0.335, 0.74), (0.395, 0.83),
        (0.455, 0.885), (0.50, 0.895), (0.545, 0.885), (0.605, 0.83),
        (0.665, 0.74), (0.71, 0.63), (0.725, 0.535),
    ]
    L.line(mandible, BONE, 4, 235, glow=6)
    L.line([(0.275, 0.535), (0.265, 0.48), (0.29, 0.44)], BONE, 2, 180)
    L.line([(0.725, 0.535), (0.735, 0.48), (0.71, 0.44)], BONE, 2, 180)
    L.circle((0.285, 0.44), 0.014, BONE, thickness=2, alpha=200)
    L.circle((0.715, 0.44), 0.014, BONE, thickness=2, alpha=200)

    for i in range(3):
        y = 0.93 + i * 0.045
        L.ellipse((0.50, y), (0.045 - i * 0.003, 0.016), BONE_EDGE, thickness=2, alpha=100)
    L.soft_bloom(4.0, 0.35)
    return L


def _build_brain() -> Layer:
    L = Layer()
    L.depth = LAYER_DEPTH["brain"]
    L.ellipse((0.50, 0.33), (0.225, 0.245), BRAIN_DARK, fill=True, alpha=70)
    L.ellipse((0.50, 0.33), (0.225, 0.245), BRAIN, thickness=3, alpha=215, glow=5)
    L.line([(0.50, 0.09), (0.50, 0.49)], BRAIN, 2, 200, glow=3)

    for side in (-1, 1):
        for band in range(6):
            y = 0.14 + band * 0.055
            span = 0.205 * math.sqrt(max(0.05, 1 - ((y - 0.33) / 0.25) ** 2))
            pts = []
            for k in range(18):
                t = k / 17.0
                x = 0.50 + side * (0.012 + t * max(0.04, span))
                wiggle = 0.012 * math.sin(t * 14 + band * 1.7) + 0.006 * math.cos(t * 27 + band)
                pts.append((x, y + wiggle))
            L.line(pts, BRAIN if band % 2 == 0 else BRAIN_DARK, 2, 185, glow=2)
        for j in range(5):
            u = 0.535 + j * 0.04
            v = 0.155 + 0.02 * (j % 2)
            pts = _arc(0.50 + side * (u - 0.50), v, 0.026, 0.035, 30, 330, 18)
            L.line(pts, BRAIN, 1, 150)

    ventricles = [
        (0.50, 0.34), (0.475, 0.365), (0.455, 0.40), (0.478, 0.425),
        (0.50, 0.41), (0.522, 0.425), (0.545, 0.40), (0.525, 0.365),
    ]
    L.polygon(ventricles, BRAIN, alpha=145, outline=(220, 250, 255), outline_width=2)

    L.ellipse((0.50, 0.515), (0.095, 0.055), (105, 205, 235), fill=True, alpha=95)
    L.ellipse((0.50, 0.515), (0.095, 0.055), BRAIN, thickness=2, alpha=210, glow=4)
    for i in range(7):
        x0 = 0.425 + i * 0.025
        L.line(_arc(x0, 0.515, 0.015, 0.045, 250, 110, 12), BRAIN_DARK, 1, 130)
    L.line([(0.485, 0.55), (0.485, 0.66), (0.50, 0.72), (0.515, 0.66), (0.515, 0.55)], BRAIN, 2, 185, glow=3)
    L.soft_bloom(5.0, 0.45)
    return L


def _build_muscles() -> Layer:
    L = Layer()
    L.depth = LAYER_DEPTH["muscles"]

    for i in range(7):
        y = 0.20 + i * 0.022
        L.line(_arc(0.50, y + 0.12, 0.18 - i * 0.005, 0.11, 205, 335, 26), MUSCLE, 2, 125)

    for side in (-1, 1):
        for k in range(7):
            t = k / 6.0
            L.line(
                [(0.50 + side * (0.21 - t * 0.05), 0.22 + t * 0.03),
                 (0.50 + side * (0.26 - t * 0.04), 0.34 + t * 0.02),
                 (0.50 + side * (0.255 - t * 0.03), 0.47)],
                MUSCLE, 2, 120,
            )
        c = (0.50 + side * 0.135, 0.415)
        for r in (0.065, 0.078, 0.092):
            L.ellipse(c, (r, r * 0.78), MUSCLE, thickness=2, alpha=120, glow=2)
        for k in range(6):
            t = k / 5.0
            L.line(
                [(0.50 + side * (0.24 - t * 0.02), 0.49 + t * 0.01),
                 (0.50 + side * (0.225 - t * 0.03), 0.60),
                 (0.50 + side * (0.17 - t * 0.02), 0.72)],
                MUSCLE, 2, 135,
            )
        for k in range(5):
            t = k / 4.0
            L.line(
                [(0.50 + side * (0.27 - t * 0.01), 0.50 + t * 0.04),
                 (0.50 + side * (0.245 - t * 0.02), 0.68 - t * 0.02),
                 (0.50 + side * (0.23 - t * 0.03), 0.78)],
                MUSCLE, 2, 130,
            )
        for i in range(5):
            y = 0.57 + i * 0.026
            L.line([(0.50 + side * 0.27, y), (0.50 + side * 0.14, y + 0.035)], MUSCLE, 1, 110)
        L.line(
            [(0.50 + side * 0.09, 0.71), (0.50 + side * 0.16, 0.54)],
            MUSCLE, 3, 145, glow=3,
        )
        L.line(
            [(0.50 + side * 0.22, 0.86), (0.50 + side * 0.26, 1.02)],
            MUSCLE, 3, 115,
        )
    for r in (0.055, 0.070):
        L.ellipse((0.50, 0.74), (r, r * 0.55), MUSCLE, thickness=2, alpha=140)
    L.soft_bloom(4.0, 0.35)
    return L


def _build_eyes() -> Layer:
    L = Layer()
    L.depth = LAYER_DEPTH["eyes"]
    for side in (-1, 1):
        c = (0.50 + side * 0.135, 0.415)
        L.circle(c, 0.047, EYE, thickness=2, alpha=230, fill=True, glow=5)
        L.circle((c[0] + side * 0.008, c[1]), 0.024, (28, 82, 112), thickness=2, alpha=200, fill=True)
        L.circle((c[0] + side * 0.008, c[1]), 0.012, (245, 255, 255), thickness=2, alpha=235, fill=True)
        L.line(
            [(c[0] + side * 0.045, c[1]), (0.50 + side * 0.075, 0.455),
             (0.50 + side * 0.045, 0.485), (0.50 + side * 0.015, 0.465)],
            EYE, 2, 175, glow=3,
        )
        for dy in (-0.032, 0.032):
            L.line(
                [(0.50 + side * 0.055, 0.44 + dy), (c[0] + side * 0.038, c[1] + dy * 0.6)],
                EYE, 1, 130,
            )
    L.line([(0.455, 0.465), (0.50, 0.475), (0.545, 0.465)], EYE, 3, 200, glow=4)
    L.line([(0.50, 0.475), (0.50, 0.40)], EYE, 2, 160)
    L.soft_bloom(4.5, 0.4)
    return L


def _build_head_outline(face: FaceState | None, w: int, h: int) -> Layer:
    L = Layer()
    L.depth = LAYER_DEPTH["head_outline"]
    if face is not None:
        lm = face.landmarks
        idx = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
               397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
               172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
        idx = [i for i in idx if i < len(lm)]
        pts = [(float(lm[i, 0] * w / CAN), float(lm[i, 1] * h / CAN)) for i in idx]
        L.line(pts, OUTLINE, 3, 225, closed=True, glow=8)
        L.line(pts, (220, 250, 255), 1, 200, closed=True)
    else:
        pts = _arc(0.50, 0.45, 0.30, 0.42, 190, 350, 50) + [
            (0.80, 0.55), (0.70, 0.76), (0.50, 0.92), (0.30, 0.76), (0.20, 0.55)
        ]
        L.line(pts, OUTLINE, 3, 190, closed=True, glow=8)
    for y in (0.25, 0.50, 0.75):
        L.line([(0.02, y), (0.055, y)], OUTLINE, 2, 130)
        L.line([(0.945, y), (0.98, y)], OUTLINE, 2, 130)
    return L


def _depth_matrix(yaw: float, pitch: float, settings: Settings, depth: float) -> np.ndarray:
    d = settings.depth_effect
    z = depth
    sx = float(np.clip(1.0 - abs(yaw) * 0.004 * d * (0.5 + z), 0.72, 1.15))
    sy = float(np.clip(1.0 - abs(pitch) * 0.004 * d * (0.5 + z), 0.75, 1.15))
    dx = (-yaw * 0.0022 + pitch * 0.0006) * d * (z + 0.25) * CAN
    dy = (pitch * 0.0018) * d * (z + 0.25) * CAN
    cx, cy = CAN * 0.5, CAN * 0.46
    return np.array([[sx, 0, cx - sx * cx + dx], [0, sy, cy - sy * cy + dy], [0, 0, 1]], dtype=np.float32)


def _draw_hand_bones(frame_shape: tuple[int, int], hands: list[HandState], settings: Settings) -> np.ndarray:
    h, w = frame_shape
    solid = settings.mode == "solid"
    base_alpha = float(np.clip(settings.transparency * (0.95 if solid else 0.85), 0.05, 1.0))
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    glow = np.zeros((h, w, 3), dtype=np.float32)
    center = np.array([w / 2, h / 2], dtype=np.float32)
    zoom = settings.overlay_size * (1.0 + 0.20 * settings.pos_z)
    off = np.array([settings.pos_x * w * 0.5, settings.pos_y * h * 0.5], dtype=np.float32)

    def project(p) -> tuple[int, int]:
        q = center + (np.array([p[0] * w, p[1] * h], dtype=np.float32) - center) * zoom + off
        return int(round(q[0])), int(round(q[1]))

    for hand in hands:
        lm = hand.landmarks
        pts = [project(p) for p in lm]
        depth_shift = int(settings.depth_effect * 5)
        bones = []
        for chain in FINGER_CHAINS:
            bones.extend(zip(chain[:-1], chain[1:]))
        bones.extend([(0, 5), (5, 9), (9, 13), (13, 17), (0, 1)])

        for a, b in bones:
            p0, p1 = pts[a], pts[b]
            cv2.line(glow, (p0[0] + depth_shift, p0[1] + depth_shift), p1, (0.55, 0.82, 1.0), 10, cv2.LINE_AA)
            cv2.line(overlay, p0, p1, (0.86, 0.96, 1.0) if solid else (0.72, 0.92, 1.0), 4, cv2.LINE_AA)
            cv2.line(overlay, p0, p1, (1.0, 1.0, 1.0), 1, cv2.LINE_AA)
            mid = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
            cv2.circle(overlay, mid, 3, (0.95, 1.0, 1.0), -1, cv2.LINE_AA)

        for i, p in enumerate(pts):
            r = 5 if i in (0, 5, 9, 13, 17) else 3
            cv2.circle(glow, (p[0] + depth_shift, p[1] + depth_shift), r + 5, (0.6, 0.85, 1.0), -1, cv2.LINE_AA)
            cv2.circle(overlay, p, r, (0.9, 0.98, 1.0), -1, cv2.LINE_AA)
            cv2.circle(overlay, p, r + 2, (0.55, 0.85, 1.0), 1, cv2.LINE_AA)

        wrist = np.array(lm[0, :2]) * np.array([w, h])
        palm = [project(lm[i]) for i in PALM_CONTOUR]
        cv2.polylines(overlay, [np.array(palm, np.int32)], True, (0.45, 0.78, 0.98), 1, cv2.LINE_AA)
        carpals = [
            wrist + np.array([dx, dy]) * min(w, h) * 0.018
            for dx, dy in ((-0.6, -0.5), (0, -0.7), (0.6, -0.5), (-0.7, 0), (0, 0), (0.7, 0), (-0.4, 0.5), (0.4, 0.5))
        ]
        for c in carpals:
            cp = project(c / np.array([w, h]))
            cv2.ellipse(overlay, cp, (4, 3), 0, 0, 360, (0.88, 0.97, 1.0), -1, cv2.LINE_AA)

    glow = cv2.GaussianBlur(glow, (0, 0), 4.0)
    return glow * (0.45 * base_alpha) + overlay * base_alpha


class XRayRenderer:
    def __init__(self):
        self._layers = {
            "skull": _build_skull(),
            "brain": _build_brain(),
            "muscles": _build_muscles(),
            "eyes": _build_eyes(),
        }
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
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        rs = 0.38 if min(w, h) >= 360 else 1.0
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

        yaw = face.yaw if face is not None else 0.0
        pitch = face.pitch if face is not None else 0.0
        accum = np.zeros((sh, sw, 3), dtype=np.float32)

        scale = settings.overlay_size * (1.0 + 0.25 * settings.pos_z)
        sx = scale * settings.width
        sy = scale * settings.height
        cx, cy = (float(face.center[0]), float(face.center[1])) if face is not None else (w * 0.5, h * 0.45)
        tx = settings.pos_x * w * 0.5
        ty = settings.pos_y * h * 0.5
        U = np.array([[sx, 0, cx - sx * cx + tx], [0, sy, cy - sy * cy + ty], [0, 0, 1]], dtype=np.float32)
        S = np.array([[rs, 0, 0], [0, rs, 0], [0, 0, 1]], dtype=np.float32)

        if face is not None:
            D = np.array([[w / CAN, 0, 0], [0, h / CAN, 0], [0, 0, 1]], dtype=np.float32)
            A = np.vstack([face.affine.astype(np.float32), [0, 0, 1]])
            base_M = S @ U @ A @ D
        else:
            base_M = S @ U

        order = ("muscles", "brain", "eyes", "skull")
        for key in order:
            if not settings.layers.get(key, False):
                continue
            layer = self._layers[key]
            M = (base_M @ _depth_matrix(yaw, pitch, settings, layer.depth))[:2]
            wbgr = cv2.warpAffine(layer.bgr, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            walpha = cv2.warpAffine(layer.alpha, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if settings.edge_feather > 0.01:
                sigma = (0.6 + settings.edge_feather * 7.0) * rs
                walpha = cv2.GaussianBlur(walpha, (0, 0), sigma)
            a = walpha.astype(np.float32) * (1.0 / 255.0)
            if solid:
                accum *= (1.0 - a * 0.70)[..., None]
                accum += wbgr.astype(np.float32) * a[..., None] * 1.05
            else:
                accum += wbgr.astype(np.float32) * a[..., None] * 0.88

        if settings.layers.get("head_outline", False):
            layer = _build_head_outline(face, sw, sh)
            M = base_M[:2]
            wbgr = cv2.warpAffine(layer.bgr, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            walpha = cv2.warpAffine(layer.alpha, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            a = walpha.astype(np.float32) * (1.0 / 255.0)
            accum += wbgr.astype(np.float32) * a[..., None] * 0.75

        reveal = self._reveal_mask(sw, sh, face, settings)
        accum *= (reveal * settings.transparency * (1.15 if solid else 1.0))[..., None]

        if settings.layers.get("hand_bones", False) and hands:
            accum += _draw_hand_bones((sh, sw), hands, settings)

        accum += self._reveal_glow(sw, sh, face, settings)
        np.clip(accum * brightness, 0.0, 1.0, out=accum)

        if solid:
            out = base * (1.0 - 0.25 * settings.transparency) + accum
        else:
            out = 1.0 - (1.0 - base) * (1.0 - accum)
        out_u8 = (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)
        if rs != 1.0:
            out_u8 = cv2.resize(out_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        self._draw_hud(out_u8, w, h, face, hands, settings, solid)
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
                  hands: list[HandState], settings: Settings, solid: bool) -> None:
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
            cx, cy = int(face.center[0]), int(face.center[1])
            r = int(face.scale * w * 0.30)
            cv2.circle(frame, (cx, cy), r, col, 1, cv2.LINE_AA)
            cv2.line(frame, (cx - 10, cy), (cx + 10, cy), col, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 10), (cx, cy + 10), col, 1, cv2.LINE_AA)
            label = f"FACE LOCK  YAW {face.yaw:+.0f}  PITCH {face.pitch:+.0f}"
            cv2.putText(frame, label, (pad + 6, pad + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        if hands:
            cv2.putText(frame, f"HAND TRACK: {len(hands)}", (pad + 6, h - pad - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
