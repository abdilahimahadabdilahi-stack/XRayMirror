from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from config.settings import Settings
from core.face_tracking import FaceState
from core.hand_tracking import HandState
from core.pose_tracking import PoseState

BONE = (1.00, 0.95, 0.87)
BONE_EDGE = (0.90, 0.78, 0.55)
BRAIN = (1.00, 0.82, 0.50)
BRAIN_SULCI = (0.65, 0.45, 0.25)
MUSCLE = (0.80, 0.55, 0.42)
EYE = (0.98, 0.94, 0.78)
TEETH = (1.00, 0.99, 0.95)
BODY_BONE = (0.95, 0.92, 0.84)
ESTIMATED = (0.75, 0.85, 0.95)

JAW_HINGE = np.array([0.0, -0.04, -0.20], dtype=np.float32)
JAW_MAX_ANGLE = 0.44


@dataclass
class Mesh:
    verts: np.ndarray
    faces: np.ndarray
    color: tuple[float, float, float]
    opacity: float = 0.8
    category: str = "bone"
    estimated: bool = False
    rim: float = 0.55


def _sphere(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float,
            nlat: int = 12, nlon: int = 18, deform=None) -> Mesh:
    verts = []
    for i in range(nlat + 1):
        theta = math.pi * i / nlat
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(nlon):
            phi = 2 * math.pi * j / nlon
            ux, uy, uz = st * math.cos(phi), ct, st * math.sin(phi)
            x, y, z = cx + rx * ux, cy + ry * uy, cz + rz * uz
            if deform is not None:
                x, y, z = deform(x, y, z, ux, uy, uz)
            verts.append((x, y, z))
    faces = []
    for i in range(nlat):
        for j in range(nlon):
            j2 = (j + 1) % nlon
            a = i * nlon + j
            b = i * nlon + j2
            c = (i + 1) * nlon + j
            d = (i + 1) * nlon + j2
            if i > 0:
                faces.append((a, c, b))
            if i < nlat - 1:
                faces.append((b, c, d))
    return Mesh(np.array(verts, np.float32), np.array(faces, np.int32), BONE)


def _tube(points, radii, sides: int = 8, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float32)
    rad = np.broadcast_to(np.asarray(radii, dtype=np.float32), (len(pts),))
    n = len(pts)
    verts = []
    for i in range(n):
        p = pts[i]
        tangent = pts[min(n - 1, i + 1)] - pts[max(0, i - 1)]
        norm = np.linalg.norm(tangent)
        tangent = tangent / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0], np.float32)
        ref = np.array([0.0, 0.0, 1.0], np.float32)
        if abs(float(np.dot(tangent, ref))) > 0.9:
            ref = np.array([1.0, 0.0, 0.0], np.float32)
        u = np.cross(tangent, ref)
        u /= max(1e-6, float(np.linalg.norm(u)))
        v = np.cross(tangent, u)
        for k in range(sides):
            ang = 2 * math.pi * k / sides
            q = p + rad[i] * (math.cos(ang) * u + math.sin(ang) * v)
            verts.append(q)
    faces = []
    rings = n if closed else n - 1
    for i in range(rings):
        i2 = (i + 1) % n
        for k in range(sides):
            k2 = (k + 1) % sides
            a, b = i * sides + k, i * sides + k2
            c, d = i2 * sides + k, i2 * sides + k2
            faces.append((a, c, b))
            faces.append((b, c, d))
    if not closed:
        for k in range(1, sides - 1):
            faces.append((0, k + 1, k))
            faces.append(((n - 1) * sides, (n - 1) * sides + k, (n - 1) * sides + k + 1))
    return np.array(verts, np.float32), np.array(faces, np.int32)


def tube_mesh(points, radii, color, opacity: float = 0.85, sides: int = 8,
              category: str = "bone", estimated: bool = False, rim: float = 0.55) -> Mesh:
    v, f = _tube(points, radii, sides)
    return Mesh(v, f, color, opacity, category, estimated, rim)


def bone_mesh(p0, p1, radius: float, color, opacity: float = 0.9,
              sides: int = 7, category: str = "bone", estimated: bool = False) -> Mesh:
    a = np.asarray(p0, np.float32)
    b = np.asarray(p1, np.float32)
    d = b - a
    if np.linalg.norm(d) < 1e-5:
        d = np.array([0.0, 0.001, 0.0], np.float32)
    ts = np.array([-0.05, 0.0, 0.18, 0.82, 1.0, 1.05], np.float32)
    prof = np.array([0.55, 1.32, 0.85, 0.85, 1.32, 0.55], np.float32) * radius
    pts = a[None, :] + ts[:, None] * d[None, :]
    return tube_mesh(pts, prof, color, opacity, min(sides, 5), category, estimated)


class AnatomicalModels:
    def __init__(self):
        self.skull = self._build_cranium()
        self.facial_bones = self._build_facial_bones()
        self.brain = self._build_brain()
        self.eyes = self._build_eyes()
        self.muscles = self._build_muscles()
        self.jaw = self._build_jaw()
        self.upper_teeth, self.lower_teeth = self._build_teeth()

    @staticmethod
    def _build_cranium() -> list[Mesh]:
        def deform(x, y, z, ux, uy, uz):
            if z > 0 and y > -0.55:
                orbit_l = math.exp(-(((x + 0.36) / 0.24) ** 2 + ((y + 0.39) / 0.20) ** 2))
                orbit_r = math.exp(-(((x - 0.36) / 0.24) ** 2 + ((y + 0.39) / 0.20) ** 2))
                z -= 0.34 * (orbit_l + orbit_r)
                nasal = math.exp(-((x / 0.16) ** 2 + ((y - 0.20) / 0.24) ** 2))
                z -= 0.22 * nasal
            if y < -0.70:
                y -= 0.08 * math.exp(-(x / 0.45) ** 2)
            if math.sqrt(x * x + y * y) > 0.5:
                x *= 1.02
            return x, y, z

        cranium = _sphere(0.0, -0.36, -0.26, 0.94, 0.90, 1.02, 11, 16, deform)
        cranium.color = BONE
        cranium.opacity = 0.30
        cranium.category = "skull"
        cranium.rim = 0.85
        return [cranium]

    @staticmethod
    def _build_facial_bones() -> list[Mesh]:
        meshes: list[Mesh] = []
        for side in (-1, 1):
            brow = [(side * (0.10 + t * 0.60), -0.60 - 0.08 * math.sin(t * math.pi), 0.52 - 0.35 * t * t)
                    for t in np.linspace(0, 1, 8)]
            meshes.append(tube_mesh(brow, np.linspace(0.055, 0.07, 8), BONE, 0.78, 7, "skull"))
            orbit = [(side * 0.36 + 0.23 * math.cos(a), -0.39 + 0.19 * math.sin(a),
                      0.45 + 0.06 * math.cos(a))
                     for a in np.linspace(0, 2 * math.pi, 16)]
            meshes.append(tube_mesh(orbit, np.full(16, 0.048), BONE, 0.85, 7, "skull"))
            arch = [(side * 0.84, -0.10, 0.02), (side * 0.92, -0.02, 0.26),
                    (side * 0.76, 0.08, 0.48), (side * 0.52, 0.14, 0.55)]
            meshes.append(tube_mesh(arch, np.linspace(0.065, 0.05, 4), BONE, 0.82, 7, "skull"))
            cheek = [(side * 0.20, 0.24, 0.56), (side * 0.45, 0.28, 0.50),
                     (side * 0.70, 0.18, 0.42)]
            meshes.append(tube_mesh(cheek, np.linspace(0.055, 0.075, 3), BONE, 0.72, 7, "skull"))
        nose = [(0.0, -0.56, 0.46), (0.0, -0.22, 0.56), (0.0, 0.18, 0.68)]
        meshes.append(tube_mesh(nose, [0.05, 0.055, 0.075], BONE, 0.86, 7, "skull"))
        maxilla = [(side * x, y, z) for side in (-1, 1)
                   for x, y, z in [(0.03, 0.40, 0.52), (0.28, 0.44, 0.48), (0.46, 0.36, 0.39)]]
        arch_pts = [(-0.46, 0.36, 0.39), (-0.28, 0.44, 0.48), (-0.03, 0.40, 0.52),
                    (0.03, 0.40, 0.52), (0.28, 0.44, 0.48), (0.46, 0.36, 0.39)]
        meshes.append(tube_mesh(arch_pts, np.full(6, 0.075), BONE, 0.78, 7, "skull"))
        return meshes

    @staticmethod
    def _build_brain() -> list[Mesh]:
        meshes = []
        for side in (-1, 1):
            def gyri(x, y, z, ux, uy, uz, s=side):
                fold = 0.028 * math.sin(y * 15 + s * 0.7) * math.cos(z * 13) + \
                       0.018 * math.sin(x * 19 + z * 11)
                return x + ux * fold, y + uy * fold, z + uz * fold

            hemi = _sphere(side * 0.34, -0.42, -0.30, 0.40, 0.62, 0.72, 10, 14, gyri)
            hemi.color = BRAIN
            hemi.opacity = 0.42
            hemi.category = "brain"
            hemi.rim = 0.70
            meshes.append(hemi)
        cereb = _sphere(0.0, 0.20, -0.65, 0.44, 0.22, 0.30, 7, 11)
        cereb.color = BRAIN
        cereb.opacity = 0.50
        cereb.category = "brain"
        meshes.append(cereb)
        stem = [(0.0, 0.22, -0.55), (0.0, 0.50, -0.52), (0.0, 0.80, -0.48)]
        meshes.append(tube_mesh(stem, [0.12, 0.10, 0.085], BRAIN, 0.52, 8, "brain"))
        return meshes

    @staticmethod
    def _build_eyes() -> list[Mesh]:
        meshes = []
        for side in (-1, 1):
            globe = _sphere(side * 0.36, -0.39, 0.38, 0.20, 0.20, 0.20, 7, 10)
            globe.color = EYE
            globe.opacity = 0.75
            globe.category = "eye"
            meshes.append(globe)
            iris = _sphere(side * 0.36, -0.39, 0.57, 0.085, 0.085, 0.035, 5, 8)
            iris.color = (0.55, 0.90, 1.00)
            iris.opacity = 0.85
            iris.category = "eye"
            meshes.append(iris)
            nerve = [(side * 0.36, -0.39, 0.18), (side * 0.24, -0.34, -0.12), (0.0, -0.28, -0.36)]
            meshes.append(tube_mesh(nerve, [0.045, 0.04, 0.06], EYE, 0.62, 7, "eye"))
        return meshes

    @staticmethod
    def _build_muscles() -> list[Mesh]:
        meshes = []
        frontalis = [(x, -0.88 + 0.06 * math.sin((x + 0.7) * 4), 0.55 - 0.22 * abs(x))
                     for x in np.linspace(-0.65, 0.65, 10)]
        meshes.append(tube_mesh(frontalis, np.full(10, 0.09), MUSCLE, 0.34, 6, "muscle", True))
        for side in (-1, 1):
            temp = [(side * 0.70, -0.72, 0.22), (side * 0.82, -0.36, 0.10),
                    (side * 0.74, 0.02, 0.35)]
            meshes.append(tube_mesh(temp, [0.07, 0.12, 0.07], MUSCLE, 0.38, 6, "muscle", True))
            orb = [(side * 0.36 + 0.26 * math.cos(a), -0.39 + 0.21 * math.sin(a), 0.52)
                   for a in np.linspace(0, 2 * math.pi, 14)]
            meshes.append(tube_mesh(orb, np.full(14, 0.055), MUSCLE, 0.40, 6, "muscle", True))
            zyg = [(side * 0.60, 0.06, 0.46), (side * 0.44, 0.36, 0.50),
                   (side * 0.26, 0.62, 0.52)]
            meshes.append(tube_mesh(zyg, [0.07, 0.065, 0.045], MUSCLE, 0.42, 6, "muscle", True))
            mass = [(side * 0.70, 0.06, 0.34), (side * 0.68, 0.42, 0.28),
                    (side * 0.58, 0.70, 0.20)]
            meshes.append(tube_mesh(mass, [0.09, 0.11, 0.08], MUSCLE, 0.40, 6, "muscle", True))
            bucc = [(side * 0.62, 0.38, 0.40), (side * 0.40, 0.56, 0.50),
                    (side * 0.20, 0.66, 0.52)]
            meshes.append(tube_mesh(bucc, [0.07, 0.08, 0.06], MUSCLE, 0.36, 6, "muscle", True))
        lips = [(0.24 * math.cos(a), 0.68 + 0.11 * math.sin(a), 0.55)
                for a in np.linspace(0, 2 * math.pi, 16)]
        meshes.append(tube_mesh(lips, np.full(16, 0.055), MUSCLE, 0.42, 6, "muscle", True))
        return meshes

    @staticmethod
    def _build_jaw() -> Mesh:
        left = [(-0.68, -0.10, -0.22), (-0.66, 0.20, -0.20), (-0.62, 0.62, -0.10),
                (-0.48, 0.88, 0.10), (-0.26, 1.03, 0.28), (0.0, 1.08, 0.36)]
        pts = [(-x, y, z) for x, y, z in reversed(left[:-1])] + left
        radii = [0.07, 0.07, 0.075, 0.085, 0.09, 0.095, 0.095, 0.09, 0.085, 0.075, 0.07]
        v, f = _tube(pts, radii, 6)
        return Mesh(v, f, BONE, 0.90, "jaw", False, 0.65)

    @staticmethod
    def _build_teeth() -> tuple[Mesh, Mesh]:
        def arch(y_base: float, z_base: float, upper: bool) -> Mesh:
            verts_all = []
            faces_all = []
            for i in range(12):
                t = (i - 5.5) / 5.5
                x = t * 0.42
                y = y_base + 0.06 * t * t
                z = z_base - 0.14 * t * t
                h = 0.075 * (1.0 - 0.25 * abs(t))
                w = 0.030
                m = _sphere(x, y, z, w, h, 0.032, 4, 6)
                off = len(verts_all)
                verts_all.append(m.verts)
                faces_all.append(m.faces + off)
            return Mesh(np.vstack(verts_all), np.vstack(faces_all), TEETH, 0.90, "teeth", False, 0.45)

        return arch(0.56, 0.50, True), arch(0.72, 0.48, False)

    @staticmethod
    def rotate_jaw(verts: np.ndarray, jaw_open: float) -> np.ndarray:
        angle = float(np.clip(jaw_open, 0.0, 1.0)) * JAW_MAX_ANGLE
        if angle < 1e-4:
            return verts
        p = verts - JAW_HINGE
        c, s = math.cos(angle), math.sin(angle)
        x = p[:, 0]
        y = c * p[:, 1] + s * p[:, 2]
        z = -s * p[:, 1] + c * p[:, 2]
        out = np.empty_like(p)
        out[:, 0] = x
        out[:, 1] = y
        out[:, 2] = z
        return out + JAW_HINGE

    def head_meshes(self, jaw_open: float) -> list[Mesh]:
        jaw = replace(self.jaw, verts=self.rotate_jaw(self.jaw.verts, jaw_open))
        lower = replace(self.lower_teeth, verts=self.rotate_jaw(self.lower_teeth.verts, jaw_open))
        return self.skull + self.facial_bones + self.brain + self.eyes + self.muscles + [jaw, self.upper_teeth, lower]


def merge_meshes(meshes: list[Mesh]) -> list[Mesh]:
    groups: dict[tuple, list[Mesh]] = {}
    for m in meshes:
        key = (m.category, m.estimated, m.color, round(m.opacity, 3), m.rim)
        groups.setdefault(key, []).append(m)
    merged = []
    for ms in groups.values():
        if len(ms) == 1:
            merged.append(ms[0])
            continue
        verts, faces = [], []
        off = 0
        for m in ms:
            verts.append(m.verts)
            faces.append(m.faces + off)
            off += len(m.verts)
        a = ms[0]
        merged.append(Mesh(np.vstack(verts), np.vstack(faces), a.color, a.opacity,
                           a.category, a.estimated, a.rim))
    return merged


class HeadProjector:
    def __init__(self, face: FaceState, w: int, h: int, settings: Settings):
        A = face.affine.astype(np.float32)
        self.center = A @ np.array([0.50 * w, 0.52 * h, 1.0], dtype=np.float32)
        L = A[:, :2]
        self.metric = 0.30 * w
        self.L = (L @ np.array([[0.26 / 0.30, 0.0], [0.0, 0.34 / 0.30]], dtype=np.float32)).astype(np.float32)
        self.depth_scale = float(np.clip(settings.depth_effect, 0.0, 1.0)) * 1.15 + 0.15
        self.focal = 2.6 * w

        lm = face.landmarks
        eye_l, eye_r = lm[33], lm[263]
        eye_mid = 0.5 * (eye_l + eye_r)
        eye_dist = max(0.03, float(np.linalg.norm(eye_r[:2] - eye_l[:2])))
        face_h = max(0.06, float(lm[152, 1] - lm[10, 1]))

        yaw_shift = float(np.clip((lm[1, 0] - eye_mid[0]) / eye_dist, -0.75, 0.75))
        pitch_shift = float(np.clip((lm[1, 1] - eye_mid[1]) / face_h - 0.45, -0.55, 0.55))
        if abs(yaw_shift) < 0.04:
            yaw_shift = float(np.clip(math.sin(math.radians(face.yaw)) * 0.55, -0.6, 0.6))
        if abs(pitch_shift) < 0.04:
            pitch_shift = float(np.clip(math.sin(math.radians(face.pitch)) * 0.35, -0.4, 0.4))

        ay = math.asin(max(-0.85, min(0.85, yaw_shift * self.depth_scale)))
        ax = math.asin(max(-0.55, min(0.55, pitch_shift * self.depth_scale)))
        cy, sy = math.cos(ay), math.sin(ay)
        cx, sx = math.cos(ax), math.sin(ax)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]], dtype=np.float32)
        self.R = Rx @ Ry
        scale = settings.overlay_size * (1.0 + 0.25 * settings.pos_z)
        self.sx, self.sy = scale * settings.width, scale * settings.height
        self.off = np.array([settings.pos_x * w * 0.5, settings.pos_y * h * 0.5], dtype=np.float32)

    def project(self, verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = (self.R @ (verts * self.metric).T).T
        z = p[:, 2] * self.depth_scale
        persp = self.focal / np.maximum(0.35 * self.focal, self.focal - z)
        xy = (self.L @ p[:, :2].T).T * persp[:, None]
        xy[:, 0] = self.center[0] + (xy[:, 0] - self.center[0]) * self.sx + self.off[0]
        xy[:, 1] = self.center[1] + (xy[:, 1] - self.center[1]) * self.sy + self.off[1]
        return xy, z

    def rotate_only(self, verts: np.ndarray) -> np.ndarray:
        return (self.R @ (verts * self.metric).T).T


LIGHT = np.array([0.25, -0.45, 0.86], dtype=np.float32)
LIGHT /= np.linalg.norm(LIGHT)
SHADE_LEVELS = np.linspace(0.35, 1.15, 5, dtype=np.float32)


def render_meshes(
    meshes: list[Mesh],
    projector: HeadProjector,
    size: tuple[int, int],
    solid: bool,
    global_opacity: float,
) -> tuple[np.ndarray, np.ndarray]:
    sw, sh = size
    color_buf = np.zeros((sh, sw, 3), dtype=np.uint8)
    alpha_buf = np.zeros((sh, sw), dtype=np.uint8)

    for mesh in meshes:
        if len(mesh.faces) == 0:
            continue
        xy, _ = projector.project(mesh.verts)
        rot = projector.rotate_only(mesh.verts)
        f = mesh.faces
        v0, v1, v2 = rot[f[:, 0]], rot[f[:, 1]], rot[f[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        nl = np.linalg.norm(n, axis=1) + 1e-6
        n /= nl[:, None]
        diffuse = np.clip(n @ LIGHT, 0.0, 1.0)
        rim = np.clip(1.0 - np.abs(n[:, 2]), 0.0, 1.0) * mesh.rim
        shade = 0.42 + 0.55 * diffuse + 0.35 * rim
        depth = (xy[f[:, 0], 0] * 0 + rot[f[:, 0], 2] + rot[f[:, 1], 2] + rot[f[:, 2], 2]) / 3.0
        ntri = len(depth)
        levels = np.clip(np.searchsorted(SHADE_LEVELS, shade), 0, len(SHADE_LEVELS) - 1).astype(np.int32)
        order_d = np.argsort(depth)
        band = np.empty(ntri, dtype=np.int32)
        band[order_d] = np.arange(ntri, dtype=np.int32) // 192
        order = np.lexsort((levels, band))
        tri_xy = np.round(xy[f]).astype(np.int32)
        opacity = mesh.opacity * (1.15 if solid else 0.92) * global_opacity
        keys = band[order] * 16 + levels[order]
        starts = np.concatenate(([0], np.flatnonzero(np.diff(keys)) + 1))
        ends = np.concatenate((starts[1:], [ntri]))
        for a, b in zip(starts, ends):
            idx = order[a:b]
            depth_a = float(np.clip(0.65 + 0.35 * (float(depth[idx].mean()) / (projector.metric * 1.5) + 0.5), 0.45, 1.0))
            a_val = int(np.clip(opacity * depth_a * 255, 0, 255))
            s = float(SHADE_LEVELS[levels[idx[0]]])
            col = tuple(int(np.clip(c * s, 0, 1) * 255) for c in mesh.color)
            polys = tri_xy[idx]
            cv2.fillPoly(color_buf, polys, col, lineType=cv2.LINE_AA)
            cv2.fillPoly(alpha_buf, polys, a_val, lineType=cv2.LINE_AA)

    return color_buf, alpha_buf


def hand_meshes(hands: list[HandState], settings: Settings) -> list[Mesh]:
    meshes: list[Mesh] = []
    z_scale = 0.35 * (0.4 + settings.depth_effect)
    opacity = float(np.clip(settings.transparency * 0.95, 0.2, 1.0))
    for hand in hands:
        lm = hand.landmarks
        p = np.column_stack([lm[:, 0] * 2.0 - 1.0, lm[:, 1] * 2.0 - 1.0, lm[:, 2] * z_scale]).astype(np.float32)
        wrist = p[0]
        mid_mcp = p[9]
        palm_dir = mid_mcp - wrist
        palm_dir /= max(1e-5, float(np.linalg.norm(palm_dir)))
        lateral = np.cross(palm_dir, np.array([0.0, 0.0, 1.0], np.float32))
        lateral /= max(1e-5, float(np.linalg.norm(lateral)))
        for dx, dy in ((-0.11, 0.02), (-0.05, 0.03), (0.0, 0.035), (0.05, 0.03), (0.11, 0.02),
                       (-0.08, 0.09), (0.0, 0.10), (0.08, 0.09)):
            c = wrist + lateral * dx + palm_dir * dy
            m = _sphere(float(c[0]), float(c[1]), float(c[2]), 0.035, 0.035, 0.030, 4, 6)
            m.color, m.opacity, m.category = BONE, opacity, "hand"
            meshes.append(m)
        chains = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                  (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
        for ci, ch in enumerate(chains):
            start = 1 if ci == 0 else 0
            for j in range(start, len(ch) - 1):
                r = 0.034 if ci == 0 else 0.030 - 0.004 * (j > 0)
                meshes.append(bone_mesh(p[ch[j]], p[ch[j + 1]], r, BONE, opacity, 7, "hand"))
        for a, b in ((5, 9), (9, 13), (13, 17)):
            meshes.append(bone_mesh(p[a], p[b], 0.026, BONE, opacity * 0.75, 6, "hand"))
    return meshes


BODY_CONNECTIONS = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (15, 17), (15, 19),
    (12, 14), (14, 16), (16, 18), (16, 20),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
)


def body_meshes(pose: PoseState, settings: Settings) -> list[Mesh]:
    lm = pose.landmarks
    vis = pose.visibility
    p = lm[:, :3].copy()
    p[:, 0] = p[:, 0] * 2.0 - 1.0
    p[:, 1] = p[:, 1] * 2.0 - 1.0
    p[:, 2] *= 0.4
    opacity = float(np.clip(settings.transparency * 0.95, 0.2, 1.0))

    meshes: list[Mesh] = []
    for a, b in BODY_CONNECTIONS:
        if a >= len(p) or b >= len(p) or min(vis[a], vis[b]) < 0.35:
            continue
        radius = 0.045 if a in (11, 12, 23, 24) else 0.032
        meshes.append(bone_mesh(p[a], p[b], radius, BODY_BONE, opacity, 6, "body"))

    for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32):
        if idx < len(p) and vis[idx] > 0.35:
            m = _sphere(float(p[idx, 0]), float(p[idx, 1]), float(p[idx, 2]), 0.042, 0.042, 0.042, 4, 6)
            m.color, m.opacity, m.category = (0.75, 0.95, 1.00), opacity, "body"
            meshes.append(m)

    if all(i < len(p) for i in (11, 12, 23, 24)) and min(vis[11], vis[12], vis[23], vis[24]) > 0.4:
        sh_l, sh_r, hip_l, hip_r = p[11], p[12], p[23], p[24]
        mid_sh = 0.5 * (sh_l + sh_r)
        mid_hip = 0.5 * (hip_l + hip_r)
        estimated_op = opacity * 0.48
        spine = [mid_hip + (mid_sh - mid_hip) * t + np.array([0, 0, 0.05 * math.sin(t * math.pi)], np.float32)
                 for t in np.linspace(0, 1, 9)]
        meshes.append(tube_mesh(spine, np.linspace(0.035, 0.045, 9), ESTIMATED, estimated_op,
                                6, "body", True))
        for t in np.linspace(0.20, 0.80, 5):
            center = mid_hip + (mid_sh - mid_hip) * t
            width = 0.5 * np.linalg.norm(sh_r - sh_l) * (0.75 + 0.25 * math.sin(t * math.pi))
            rib = [(float(center[0] + width * math.cos(a)), float(center[1] - 0.045 * math.sin(a)),
                    float(center[2] + 0.12 * math.sin(a)))
                   for a in np.linspace(0, math.pi, 7)]
            meshes.append(tube_mesh(rib, np.full(7, 0.016), ESTIMATED, estimated_op * 0.8,
                                    4, "body", True))
        pelvis = [hip_l, mid_hip + np.array([0, 0.06, 0.03], np.float32), hip_r]
        meshes.append(tube_mesh(pelvis, [0.04, 0.055, 0.04], ESTIMATED, estimated_op, 6, "body", True))
    return meshes


class LandmarkProjector:
    def __init__(self, w: int, h: int, settings: Settings):
        self.w, self.h = w, h
        self.metric = 1.0
        scale = settings.overlay_size * (1.0 + 0.25 * settings.pos_z)
        self.sx, self.sy = scale * settings.width, scale * settings.height
        cx, cy = w * 0.5, h * 0.5
        self.off = np.array([settings.pos_x * w * 0.5, settings.pos_y * h * 0.5], np.float32)
        self.center = np.array([cx, cy], np.float32)

    def project(self, verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.empty((len(verts), 2), dtype=np.float32)
        xy[:, 0] = (verts[:, 0] + 1.0) * 0.5 * self.w
        xy[:, 1] = (verts[:, 1] + 1.0) * 0.5 * self.h
        xy = self.center + (xy - self.center) * np.array([self.sx, self.sy], np.float32) + self.off
        return xy, verts[:, 2]

    def rotate_only(self, verts: np.ndarray) -> np.ndarray:
        return verts
