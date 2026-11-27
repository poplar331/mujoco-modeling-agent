"""Generate high-detail procedural STL meshes and PNG textures for mujoco_modeling_agent."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = ROOT / "assets" / "mjcf" / "meshes"
TEX_DIR = ROOT / "assets" / "mjcf" / "textures"


# ---------------------------------------------------------------------------
# Minimal watertight mesh builder & binary STL writer
# ---------------------------------------------------------------------------

class MeshBuilder:
    def __init__(self) -> None:
        self.tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def add_tri(self, a: Iterable[float], b: Iterable[float], c: Iterable[float]) -> None:
        va = np.asarray(a, dtype=np.float64)
        vb = np.asarray(b, dtype=np.float64)
        vc = np.asarray(c, dtype=np.float64)
        if np.linalg.norm(np.cross(vb - va, vc - va)) > 1e-14:
            self.tris.append((va, vb, vc))

    def add_quad(self, a: Iterable[float], b: Iterable[float], c: Iterable[float], d: Iterable[float]) -> None:
        # CCW when viewed from outside: (a, b, c) and (a, c, d)
        self.add_tri(a, b, c)
        self.add_tri(a, c, d)

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
    ) -> None:
        """Add an axis-aligned box centered at (cx, cy, cz) with half-sizes (sx, sy, sz)."""
        x0, x1 = cx - sx, cx + sx
        y0, y1 = cy - sy, cy + sy
        z0, z1 = cz - sz, cz + sz
        p000 = (x0, y0, z0)
        p100 = (x1, y0, z0)
        p110 = (x1, y1, z0)
        p010 = (x0, y1, z0)
        p001 = (x0, y0, z1)
        p101 = (x1, y0, z1)
        p111 = (x1, y1, z1)
        p011 = (x0, y1, z1)
        # +Z, -Z, +X, -X, +Y, -Y (outward CCW)
        self.add_quad(p001, p101, p111, p011)
        self.add_quad(p000, p010, p110, p100)
        self.add_quad(p100, p110, p111, p101)
        self.add_quad(p000, p001, p011, p010)
        self.add_quad(p010, p011, p111, p110)
        self.add_quad(p000, p100, p101, p001)

    def add_prism(self, poly_xy: list[tuple[float, float]], z0: float, z1: float) -> None:
        """Extrude a CCW 2D polygon from z0 to z1 with outward normals."""
        n = len(poly_xy)
        assert n >= 3
        # Compute centroid for fan triangulation (safe for convex/star polygons)
        cx = sum(p[0] for p in poly_xy) / n
        cy = sum(p[1] for p in poly_xy) / n
        # Ensure CCW
        area = 0.0
        for i in range(n):
            x1, y1 = poly_xy[i]
            x2, y2 = poly_xy[(i + 1) % n]
            area += x1 * y2 - x2 * y1
        if area < 0:
            poly_xy = list(reversed(poly_xy))

        top_c = (cx, cy, z1)
        bot_c = (cx, cy, z0)
        for i in range(n):
            x1, y1 = poly_xy[i]
            x2, y2 = poly_xy[(i + 1) % n]
            # Top (+Z)
            self.add_tri(top_c, (x1, y1, z1), (x2, y2, z1))
            # Bottom (-Z)
            self.add_tri(bot_c, (x2, y2, z0), (x1, y1, z0))
            # Side
            self.add_quad((x1, y1, z0), (x2, y2, z0), (x2, y2, z1), (x1, y1, z1))

    def add_revolved_profile(
        self,
        profile_rz: list[tuple[float, float]],
        axis: str = "z",
        segments: int = 48,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Revolve a profile [(r, h), ...] from bottom to top around axis ('x', 'y', 'z')."""
        cx, cy, cz = center

        def to_xyz(r: float, h: float, theta: float) -> tuple[float, float, float]:
            c, s = math.cos(theta), math.sin(theta)
            if axis == "z":
                return (cx + r * c, cy + r * s, cz + h)
            elif axis == "y":
                # Right-handed: x = r*cos, z = -r*sin, y = h
                return (cx + r * c, cy + h, cz - r * s)
            elif axis == "x":
                return (cx + h, cy + r * c, cz + r * s)
            raise ValueError(axis)

        angles = [2.0 * math.pi * i / segments for i in range(segments)]
        for k in range(len(profile_rz) - 1):
            r0, h0 = profile_rz[k]
            r1, h1 = profile_rz[k + 1]
            if r0 < 1e-7 and r1 < 1e-7:
                continue
            for i in range(segments):
                t0 = angles[i]
                t1 = angles[(i + 1) % segments]
                if r0 < 1e-7:
                    # Bottom cap fan or cone tip
                    p0 = to_xyz(0.0, h0, 0.0)
                    p1 = to_xyz(r1, h1, t0)
                    p2 = to_xyz(r1, h1, t1)
                    self.add_tri(p0, p2, p1)
                elif r1 < 1e-7:
                    p0 = to_xyz(r0, h0, t0)
                    p1 = to_xyz(r0, h0, t1)
                    p2 = to_xyz(0.0, h1, 0.0)
                    self.add_tri(p0, p1, p2)
                else:
                    p00 = to_xyz(r0, h0, t0)
                    p10 = to_xyz(r0, h0, t1)
                    p11 = to_xyz(r1, h1, t1)
                    p01 = to_xyz(r1, h1, t0)
                    self.add_quad(p00, p10, p11, p01)

    def add_cylinder(
        self,
        radius: float,
        half_len: float,
        axis: str = "z",
        segments: int = 32,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        prof = [
            (0.0, -half_len),
            (radius, -half_len),
            (radius, half_len),
            (0.0, half_len),
        ]
        self.add_revolved_profile(prof, axis=axis, segments=segments, center=center)

    def add_tube(
        self,
        r_inner: float,
        r_outer: float,
        half_len: float,
        axis: str = "z",
        segments: int = 36,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        prof = [
            (r_inner, -half_len),
            (r_outer, -half_len),
            (r_outer, half_len),
            (r_inner, half_len),
            (r_inner, -half_len),
        ]
        self.add_revolved_profile(prof, axis=axis, segments=segments, center=center)

    def write_stl(self, path: Path, header_text: str = "mujoco_modeling_agent") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\0")
        with path.open("wb") as f:
            f.write(header)
            f.write(struct.pack("<I", len(self.tris)))
            for a, b, c in self.tris:
                n = np.cross(b - a, c - a)
                norm = np.linalg.norm(n)
                if norm > 1e-14:
                    n = n / norm
                else:
                    n = np.array([0.0, 0.0, 1.0])
                f.write(
                    struct.pack(
                        "<12fH",
                        float(n[0]), float(n[1]), float(n[2]),
                        float(a[0]), float(a[1]), float(a[2]),
                        float(b[0]), float(b[1]), float(b[2]),
                        float(c[0]), float(c[1]), float(c[2]),
                        0,
                    )
                )


def chamfered_octagon_xy(hx: float, hy: float, c_front: float, c_rear: float) -> list[tuple[float, float]]:
    return [
        (hx - c_front, -hy),
        (hx, -hy + c_front),
        (hx, hy - c_front),
        (hx - c_front, hy),
        (-hx + c_rear, hy),
        (-hx, hy - c_rear),
        (-hx, -hy + c_rear),
        (-hx + c_rear, -hy),
    ]


# ---------------------------------------------------------------------------
# Build all STL meshes
# ---------------------------------------------------------------------------

def build_meshes() -> None:
    # 1. chassis_lower & chassis_upper (0.22m x 0.18m footprint, front <= 0.110m)
    mb = MeshBuilder()
    poly_lower = chamfered_octagon_xy(0.109, 0.088, 0.024, 0.020)
    mb.add_prism(poly_lower, -0.012, -0.005)
    # Side skirt ribs
    mb.add_box(0.0, 0.083, -0.003, 0.068, 0.004, 0.004)
    mb.add_box(0.0, -0.083, -0.003, 0.068, 0.004, 0.004)
    mb.write_stl(MESH_DIR / "chassis_lower.stl", "chassis_lower")

    mb = MeshBuilder()
    poly_upper = chamfered_octagon_xy(0.107, 0.086, 0.024, 0.020)
    mb.add_prism(poly_upper, 0.036, 0.043)
    # Recessed decorative trim border on upper deck
    mb.add_box(0.038, 0.0, 0.044, 0.034, 0.034, 0.0015)
    mb.write_stl(MESH_DIR / "chassis_upper.stl", "chassis_upper")

    # 2. Bumpers: front left/right split so y in [-0.03, 0.03] is open for ToF
    mb = MeshBuilder()
    mb.add_box(-0.108, 0.0, 0.006, 0.004, 0.068, 0.007)
    mb.add_box(-0.095, 0.075, 0.006, 0.014, 0.005, 0.007)
    mb.add_box(-0.095, -0.075, 0.006, 0.014, 0.005, 0.007)
    mb.write_stl(MESH_DIR / "chassis_bumper_rear.stl", "chassis_bumper_rear")

    for sign, name in ((1.0, "chassis_bumper_front_left.stl"), (-1.0, "chassis_bumper_front_right.stl")):
        mb = MeshBuilder()
        mb.add_box(0.108, sign * 0.056, 0.006, 0.003, 0.022, 0.007)
        mb.add_box(0.094, sign * 0.080, 0.006, 0.014, 0.004, 0.007)
        mb.write_stl(MESH_DIR / name, name)

    # 3. Wheel tire + 5-spoke rim (Y-axis rotation, radius 0.035m, width 0.020m)
    mb = MeshBuilder()
    tire_prof = [
        (0.022, -0.010),
        (0.033, -0.010),
        (0.0348, -0.0075),
        (0.0348, 0.0075),
        (0.033, 0.010),
        (0.022, 0.010),
        (0.022, -0.010),
    ]
    mb.add_revolved_profile(tire_prof, axis="y", segments=48)
    # 24 radial tread lugs
    for i in range(24):
        ang = 2.0 * math.pi * i / 24.0
        ca, sa = math.cos(ang), math.sin(ang)
        r_in, r_out = 0.0344, 0.0351
        w = 0.0018
        y0, y1 = -0.0075, 0.0075
        # Tangential vector (-sa, 0, ca)
        tx, tz = -sa * w, ca * w
        p0 = (r_in * ca - tx, y0, r_in * sa - tz)
        p1 = (r_in * ca + tx, y0, r_in * sa + tz)
        p2 = (r_out * ca + tx, y0, r_out * sa + tz)
        p3 = (r_out * ca - tx, y0, r_out * sa - tz)
        q0 = (r_in * ca - tx, y1, r_in * sa - tz)
        q1 = (r_in * ca + tx, y1, r_in * sa + tz)
        q2 = (r_out * ca + tx, y1, r_out * sa + tz)
        q3 = (r_out * ca - tx, y1, r_out * sa - tz)
        mb.add_quad(p0, p1, p2, p3)
        mb.add_quad(q0, q3, q2, q1)
        mb.add_quad(p3, p2, q2, q3)
        mb.add_quad(p0, q0, q1, p1)
        mb.add_quad(p1, p2, q2, q1)
        mb.add_quad(p0, p3, q3, q0)
    mb.write_stl(MESH_DIR / "wheel_tire.stl", "wheel_tire")

    mb = MeshBuilder()
    # Outer rim barrel + inner hub
    mb.add_tube(0.020, 0.023, 0.0085, axis="y", segments=36)
    mb.add_cylinder(0.0085, 0.0095, axis="y", segments=24)
    # 5 spokes
    for i in range(5):
        ang = 2.0 * math.pi * i / 5.0
        ca, sa = math.cos(ang), math.sin(ang)
        tx, tz = -sa * 0.0022, ca * 0.0022
        r0, r1 = 0.007, 0.021
        y0, y1 = -0.005, 0.005
        p0 = (r0 * ca - tx, y0, r0 * sa - tz)
        p1 = (r0 * ca + tx, y0, r0 * sa + tz)
        p2 = (r1 * ca + tx, y0, r1 * sa + tz)
        p3 = (r1 * ca - tx, y0, r1 * sa - tz)
        q0 = (r0 * ca - tx, y1, r0 * sa - tz)
        q1 = (r0 * ca + tx, y1, r0 * sa + tz)
        q2 = (r1 * ca + tx, y1, r1 * sa + tz)
        q3 = (r1 * ca - tx, y1, r1 * sa - tz)
        mb.add_quad(p0, p1, p2, p3)
        mb.add_quad(q0, q3, q2, q1)
        mb.add_quad(p3, p2, q2, q3)
        mb.add_quad(p0, q0, q1, p1)
        mb.add_quad(p1, p2, q2, q1)
        mb.add_quad(p0, p3, q3, q0)
    mb.write_stl(MESH_DIR / "wheel_rim.stl", "wheel_rim")

    # 4. STS3215-style bus servo body (centered at output axis Y=0)
    mb = MeshBuilder()
    # Main body shifted slightly along -Z
    mb.add_box(0.0, 0.0, -0.008, 0.011, 0.015, 0.017)
    # Mounting ears
    mb.add_box(0.0, 0.0, 0.001, 0.016, 0.015, 0.002)
    # Output horn boss along Y
    mb.add_cylinder(0.010, 0.017, axis="y", segments=24, center=(0.0, 0.0, 0.0))
    mb.write_stl(MESH_DIR / "servo_sts3215.stl", "servo_sts3215")

    # 5. CNC dual-plate arm links (L2=0.120, L3=0.110 along +Z)
    for length, fname in ((0.120, "arm_link_upper.stl"), (0.110, "arm_link_forearm.stl")):
        mb = MeshBuilder()
        # Left & right side plates (with chamfered ends and stepped bridge)
        for sy in (-0.015, 0.015):
            mb.add_box(0.0, sy, length * 0.5, 0.010, 0.0022, length * 0.5 + 0.006)
            # End bearing bosses
            mb.add_cylinder(0.012, 0.003, axis="y", segments=24, center=(0.0, sy, 0.0))
            mb.add_cylinder(0.012, 0.003, axis="y", segments=24, center=(0.0, sy, length))
        # Structural cross-ribs (lightweight truss feel)
        for frac in (0.28, 0.50, 0.72):
            mb.add_box(0.0, 0.0, length * frac, 0.007, 0.013, 0.004)
        mb.write_stl(MESH_DIR / fname, fname)

    # 6. Wrist bracket + parallel linear rail housing
    mb = MeshBuilder()
    mb.add_box(0.0, 0.0, 0.022, 0.012, 0.022, 0.014)
    mb.add_box(0.0, 0.0, 0.042, 0.013, 0.036, 0.006)
    mb.add_cylinder(0.010, 0.018, axis="y", segments=20, center=(0.0, 0.0, 0.0))
    mb.write_stl(MESH_DIR / "wrist_bracket.stl", "wrist_bracket")

    # 7. L-shaped CNC gripper fingers (strictly outside inner contact plane y=0, no coplanar overlap)
    for sign, fname in ((1.0, "gripper_finger_left.stl"), (-1.0, "gripper_finger_right.stl")):
        mb = MeshBuilder()
        # Upper slider carriage (z=0.044..0.054)
        mb.add_box(0.0, sign * 0.006, 0.049, 0.0102, 0.0055, 0.005)
        # Vertical finger blade (z=0.054..0.081, non-overlapping z)
        mb.add_box(0.0, sign * 0.0045, 0.0675, 0.0092, 0.0038, 0.0135)
        # Outer stiffening rib (clearly proud of blade)
        mb.add_box(0.0, sign * 0.0095, 0.065, 0.0048, 0.0014, 0.0105)
        mb.write_stl(MESH_DIR / fname, fname)

    # 8. Chamfered industrial cube (half-size 0.019m)
    mb = MeshBuilder()
    c_oct = chamfered_octagon_xy(0.0188, 0.0188, 0.0032, 0.0032)
    mb.add_prism(c_oct, -0.0165, 0.0165)
    c_cap = chamfered_octagon_xy(0.0155, 0.0155, 0.0025, 0.0025)
    mb.add_prism(c_cap, 0.0165, 0.0189)
    mb.add_prism(c_cap, -0.0189, -0.0165)
    mb.write_stl(MESH_DIR / "cube_chamfered.stl", "cube_chamfered")

    # 9. Industrial canister cylinder (r=0.018m, half-height=0.022m)
    mb = MeshBuilder()
    can_prof = [
        (0.0, -0.0219),
        (0.0155, -0.0219),
        (0.0178, -0.0190),
        (0.0178, -0.005),
        (0.0166, -0.003),
        (0.0166, 0.003),
        (0.0178, 0.005),
        (0.0178, 0.0175),
        (0.0152, 0.0205),
        (0.0125, 0.0205),
        (0.0125, 0.0219),
        (0.0, 0.0219),
    ]
    mb.add_revolved_profile(can_prof, axis="z", segments=40)
    mb.write_stl(MESH_DIR / "cylinder_canister.stl", "cylinder_canister")

    # 10. Obstacle industrial crate (strictly inside 0.099 x 0.199 x 0.139 m, zero coplanar overlap)
    mb = MeshBuilder()
    mb.add_box(0.0, 0.0, 0.0, 0.043, 0.091, 0.063)
    # Corner frame posts (proud of core box)
    for sx in (-0.0445, 0.0445):
        for sy in (-0.0935, 0.0935):
            mb.add_box(sx, sy, 0.0, 0.0045, 0.0055, 0.068)
    # Top & bottom rim rails
    for sz in (-0.0655, 0.0655):
        mb.add_box(0.0, 0.0935, sz, 0.047, 0.0045, 0.0035)
        mb.add_box(0.0, -0.0935, sz, 0.047, 0.0045, 0.0035)
        mb.add_box(0.0445, 0.0, sz, 0.0045, 0.095, 0.0035)
        mb.add_box(-0.0445, 0.0, sz, 0.0045, 0.095, 0.0035)
    mb.write_stl(MESH_DIR / "obstacle_crate.stl", "obstacle_crate")


# ---------------------------------------------------------------------------
# Build procedural high-res PNG textures
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def build_textures() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # 1. lab_desk_grid.png (1024x1024) - anti-glare matte engineering mat
    img = Image.new("RGB", (1024, 1024), (206, 213, 222))
    # Subtle micro-grain
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, size=(1024, 1024, 1), dtype=np.int16)
    arr = np.clip(np.array(img, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    # Minor 32px grid, major 128px grid
    for p in range(0, 1024, 32):
        color = (156, 168, 184) if p % 128 == 0 else (188, 197, 208)
        width = 3 if p % 128 == 0 else 1
        draw.line([(p, 0), (p, 1024)], fill=color, width=width)
        draw.line([(0, p), (1024, p)], fill=color, width=width)
    # Crosshairs at major intersections
    for x in range(128, 1024, 128):
        for y in range(128, 1024, 128):
            draw.line([(x - 10, y), (x + 10, y)], fill=(128, 142, 160), width=2)
            draw.line([(x, y - 10), (x, y + 10)], fill=(128, 142, 160), width=2)
    img.save(TEX_DIR / "lab_desk_grid.png")

    # 2. carbon_fiber.png (512x512)
    cf = Image.new("RGB", (512, 512), (28, 32, 38))
    cd = ImageDraw.Draw(cf)
    step = 16
    for y in range(0, 512, step):
        for x in range(0, 512, step):
            if ((x // step) + (y // step)) % 2 == 0:
                cd.rectangle([x, y, x + step - 2, y + step - 2], fill=(44, 50, 58))
            else:
                cd.rectangle([x + 1, y + 1, x + step - 1, y + step - 1], fill=(22, 25, 30))
    cf.save(TEX_DIR / "carbon_fiber.png")

    # 3. battery_3s_label.png (512x512)
    bat = Image.new("RGB", (512, 512), (26, 82, 168))
    bd = ImageDraw.Draw(bat)
    bd.rectangle([20, 20, 492, 492], outline=(110, 180, 255), width=6)
    bd.rectangle([36, 48, 476, 130], fill=(18, 52, 112))
    f_big = _load_font(44)
    f_mid = _load_font(30)
    bd.text((60, 66), "3S Li-Ion BMS", fill=(255, 210, 80), font=f_big)
    bd.text((54, 175), "11.1 V  |  2200 mAh", fill=(245, 248, 255), font=f_mid)
    bd.text((54, 235), "24.42 Wh  |  3S1P", fill=(210, 232, 255), font=f_mid)
    bd.rectangle([54, 320, 458, 420], fill=(16, 46, 98), outline=(90, 165, 240), width=3)
    bd.text((76, 352), "MINI MOBILE ARM", fill=(160, 220, 255), font=f_mid)
    bat.save(TEX_DIR / "battery_3s_label.png")

    # 4. hazard_stripes.png (512x512)
    haz = Image.new("RGB", (512, 512), (235, 175, 20))
    hd = ImageDraw.Draw(haz)
    for offset in range(-512, 1024, 64):
        pts = [(offset, 0), (offset + 32, 0), (offset - 480, 512), (offset - 512, 512)]
        hd.polygon(pts, fill=(32, 34, 38))
    haz.save(TEX_DIR / "hazard_stripes.png")

    # 5. pad_home.png (512x512)
    ph = Image.new("RGB", (512, 512), (206, 214, 224))
    pd = ImageDraw.Draw(ph)
    pd.rectangle([16, 16, 496, 496], outline=(70, 88, 112), width=10)
    pd.ellipse([120, 120, 392, 392], outline=(85, 105, 130), width=6)
    pd.line([(256, 70), (256, 442)], fill=(120, 136, 156), width=3)
    pd.line([(70, 256), (442, 256)], fill=(120, 136, 156), width=3)
    pd.text((178, 34), "HOME", fill=(48, 62, 82), font=_load_font(44))
    ph.save(TEX_DIR / "pad_home.png")

    # 6. pad_blue.png (512x512)
    pb = Image.new("RGB", (512, 512), (48, 116, 214))
    pbd = ImageDraw.Draw(pb)
    pbd.rectangle([14, 14, 498, 498], outline=(200, 230, 255), width=10)
    pbd.rectangle([42, 42, 470, 470], outline=(130, 195, 255), width=4)
    pbd.ellipse([156, 156, 356, 356], outline=(235, 245, 255), width=6)
    pbd.line([(256, 110), (256, 402)], fill=(215, 236, 255), width=4)
    pbd.line([(110, 256), (402, 256)], fill=(215, 236, 255), width=4)
    pbd.text((104, 398), "DROP ZONE", fill=(245, 250, 255), font=_load_font(40))
    pb.save(TEX_DIR / "pad_blue.png")

    # 7. Object textures
    specs = [
        ("cube_red_tex.png", (210, 48, 48), (255, 225, 225), "A-01"),
        ("cube_yellow_tex.png", (230, 178, 28), (255, 248, 210), "B-02"),
        ("cyl_green_tex.png", (38, 162, 78), (225, 255, 235), "C-03"),
    ]
    for fname, bg, fg, code in specs:
        im = Image.new("RGB", (512, 512), bg)
        d = ImageDraw.Draw(im)
        d.rectangle([28, 28, 484, 484], outline=fg, width=10)
        d.rectangle([60, 180, 452, 332], fill=(25, 28, 32))
        d.text((146, 224), code, fill=fg, font=_load_font(64))
        im.save(TEX_DIR / fname)


def main() -> None:
    build_meshes()
    build_textures()
    print(f"Generated meshes in {MESH_DIR}: {len(list(MESH_DIR.glob('*.stl')))} STL files")
    print(f"Generated textures in {TEX_DIR}: {len(list(TEX_DIR.glob('*.png')))} PNG files")


if __name__ == "__main__":
    main()
