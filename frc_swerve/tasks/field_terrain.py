"""FRC field-element test course (IsaacLab terrain generator tiles).

Each tile is a walled square of carpet with a clear spawn area in the middle and field elements
from recent seasons around it, so a randomly driven robot keeps hitting walls, driving over bumps
and ramps, and running into fixed obstacles. Dimensions live in FIELD (inches -> meters below);
sources are in docs/RESULTS.md (field course section).

Tile types: walls (perimeter only), bumps (drive-over terrain), platform (charge-station style
ramp/platform), obstacles (reef / stage / hub style blocks), mixed.
"""

from __future__ import annotations

import math
import os

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGenerator, TerrainGeneratorCfg
from isaaclab.utils.configclass import configclass

IN = 0.0254
FLOOR_THICKNESS = 0.02  # [m]
# layout seed: unset -> a new random course every run (training); set FRC_COURSE_SEED for a fixed
# course so evaluations of different estimators see the same layout (re-read per TerrainGenerator init)
_RNG = np.random.default_rng()


def _reset_course_rng():
    global _RNG
    seed = os.environ.get("FRC_COURSE_SEED")
    _RNG = np.random.default_rng(int(seed) if seed is not None else None)

# --- element dimensions [in], from the official FIRST game manuals (2022-2026) ----------------
FIELD = {
    "wall_height": 20.0,          # guardrail, all seasons
    "wall_thickness": 4.0,
    "cable_height": 0.875,        # 2023 cable protector incl. hook fastener; 45 deg lead-ins
    "cable_width": 7.0,
    "cable_length": 66.0,
    "bump_height": 6.513,         # 2026 BUMP: two ramps meeting at a ridge (~16 deg)
    "bump_depth": 44.4,           # along the driving direction
    "bump_width": 73.0,
    "platform_height": 9.125,     # 2023 CHARGE STATION top when level (modeled level/static)
    "platform_depth": 48.0,
    "platform_width": 96.0,
    "platform_ramp": 12.5,        # 15.125 in ramps at ~34 deg -> 12.5 in horizontal run
    "lip_height": 0.25,           # 2026 TOWER BASE steel plate edge
    "lip_width": 39.0,
    "lip_depth": 45.18,
    "reef_flat_to_flat": 65.5,    # 2025 REEF (manual does not say flats vs corners)
    "post_size": 12.0,            # 2022/2024 hangar / stage 12 in truss legs
    "hub_size": 47.0,             # 2026 HUB footprint
}


# render colors (face colors, applied by apply_field_colors; physics unaffected). Carpet, polycarbonate
# wall and steel/aluminum are field-like; the cable protector, BUMP, platform and reef colors are
# picked for contrast against the carpet (not taken from the game manuals).
COLORS = {
    "carpet": (74, 77, 80), "wall": (196, 214, 226), "cable": (226, 184, 38), "bump": (52, 150, 88),
    "lip": (150, 154, 160), "platform": (178, 182, 188), "reef": (128, 64, 168), "hub": (214, 214, 220),
    "post": (186, 189, 194),
}
LAST_TERRAIN_MESH = None  # merged, colored mesh of the last generated course (for apply_field_colors)


def _paint(m, key):
    m.visual.face_colors = (*COLORS[key], 255)
    return m


class ColoredTerrainGenerator(TerrainGenerator):
    """TerrainGenerator that keeps the merged mesh (with per-element face colors) for rendering."""

    def __init__(self, cfg, device="cpu"):
        _reset_course_rng()
        super().__init__(cfg, device)
        global LAST_TERRAIN_MESH
        LAST_TERRAIN_MESH = self.terrain_mesh


def apply_field_colors(stage, prim_path="/World/ground/terrain/mesh"):
    """Render the course with per-element colors: per-face displayColor instead of the single carpet material."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    prim = stage.GetPrimAtPath(prim_path)
    if LAST_TERRAIN_MESH is None or not prim.IsValid():
        return False
    fc = np.asarray(LAST_TERRAIN_MESH.visual.face_colors)[:, :3] / 255.0
    fc = np.where(fc <= 0.04045, fc / 12.92, ((fc + 0.055) / 1.055) ** 2.4)  # sRGB -> linear (RTX shades in linear)
    UsdShade.MaterialBindingAPI(prim).UnbindAllBindings()
    pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
    pv.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in fc.tolist()]))
    return True


def _box(size, center, yaw=0.0, color="post"):
    m = _paint(trimesh.creation.box(extents=size), color)
    T = trimesh.transformations.rotation_matrix(yaw, (0, 0, 1))
    T[:3, 3] = center
    m.apply_transform(T)
    return m


def _prism(profile_xz, width, center_xy, yaw):
    """Extrude a 2D profile (x along travel, z up) across `width` (y), placed at center, yawed."""
    pts = np.asarray(profile_xz, dtype=float)
    n = len(pts)
    verts = []
    for y in (-width / 2, width / 2):
        verts += [[x, y, z] for x, z in pts]
    verts = np.array(verts)
    faces = []
    for i in range(n):  # side quads
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i]]
    for i in range(1, n - 1):  # end caps (convex fan)
        faces += [[0, i + 1, i], [n, n + i, n + i + 1]]
    m = trimesh.Trimesh(verts, np.array(faces), process=True)
    m.fix_normals()
    T = trimesh.transformations.rotation_matrix(yaw, (0, 0, 1))
    T[:3, 3] = [center_xy[0], center_xy[1], 0.0]
    m.apply_transform(T)
    return m


def _cable_protector(f, length, center_xy, yaw):
    h, w = f["cable_height"], f["cable_width"]
    profile = [(-w / 2, 0), (-w / 2 + h, h), (w / 2 - h, h), (w / 2, 0)]  # 45 deg lead-ins
    return _paint(_prism(profile, length, center_xy, yaw), "cable")


def _game_bump(f, center_xy, yaw):
    d, h = f["bump_depth"], f["bump_height"]
    profile = [(-d / 2, 0), (0, h), (d / 2, 0)]  # ramps meet at a ridge
    return _paint(_prism(profile, f["bump_width"], center_xy, yaw), "bump")


def _lip(f, center_xy, yaw):
    return _box((f["lip_depth"], f["lip_width"], f["lip_height"]), (center_xy[0], center_xy[1], f["lip_height"] / 2), yaw,
                color="lip")


def _platform(height, depth, width, ramp, center_xy, yaw):
    half = depth / 2
    profile = [(-half - ramp, 0.0), (-half, height), (half, height), (half + ramp, 0.0)]
    return _paint(_prism(profile, width, center_xy, yaw), "platform")


def _hexagon(flat_to_flat, height, center_xy, yaw):
    r = flat_to_flat / 2 / math.cos(math.pi / 6)
    m = trimesh.creation.cylinder(radius=r, height=height, sections=6)
    T = trimesh.transformations.rotation_matrix(yaw, (0, 0, 1))
    T[:3, 3] = [center_xy[0], center_xy[1], height / 2]
    m.apply_transform(T)
    return _paint(m, "reef")


# scripted "lane" tile (videos): obstacles across a straight lane along +x, offsets from the tile center [m]
LANE = {"start": -4.5, "cable": -1.5, "bump": 2.0, "stop": 4.4}
# scripted "medley" tile (videos): one of each situation along a route, positions from the tile
# center [m] (x, y[, yaw]); scripts/record_course.py --scenario medley drives the route
MEDLEY = {
    "start": (-5.2, -5.2),
    "cable": (-2.8, -5.2, 0.0),      # crossed along +x
    "lip": (-0.4, -5.2, 0.0),
    "bump": (2.3, -5.2, 0.0),
    "post": (0.6, 2.2),              # 12 in truss leg to ram
    "platform": (-5.0, -0.6, math.pi / 2),   # 2023 charge station, crossed along -y
    "defender_park": (-1.5, 6.0),
}


def _away_from_center(rng, size, clear, margin):
    """Random point in the tile outside the central spawn square."""
    while True:
        p = rng.uniform(margin, np.array(size) - margin)
        if np.max(np.abs(p - np.array(size) / 2)) > clear:
            return p


def field_tile(difficulty: float, cfg: FieldTileCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    f = {k: v * IN for k, v in FIELD.items()}
    sx, sy = cfg.size
    rng = _RNG
    th = FLOOR_THICKNESS
    meshes = [_paint(trimesh.creation.box(extents=(sx, sy, th), transform=trimesh.transformations.translation_matrix(
        (sx / 2, sy / 2, -th / 2))), "carpet")]  # carpet floor (top at z = 0)
    # perimeter walls
    t, h = f["wall_thickness"], f["wall_height"]
    for c, s in (((sx / 2, t / 2, h / 2), (sx, t, h)), ((sx / 2, sy - t / 2, h / 2), (sx, t, h)),
                 ((t / 2, sy / 2, h / 2), (t, sy, h)), ((sx - t / 2, sy / 2, h / 2), (t, sy, h))):
        meshes.append(_box(s, c, color="wall"))
    clear, margin = cfg.clear_half, 1.2

    def yaw():
        return rng.uniform(0, np.pi)

    kind = cfg.kind
    if kind == "lane":  # cable protector, then a 2026 BUMP, both square to the direction of travel
        cx, cy = sx / 2, sy / 2
        meshes.append(_cable_protector(f, f["cable_length"], (cx + LANE["cable"], cy), 0.0))
        meshes.append(_game_bump(f, (cx + LANE["bump"], cy), 0.0))
        return meshes, np.array([cx, cy, 0.0])
    if kind == "medley":
        cx, cy = sx / 2, sy / 2
        M = MEDLEY
        meshes.append(_cable_protector(f, f["cable_length"], (cx + M["cable"][0], cy + M["cable"][1]), M["cable"][2]))
        meshes.append(_lip(f, (cx + M["lip"][0], cy + M["lip"][1]), M["lip"][2]))
        meshes.append(_game_bump(f, (cx + M["bump"][0], cy + M["bump"][1]), M["bump"][2]))
        meshes.append(_box((f["post_size"], f["post_size"], 1.5), (cx + M["post"][0], cy + M["post"][1], 0.75)))
        meshes.append(_platform(f["platform_height"], f["platform_depth"], f["platform_width"], f["platform_ramp"],
                                (cx + M["platform"][0], cy + M["platform"][1]), M["platform"][2]))
        return meshes, np.array([cx, cy, 0.0])
    if kind == "gauntlet":  # videos: rings of drive-over elements, square to every outward direction
        cx, cy = sx / 2, sy / 2
        a0 = rng.uniform(0, 2 * np.pi)
        rings = [(1.8, 5, "cable"), (3.2, 6, "bump"), (4.6, 8, "lip_cable")]
        for ri, (rad, k, what) in enumerate(rings):
            for j in range(k):
                a = a0 + (j + 0.5 * ri) * 2 * np.pi / k
                p = (cx + rad * np.cos(a), cy + rad * np.sin(a))
                # prism profiles run along x: yaw = a puts the profile along the radial (travel) direction
                if what == "cable" or (what == "lip_cable" and j % 2):
                    meshes.append(_cable_protector(f, f["cable_length"], p, a))
                elif what == "bump":
                    meshes.append(_game_bump(f, p, a))
                else:
                    meshes.append(_lip(f, p, a))
        for j in range(4):  # a few posts to run into
            a = a0 + (j + 0.25) * np.pi / 2
            meshes.append(_box((f["post_size"], f["post_size"], 1.5), (cx + 5.8 * np.cos(a), cy + 5.8 * np.sin(a), 0.75), a))
        return meshes, np.array([cx, cy, 0.0])
    if kind == "drill":  # training drills: dense drive-over elements + a few solid ones to ram
        for i in range(cfg.n_drill):
            p = _away_from_center(rng, cfg.size, cfg.clear_half, margin)
            r = rng.random()
            if r < 0.35:
                meshes.append(_cable_protector(f, rng.uniform(0.6, 1.0) * f["cable_length"], p, yaw()))
            elif r < 0.65:
                meshes.append(_game_bump(f, p, yaw()))
            elif r < 0.80:
                meshes.append(_lip(f, p, yaw()))
            elif r < 0.92:
                meshes.append(_box((f["post_size"], f["post_size"], 1.5), (p[0], p[1], 0.75), yaw()))
            else:
                meshes.append(_box((f["hub_size"],) * 2 + (1.8,), (p[0], p[1], 0.9), yaw(), color="hub"))
        return meshes, np.array([sx / 2, sy / 2, 0.0])
    if kind in ("bumps", "mixed"):
        for i in range(cfg.n_bumps):
            p = _away_from_center(rng, cfg.size, clear, margin)
            r = rng.random()
            if r < 0.4:
                meshes.append(_game_bump(f, p, yaw()))
            elif r < 0.75:
                meshes.append(_cable_protector(f, rng.uniform(0.6, 1.0) * f["cable_length"], p, yaw()))
            else:
                meshes.append(_lip(f, p, yaw()))
    if kind in ("platform", "mixed"):
        p = _away_from_center(rng, cfg.size, clear + 1.0, margin + 1.0)
        meshes.append(_platform(f["platform_height"], f["platform_depth"], f["platform_width"], f["platform_ramp"],
                                p, yaw()))
    if kind in ("obstacles", "mixed"):
        p = _away_from_center(rng, cfg.size, clear + 0.8, margin + 0.5)
        meshes.append(_hexagon(f["reef_flat_to_flat"], 0.6, p, yaw()))
        p = _away_from_center(rng, cfg.size, clear + 0.6, margin + 0.4)
        meshes.append(_box((f["hub_size"],) * 2 + (1.8,), (p[0], p[1], 0.9), yaw(), color="hub"))
        for _ in range(3):
            p = _away_from_center(rng, cfg.size, clear + 0.2, margin)
            meshes.append(_box((f["post_size"], f["post_size"], 1.5), (p[0], p[1], 0.75), yaw()))
    return meshes, np.array([sx / 2, sy / 2, 0.0])


@configclass
class FieldTileCfg(SubTerrainBaseCfg):
    function = field_tile
    kind: str = "walls"
    n_bumps: int = 5
    n_drill: int = 12
    clear_half: float = 3.0   # element centers stay outside this square: largest element half-size (~1.3 m)
                              # + robot half-diagonal with spawn offset (~1.1 m) + margin


# training drills (scripted straight-line driving): crossings and rams, see SwerveEnvCfg.command_mode
DRILL_COURSE_CFG = TerrainGeneratorCfg(
    class_type=ColoredTerrainGenerator,
    size=(14.0, 14.0),
    border_width=0.0,
    num_rows=8,
    num_cols=5,
    curriculum=False,
    use_cache=False,
    sub_terrains={"drill": FieldTileCfg(kind="drill", proportion=1.0, clear_half=2.2)},
)

GAUNTLET_COURSE_CFG = TerrainGeneratorCfg(
    class_type=ColoredTerrainGenerator,
    size=(14.0, 14.0),
    border_width=0.0,
    num_rows=8,
    num_cols=5,
    curriculum=False,
    use_cache=False,
    sub_terrains={"gauntlet": FieldTileCfg(kind="gauntlet", proportion=1.0)},
)

# wall-slide drills (training data): bare walled tiles, smaller so straight runs reach a wall often
WALLS_COURSE_CFG = TerrainGeneratorCfg(
    class_type=ColoredTerrainGenerator,
    size=(10.0, 10.0),
    border_width=0.0,
    num_rows=8,
    num_cols=5,
    curriculum=False,
    use_cache=False,
    sub_terrains={"walls": FieldTileCfg(kind="walls", proportion=1.0)},
)

FIELD_COURSE_CFG = TerrainGeneratorCfg(
    class_type=ColoredTerrainGenerator,
    size=(14.0, 14.0),  # close to a real field's area (16.5 x 8 m); smaller tiles = constant wall hits
    border_width=0.0,
    num_rows=8,
    num_cols=5,
    curriculum=False,
    use_cache=False,
    sub_terrains={
        "walls": FieldTileCfg(kind="walls", proportion=0.15),
        "bumps": FieldTileCfg(kind="bumps", proportion=0.25),
        "platform": FieldTileCfg(kind="platform", proportion=0.2),
        "obstacles": FieldTileCfg(kind="obstacles", proportion=0.2),
        "mixed": FieldTileCfg(kind="mixed", proportion=0.2),
    },
)
