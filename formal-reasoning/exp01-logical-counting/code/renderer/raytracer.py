"""Minimal CLEVR-style ray tracer in NumPy. The source repo ships scene configs
but no renderer, so this is one: analytic ray-primitive intersection for sphere,
box, cylinder, cone and ground plane, Lambertian shading, 2x supersampling.
"""

from __future__ import annotations

import numpy as np

# --- CLEVR attribute vocabulary ------------------------------------------------
# RGB values transcribed from the CLEVR properties file (0-255 -> linear 0-1).
COLORS: dict[str, tuple[float, float, float]] = {
    "gray": (87, 87, 87),
    "red": (173, 35, 35),
    "blue": (42, 75, 215),
    "green": (29, 105, 20),
    "brown": (129, 74, 25),
    "purple": (129, 38, 192),
    "cyan": (41, 208, 208),
    "yellow": (255, 238, 51),
}
COLORS = {k: tuple(c / 255.0 for c in v) for k, v in COLORS.items()}

SIZES: dict[str, float] = {"large": 0.70, "small": 0.35}
MATERIALS = ("rubber", "metal")
SHAPES = ("cube", "sphere", "cylinder", "cone")

_EPS = 1e-6
_INF = 1e9


def _norm(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(_EPS)


# --- primitive intersections ---------------------------------------------------
# Each routine takes ray origins `o` (N,3) and unit directions `d` (N,3) already
# expressed in the primitive's local frame, and returns (t, normal) where t is
# the distance to the nearest hit in front of the ray (or _INF) and normal is the
# outward unit surface normal at that hit.


def _hit_plane(o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Infinite ground plane z = 0."""
    t = np.full(len(o), _INF)
    ok = np.abs(d[:, 2]) > _EPS
    tt = np.where(ok, -o[:, 2] / np.where(ok, d[:, 2], 1.0), _INF)
    t = np.where(ok & (tt > _EPS), tt, _INF)
    n = np.zeros_like(o)
    n[:, 2] = 1.0
    return t, n


def _hit_sphere(o: np.ndarray, d: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Sphere of radius r centred at the local origin."""
    b = np.einsum("ij,ij->i", o, d)
    c = np.einsum("ij,ij->i", o, o) - r * r
    disc = b * b - c
    hit = disc > 0
    sq = np.sqrt(np.maximum(disc, 0.0))
    t0, t1 = -b - sq, -b + sq
    t = np.where(t0 > _EPS, t0, t1)
    t = np.where(hit & (t > _EPS), t, _INF)
    n = _norm(o + t[:, None] * d)
    return t, n


def _hit_box(o: np.ndarray, d: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned cube of half-extent r centred at the local origin (slab test)."""
    inv = 1.0 / np.where(np.abs(d) < _EPS, _EPS, d)
    t_lo = (-r - o) * inv
    t_hi = (r - o) * inv
    t_near = np.minimum(t_lo, t_hi)
    t_far = np.maximum(t_lo, t_hi)
    t0 = t_near.max(axis=1)
    t1 = t_far.min(axis=1)
    hit = (t0 <= t1) & (t1 > _EPS)
    t = np.where(t0 > _EPS, t0, t1)
    t = np.where(hit & (t > _EPS), t, _INF)
    # The normal points along whichever slab was entered last.
    axis = np.argmax(t_near, axis=1)
    n = np.zeros_like(o)
    n[np.arange(len(o)), axis] = np.sign(d[np.arange(len(o)), axis]) * -1.0
    return t, n


def _cap_test(o, d, t, z_plane, radius, normal_z):
    """Disc cap at z = z_plane; returns candidate t (or _INF) and its normal."""
    ok = np.abs(d[:, 2]) > _EPS
    tc = np.where(ok, (z_plane - o[:, 2]) / np.where(ok, d[:, 2], 1.0), _INF)
    p = o + tc[:, None] * d
    inside = (p[:, 0] ** 2 + p[:, 1] ** 2) <= radius * radius
    tc = np.where(ok & inside & (tc > _EPS), tc, _INF)
    n = np.zeros_like(o)
    n[:, 2] = normal_z
    return tc, n


def _hit_cylinder(o, d, r, h):
    """Cylinder of radius r spanning z in [-h, h], axis along local +z."""
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1]
    c = o[:, 0] ** 2 + o[:, 1] ** 2 - r * r
    a_safe = np.where(a < _EPS, _EPS, a)
    disc = b * b - a_safe * c
    sq = np.sqrt(np.maximum(disc, 0.0))
    best_t = np.full(len(o), _INF)
    best_n = np.zeros_like(o)
    for t_cand in ((-b - sq) / a_safe, (-b + sq) / a_safe):
        z = o[:, 2] + t_cand * d[:, 2]
        ok = (disc > 0) & (a > _EPS) & (t_cand > _EPS) & (np.abs(z) <= h) & (t_cand < best_t)
        p = o + t_cand[:, None] * d
        n = _norm(np.stack([p[:, 0], p[:, 1], np.zeros(len(o))], axis=1))
        best_t = np.where(ok, t_cand, best_t)
        best_n = np.where(ok[:, None], n, best_n)
    for z_plane, nz in ((h, 1.0), (-h, -1.0)):
        tc, nc = _cap_test(o, d, best_t, z_plane, r, nz)
        ok = tc < best_t
        best_t = np.where(ok, tc, best_t)
        best_n = np.where(ok[:, None], nc, best_n)
    return best_t, best_n


def _hit_cone(o, d, r, h):
    """Cone with base radius r at z = -h and apex at z = +h, axis along local +z."""
    k = r / (2.0 * h)  # radius falls off linearly from base to apex
    # (x^2 + y^2) = (k * (h - z))^2
    oz = h - o[:, 2]
    dz = -d[:, 2]
    a = d[:, 0] ** 2 + d[:, 1] ** 2 - (k * dz) ** 2
    b = o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1] - k * k * oz * dz
    c = o[:, 0] ** 2 + o[:, 1] ** 2 - (k * oz) ** 2
    a_safe = np.where(np.abs(a) < _EPS, _EPS, a)
    disc = b * b - a_safe * c
    sq = np.sqrt(np.maximum(disc, 0.0))
    best_t = np.full(len(o), _INF)
    best_n = np.zeros_like(o)
    for t_cand in ((-b - sq) / a_safe, (-b + sq) / a_safe):
        z = o[:, 2] + t_cand * d[:, 2]
        ok = (disc > 0) & (t_cand > _EPS) & (z >= -h) & (z <= h) & (t_cand < best_t)
        p = o + t_cand[:, None] * d
        # Outward normal of the lateral surface: radial component plus the slope k.
        radial = np.sqrt(np.maximum(p[:, 0] ** 2 + p[:, 1] ** 2, _EPS))
        n = _norm(np.stack([p[:, 0] / radial, p[:, 1] / radial, np.full(len(o), k)], axis=1))
        best_t = np.where(ok, t_cand, best_t)
        best_n = np.where(ok[:, None], n, best_n)
    tc, nc = _cap_test(o, d, best_t, -h, r, -1.0)
    ok = tc < best_t
    best_t = np.where(ok, tc, best_t)
    best_n = np.where(ok[:, None], nc, best_n)
    return best_t, best_n


# --- scene objects -------------------------------------------------------------

class Object3D:
    """One CLEVR primitive: shape, size, colour, material, ground position, yaw."""

    def __init__(self, shape: str, size: str, color: str, material: str,
                 x: float, y: float, theta: float = 0.0):
        if shape not in SHAPES:
            raise ValueError(f"unknown shape {shape!r}")
        self.shape, self.size, self.color, self.material = shape, size, color, material
        self.x, self.y, self.theta = float(x), float(y), float(theta)
        self.r = SIZES[size]
        # Centre height so that every primitive rests exactly on the plane z = 0.
        self.z = self.r
        self.rgb = np.array(COLORS[color], dtype=np.float64)

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    @property
    def footprint(self) -> float:
        """Radius used for the no-overlap check when sampling scenes."""
        return self.r * (1.45 if self.shape == "cube" else 1.0)

    def to_dict(self) -> dict:
        return {
            "shape": self.shape, "size": self.size, "color": self.color,
            "material": self.material, "3d_coords": [self.x, self.y, self.z],
            "rotation": self.theta,
        }

    def intersect(self, o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Intersect world-space rays, returning (t, world-space normal)."""
        ct, st = np.cos(-self.theta), np.sin(-self.theta)
        rot = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
        ol = (o - self.center) @ rot.T
        dl = d @ rot.T
        if self.shape == "sphere":
            t, n = _hit_sphere(ol, dl, self.r)
        elif self.shape == "cube":
            t, n = _hit_box(ol, dl, self.r)
        elif self.shape == "cylinder":
            t, n = _hit_cylinder(ol, dl, self.r, self.r)
        else:  # cone
            t, n = _hit_cone(ol, dl, self.r, self.r)
        return t, n @ rot  # rot is orthonormal, so rot^{-T} == rot


# --- camera --------------------------------------------------------------------

class Camera:
    """Pinhole camera matching the default CLEVR viewpoint."""

    def __init__(self, pos=(7.48, -6.51, 5.34), look_at=(0.0, 0.0, 0.55),
                 fov_deg: float = 34.0, width: int = 480, height: int = 320):
        self.pos = np.array(pos, dtype=np.float64)
        self.width, self.height = width, height
        forward = _norm(np.array(look_at, dtype=np.float64) - self.pos)
        right = _norm(np.cross(forward, np.array([0.0, 0.0, 1.0])))
        up = np.cross(right, forward)
        self.forward, self.right, self.up = forward, right, up
        self.tan_half = np.tan(np.radians(fov_deg) / 2.0)

    def rays(self, samples: int = 2) -> np.ndarray:
        """Unit ray directions for every sub-pixel, shaped (H*samples, W*samples, 3)."""
        h, w = self.height * samples, self.width * samples
        aspect = self.width / self.height
        px = (np.arange(w) + 0.5) / w * 2.0 - 1.0
        py = 1.0 - (np.arange(h) + 0.5) / h * 2.0
        gx, gy = np.meshgrid(px * aspect * self.tan_half, py * self.tan_half)
        d = (self.forward[None, None, :]
             + gx[..., None] * self.right[None, None, :]
             + gy[..., None] * self.up[None, None, :])
        return _norm(d)


# --- renderer ------------------------------------------------------------------

# Three-point rig echoing CLEVR's key / fill / back lights.
_LIGHTS = (
    (np.array([-1.0, -3.5, 6.5]), 0.85),
    (np.array([6.0, -4.0, 4.0]), 0.40),
    (np.array([-4.0, 5.0, 5.0]), 0.30),
)
_AMBIENT = 0.26
_FLOOR_RGB = np.array([0.58, 0.57, 0.56])


def _closest_hit(objs, o, d):
    """Nearest object hit for each ray. Returns (t, normal, object index, -1 = plane)."""
    t_best, n_best = _hit_plane(o, d)
    idx = np.full(len(o), -1, dtype=np.int64)
    for i, ob in enumerate(objs):
        t, n = ob.intersect(o, d)
        closer = t < t_best
        t_best = np.where(closer, t, t_best)
        n_best = np.where(closer[:, None], n, n_best)
        idx = np.where(closer, i, idx)
    return t_best, n_best, idx


def _any_hit(objs, o, d, max_t):
    """Shadow test: is anything between the surface point and the light?"""
    blocked = np.zeros(len(o), dtype=bool)
    for ob in objs:
        t, _ = ob.intersect(o, d)
        blocked |= (t > 1e-3) & (t < max_t)
    return blocked


def jitter_lights(rng, amount: float = 1.0):
    """Randomly displace the three lights, as CLEVR's renderer does per image.

    CLEVR jitters the key, fill and back lights by up to 1.0 and the camera by
    up to 0.5 for every image it renders. Without that, every image in a set
    shares exactly the same illumination geometry, which appears in the
    representation as a large constant component common to all images and
    leaves correspondingly less of the signal varying with scene content.
    """
    return tuple((np.asarray(pos) + np.array([rng.uniform(-amount, amount)
                                              for _ in range(3)]), inten)
                 for pos, inten in _LIGHTS)


def jitter_camera(rng, base: "Camera", amount: float = 0.5) -> "Camera":
    """A copy of `base` with its position displaced, matching CLEVR."""
    pos = np.asarray(base.pos) + np.array([rng.uniform(-amount, amount)
                                           for _ in range(3)])
    return Camera(pos=tuple(pos), look_at=(0.0, 0.0, 0.55),
                  fov_deg=float(np.degrees(np.arctan(base.tan_half) * 2.0)),
                  width=base.width, height=base.height)


def render(objs, camera: Camera | None = None, samples: int = 2,
           seed: int | None = None, lights=None) -> np.ndarray:
    """Render a scene to a uint8 RGB array of shape (H, W, 3)."""
    cam = camera or Camera()
    lights = lights if lights is not None else _LIGHTS
    dirs = cam.rays(samples)
    h, w, _ = dirs.shape
    d = dirs.reshape(-1, 3)
    o = np.repeat(cam.pos[None, :], len(d), axis=0)

    t, n, idx = _closest_hit(objs, o, d)
    hit = t < _INF
    p = o + t[:, None] * d

    albedo = np.tile(_FLOOR_RGB, (len(d), 1))
    spec_k = np.full(len(d), 0.05)
    shine = np.full(len(d), 16.0)
    for i, ob in enumerate(objs):
        m = idx == i
        if not m.any():
            continue
        albedo[m] = ob.rgb
        if ob.material == "metal":
            spec_k[m], shine[m] = 0.85, 110.0
        else:  # rubber
            spec_k[m], shine[m] = 0.18, 24.0

    col = albedo * _AMBIENT
    view = -d
    for lpos, lint in lights:
        to_l = np.asarray(lpos)[None, :] - p
        dist = np.linalg.norm(to_l, axis=1)
        ldir = to_l / dist[:, None].clip(_EPS)
        ndl = np.einsum("ij,ij->i", n, ldir).clip(0.0)
        lit = ndl > 0
        shadow = np.zeros(len(d), dtype=bool)
        if lit.any():
            shadow[lit] = _any_hit(objs, p[lit] + n[lit] * 1e-3, ldir[lit], dist[lit])
        vis = lit & ~shadow
        diff = np.where(vis, ndl, 0.0) * lint
        half = _norm(ldir + view)
        ndh = np.einsum("ij,ij->i", n, half).clip(0.0)
        spec = np.where(vis, ndh ** shine, 0.0) * lint * spec_k
        col += albedo * diff[:, None] + spec[:, None]

    # Metals pick up a little sky tint so they read as reflective.
    for i, ob in enumerate(objs):
        if ob.material == "metal":
            m = idx == i
            fres = (1.0 - np.abs(np.einsum("ij,ij->i", n[m], view[m]))) ** 3
            col[m] += 0.28 * fres[:, None] * np.array([0.75, 0.80, 0.90])

    col[~hit] = np.array([0.93, 0.93, 0.95])  # background above the horizon

    img = col.reshape(h, w, 3)
    if samples > 1:  # box-filter the supersampled buffer back down
        img = img.reshape(cam.height, samples, cam.width, samples, 3).mean(axis=(1, 3))
    img = np.clip(img, 0.0, 1.0) ** (1.0 / 2.2)  # gamma
    return (img * 255.0 + 0.5).astype(np.uint8)
