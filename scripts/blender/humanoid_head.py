# The head of the bundled humanoid: a quad cage that ends at the body's neck
# ring, with its texture layout. humanoid_body.py joins it to the body and
# subdivides the two together.
#
# Blender axes: Z up, the head faces -Y, its left is +X. Units are meters.
#
# How the shape is made: the head is a box of quads (W x D x H cells) with
# openings for the neck, the eyes and the mouth. Rings of quads are set into
# the eye and mouth openings and closed behind them, and the ears and
# nostrils are built on top. Each cage vertex has a target point on the
# surface, taken from a smooth implicit model of the head (`head_field`) or
# written down here, and the cage is then solved so the subdivided surface
# passes through the targets.

import math

import bmesh
import bpy
import numpy as np

SCENE = "Head"
LEVELS = 2
NECK_N = 16  # points around the neck ring


# The implicit head: smooth blends of simple solids. Negative inside.

def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ellipsoid(p, c, r):
    c = np.asarray(c)
    r = np.asarray(r)
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / r, axis=1)
    return np.where(k0 < 1e-6, -r.min(), k0 * (k0 - 1.0) / np.maximum(k1, 1e-9))


def capsule(p, a, b, ra, rb):
    a = np.asarray(a)
    b = np.asarray(b)
    ab = b - a
    h = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - a - h[:, None] * ab, axis=1) - (ra + (rb - ra) * h)


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


NECK_FLARE = (0.0345, 0.010, 0.016)  # how much wider the neck is at the body's ring: to the side, front, back


def neck_field(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    # The neck widens toward the body's neck ring the way the body's own
    # surface arrives there: still spreading into the shoulders at the sides.
    t = np.clip((1.545 - z) / 0.059, 0.0, 1.3) ** 2
    a = 0.0535 + NECK_FLARE[0] * t
    cy = 0.013 - 0.003 * t
    dy = y - cy
    b = np.where(dy < 0.0, 0.051 + NECK_FLARE[1] * t, 0.055 + NECK_FLARE[2] * t)
    r = np.sqrt((x / a) ** 2 + (dy / b) ** 2)
    return np.maximum((r - 1.0) * np.minimum(a, b), z - 1.64)


def head_field(p):
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])  # the head is symmetric: model the left half
    d = ellipsoid(p, (0.0, 0.000, 1.682), (0.0765, 0.0915, 0.0815))  # cranium
    d = smin(d, ellipsoid(p, (0.0, 0.012, 1.702), (0.0720, 0.0860, 0.0640)), 0.030)  # crown
    d = smin(d, ellipsoid(p, (0.0, 0.056, 1.674), (0.0660, 0.0480, 0.0560)), 0.030)  # back of the skull
    d = smin(d, ellipsoid(p, (0.0, -0.030, 1.616), (0.0575, 0.0630, 0.0760)), 0.030)  # face
    d = smin(d, ellipsoid(p, (0.0, -0.043, 1.700), (0.0600, 0.0500, 0.0560)), 0.020)  # forehead
    d = smin(d, capsule(q, (0.012, -0.072, 1.557), (0.036, -0.002, 1.580), 0.0165, 0.0115), 0.022)  # jaw
    d = smin(d, ellipsoid(q, (0.0440, 0.0040, 1.5740), (0.0100, 0.0140, 0.0120)), 0.012)  # jaw angle
    d = smin(d, ellipsoid(q, (0.031, -0.046, 1.594), (0.0205, 0.0300, 0.0340)), 0.028)  # cheek
    d = smin(d, ellipsoid(p, (0.0, -0.0775, 1.5565), (0.0215, 0.0215, 0.0195)), 0.026)  # chin
    d = smin(d, neck_field(p), 0.040)
    d = smin(d, ellipsoid(q, (0.046, -0.050, 1.628), (0.0225, 0.0260, 0.0180)), 0.022)  # cheekbone
    d = smin(d, ellipsoid(p, (0.0, -0.068, 1.586), (0.0320, 0.0310, 0.0290)), 0.018)  # around the mouth
    d = smin(d, ellipsoid(q, (0.026, -0.0765, 1.6725), (0.0300, 0.0140, 0.0140)), 0.026)  # brow
    d = smax(d, -ellipsoid(q, (0.0330, -0.0985, 1.6500), (0.0190, 0.0170, 0.0135)), 0.026)  # eye socket
    d = smin(d, ellipsoid(q, (0.0315, -0.0700, 1.6515), (0.0140, 0.0135, 0.0130)), 0.012)  # lids over the eye
    nose = capsule(p, (0.0, -0.0735, 1.656), (0.0, -0.1050, 1.6260), 0.0080, 0.0085)  # bridge
    nose = smin(nose, ellipsoid(p, (0.0, -0.0940, 1.6060), (0.0140, 0.0090, 0.0080)), 0.006)  # under the nose
    d = smin(d, nose, 0.009)
    d = smax(d, -ellipsoid(p, (0.0, -0.1010, 1.6560), (0.0100, 0.0080, 0.0080)), 0.008)  # root of the nose
    d = smin(d, ellipsoid(p, (0.0, -0.0955, 1.5850), (0.0250, 0.0125, 0.0068)), 0.005)  # upper lip
    d = smin(d, ellipsoid(p, (0.0, -0.0945, 1.5735), (0.0220, 0.0125, 0.0076)), 0.005)  # lower lip
    d = smax(d, -capsule(p, (0.0, -0.1025, 1.6020), (0.0, -0.1020, 1.5930), 0.0045, 0.0045), 0.004)  # philtrum
    return d


def gradient(p, e=2e-4):
    g = np.empty_like(p)
    for k in range(3):
        h = np.zeros(3)
        h[k] = e
        g[:, k] = (head_field(p + h) - head_field(p - h)) / (2.0 * e)
    return g


def to_surface(p, steps=3):
    """Move points to the nearest point of the head's surface."""
    p = p.copy()
    for _ in range(steps):
        g = gradient(p)
        p -= (head_field(p) / np.maximum((g * g).sum(axis=1), 1e-12))[:, None] * g
    return p


def first_hit(origin, direction, reach=0.45, samples=450, strict=True):
    """Where rays first enter the head. A ray that misses ends at `reach` unless `strict`."""
    origin = np.atleast_2d(np.asarray(origin, dtype=float))
    direction = np.atleast_2d(np.asarray(direction, dtype=float))
    direction = np.broadcast_to(direction, origin.shape)
    ts = np.linspace(0.0, reach, samples)
    lo = np.zeros(len(origin))
    hi = np.full(len(origin), reach)
    for i in range(len(origin)):
        d = head_field(origin[i] + ts[:, None] * direction[i])
        inside = np.nonzero(d < 0.0)[0]
        if len(inside) == 0 or inside[0] == 0:
            if strict:
                raise ValueError(f"ray from {origin[i]} misses the head")
            lo[i] = hi[i] = reach
            continue
        lo[i], hi[i] = ts[inside[0] - 1], ts[inside[0]]
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        ins = head_field(origin + mid[:, None] * direction) < 0.0
        hi = np.where(ins, mid, hi)
        lo = np.where(ins, lo, mid)
    return origin + (0.5 * (lo + hi))[:, None] * direction


def from_front(xz):
    xz = np.atleast_2d(xz)
    o = np.column_stack([xz[:, 0], np.full(len(xz), -0.25), xz[:, 1]])
    return first_hit(o, (0.0, 1.0, 0.0))


# The layout of the cage.

W, D, H = 10, 6, 9  # cells across (x), front to back (y) and up (z)
CENTER = np.array((0.0, 0.0, 1.655))

# Below this height the box's own points are soft: the surface need not pass
# through them exactly, and each gives way this far toward its neighbors in
# every round of the solve.
SOFT_BELOW = 1.56
SOFT = 0.5

NECK_HOLE = (3, 7, 2, 6)  # cells a0..a1, b0..b1 of the bottom
EYE_HOLE = (6, 9, 6, 8)  # cells a0..a1, c0..c1 of the front, left eye
MOUTH_HOLE = (3, 7, 2, 4)
EAR_PATCH = (3, 5, 4, 7)  # cells b0..b1, c0..c1 of a side
NOSE_HOLE = (4, 6, 4, 6)  # cells of the front the lower nose stands on

# The front of the face, rows from the jaw up, columns from the center line
# to the left edge of the front. (x, z) is seen from the front and set on the
# surface along y; (x, y, z) is moved to the nearest point of the surface.
FACE = [
    [(0.0, -0.088, 1.537), (0.010, -0.086, 1.5375), (0.020, -0.080, 1.539), (0.029, -0.068, 1.541),
     (0.036, -0.054, 1.544), (0.042, -0.038, 1.547)],
    [(0.0, 1.5480), (0.011, 1.5480), (0.022, 1.5490), (0.032, -0.075, 1.550), (0.040, -0.058, 1.551),
     (0.046, -0.040, 1.553)],
    [(0.0, 1.5610), (0.012, 1.5610), (0.025, 1.5620), (0.037, 1.5630), (0.046, -0.060, 1.563),
     (0.052, -0.042, 1.564)],
    [None, None, (0.0350, 1.5790), (0.0450, 1.5780), (0.053, -0.058, 1.578), (0.058, -0.040, 1.578)],
    [(0.0, 1.6040), (0.0135, 1.6015), (0.0270, 1.5975), (0.0400, 1.5950), (0.0510, 1.5935), None],
    [None, (0.0185, 1.6090), (0.0290, 1.6110), (0.0420, 1.6115), (0.0540, 1.6115), None],
    [(0.0, 1.6360), (0.0095, 1.6330), (0.0240, 1.6300), (0.0390, 1.6300), (0.0535, 1.6330), None],
    [(0.0, 1.6560), (0.0090, 1.6530), None, None, (0.0565, 1.6515), None],
    [(0.0, 1.6720), (0.0100, 1.6725), (0.0240, 1.6745), (0.0390, 1.6745), (0.0545, 1.6715), None],
    [None, None, None, None, None, None],
]
# The ear: its outline seen from the side, and how far it stands off the head.
EAR_CENTER = (0.019, 1.6465)  # y, z
EAR_HALF = (0.0165, 0.0310)  # along y, along z
EAR_TILT = math.radians(12.0)
EAR_ROOT = 0.80  # the ear joins the head along its outline at this scale
# Rings from the back of the rim inward: the back of the rim, its crest, the
# groove inside it, and the inner ridge that is the tragus at the front. Each
# has a scale of the outline, an offset from the head at the front edge, an
# extra offset at the back edge, how far it dips toward the head (less at the
# lobe), and a shift of its center.
EAR_RINGS = [
    (1.00, 0.0030, 0.0100, 0.0, (0.0, 0.0)),
    (0.95, 0.0060, 0.0115, 0.0, (0.0, 0.0)),
    (0.75, 0.0058, 0.0100, 0.0028, (0.0, 0.0)),
    (0.52, 0.0062, 0.0050, 0.0, (-0.0015, -0.0020)),
]
EAR_TRAGUS = 0.0022  # how much further the inner ridge stands out at the front
EAR_FLOOR = (0.0015, 0.0030)  # the bowl: offset at its front, extra at its back
EAR_TOP = 0.22  # how much wider the top of the ear is than the lobe

# The opening of the left eye.
EYE_CENTER = (0.0315, 1.6515)  # x, z
EYE_HALF_WIDTH = 0.0150
EYE_UPPER, EYE_LOWER = 0.0060, 0.0042
EYE_ARCH = (0.8, 1.0)  # how full the upper and the lower lid's curve is (lower is fuller)
EYE_SLANT = 0.0016  # the outer corner sits this much above the center
EYE_DUCT = (0.0012, 0.0008)  # the inner corner reaches this much further in and down
EYE_ANGLES = (205.0, 245.0, 295.0, 335.0, 0.0, 25.0, 65.0, 115.0, 155.0, 180.0)
EYE_MID = 0.55  # where the ring between the socket and the lid edge sits
EYE_CREASE = (0.50, 0.0024)  # that ring above the eye: where it sits, how far it is pressed in
EYE_INNER = (0.88, 0.0040)  # the ring behind the lid edge: scale, depth
EYE_BALL = 0.0015  # the middle of the surface that closes the eye, behind the lids' curve

# The lips, ring by ring from the skin inward: x of the two points beside
# the center and of the corner, z of the center and those two points on the
# upper and the lower lip, z of the corner, and how far the ring sits behind
# the surface.
LIPS = [
    ((0.0080, 0.0165, 0.0285), (1.5885, 1.5908, 1.5870), (1.5672, 1.5682, 1.5728), 1.5796, 0.0),
    ((0.0080, 0.0160, 0.0248), (1.5846, 1.5856, 1.5834), (1.5732, 1.5738, 1.5762), 1.5797, 0.0),
    ((0.0080, 0.0155, 0.0212), (1.5806, 1.5810, 1.5810), (1.5788, 1.5791, 1.5791), 1.5800, 0.0035),
    ((0.0065, 0.0125, 0.0185), (1.5830, 1.5828, 1.5820), (1.5770, 1.5772, 1.5780), 1.5800, 0.0100),
]
PHILTRUM = (0.0012, 0.0005)  # the dip at the center of the upper lip's edge, the rise beside it
MOUTH_BACK = 0.0040  # the mouth closes this far behind its last ring

# The lower nose, built out from the face in two rings and closed at the tip.
# Each ring, left half: under the center, the corner beside it, the side, the
# upper corner, the top of the center line.
NOSE_RINGS = [
    [(0.0, -0.1110, 1.6050), (0.0120, -0.1030, 1.6035), (0.0172, -0.1010, 1.6090), (0.0070, -0.1080, 1.6225),
     (0.0, -0.1135, 1.6240)],
    [(0.0, -0.1195, 1.6068), (0.0070, -0.1150, 1.6062), (0.0105, -0.1125, 1.6102), (0.0055, -0.1170, 1.6150),
     (0.0, -0.1198, 1.6162)],
]
NOSE_TIP = (0.0, -0.1228, 1.6115)
NOSTRIL_INSET = 0.40
NOSTRIL_LIFT = (0.0, 0.0020, 0.0030)
NOSTRIL_APART = 0.0035  # the nostrils keep at least this far from the center line


class Cage:
    def __init__(self):
        self.keys = {}
        self.target = []
        self.pinned = []  # the target is final
        self.fixed = []  # the cage point itself is given, not solved
        self.faces = []  # (vertices, tag)

    def add(self, key, p=(0.0, 0.0, 0.0), pinned=False, fixed=False):
        self.keys[key] = len(self.target)
        self.target.append(np.array(p, dtype=float))
        self.pinned.append(pinned)
        self.fixed.append(fixed)
        return self.keys[key]

    def set(self, key, p, pinned=True):
        i = self.keys[key]
        self.target[i] = np.array(p, dtype=float)
        self.pinned[i] = pinned

    def band(self, r0, r1, tag):
        n = len(r0)
        for j in range(n):
            k = (j + 1) % n
            self.faces.append(((r0[j], r0[k], r1[k], r1[j]), tag))


def close(cg, ring, center):
    """Close a ring of even length with quads around one point."""
    n = len(ring)
    for j in range(0, n, 2):
        cg.faces.append(((center, ring[j], ring[j + 1], ring[(j + 2) % n]), "skin"))


def mirror_key(key):
    kind = key[0]
    if kind == "L":
        return ("L", W - key[1], key[2], key[3])
    if kind == "M":
        j = key[2]
        return ("M", key[1], 4 - j if j < 5 else 11 if j == 5 else 5 if j == 11 else 16 - j)
    if kind == "O":
        return ("O", key[1], (2, 1, 0, 7, 6, 5, 4, 3, 8)[key[2]])
    if kind == "G":
        return ("G", key[1], (NECK_N - key[2]) % NECK_N)
    return (kind, -key[1]) + key[2:]


def on_box(a, b, c):
    return a in (0, W) or b in (0, D) or c in (0, H)


def in_cells(cell, hole):
    return hole[0] <= cell[0] < hole[1] and hole[2] <= cell[1] < hole[3]


def neck_loop():
    a0, a1, b0, b1 = NECK_HOLE
    mid = (a0 + a1) // 2
    loop = [(a, b0) for a in range(mid, a1)] + [(a1, b) for b in range(b0, b1)]
    loop += [(a, b1) for a in range(a1, a0, -1)] + [(a0, b) for b in range(b1, b0, -1)]
    loop += [(a, b0) for a in range(a0, mid)]
    return [("L", a, b, 0) for a, b in loop]


def box(cg):
    for a in range(W + 1):
        for b in range(D + 1):
            for c in range(H + 1):
                if on_box(a, b, c):
                    cg.add(("L", a, b, c))
    v = lambda a, b, c: cg.keys[("L", a, b, c)]
    for a in range(W):
        for b in range(D):
            if not in_cells((a, b), NECK_HOLE):
                cg.faces.append(((v(a, b, 0), v(a + 1, b, 0), v(a + 1, b + 1, 0), v(a, b + 1, 0)), "skin"))
            cg.faces.append(((v(a, b, H), v(a + 1, b, H), v(a + 1, b + 1, H), v(a, b + 1, H)), "skin"))
    eye_r = (W - EYE_HOLE[1], W - EYE_HOLE[0], EYE_HOLE[2], EYE_HOLE[3])
    for a in range(W):
        for c in range(H):
            cell = (a, c)
            if not (in_cells(cell, EYE_HOLE) or in_cells(cell, eye_r) or in_cells(cell, MOUTH_HOLE)
                    or in_cells(cell, NOSE_HOLE)):
                cg.faces.append(((v(a, 0, c), v(a + 1, 0, c), v(a + 1, 0, c + 1), v(a, 0, c + 1)), "skin"))
            cg.faces.append(((v(a, D, c), v(a + 1, D, c), v(a + 1, D, c + 1), v(a, D, c + 1)), "skin"))
    for b in range(D):
        for c in range(H):
            for a in (0, W):
                if not in_cells((b, c), EAR_PATCH):
                    cg.faces.append(((v(a, b, c), v(a, b + 1, c), v(a, b + 1, c + 1), v(a, b, c + 1)), "skin"))


def place_box(cg, neck):
    """Targets for the box: written-down points are pinned, the rest spread evenly."""
    keys = [k for k in cg.keys if k[0] == "L"]
    n = np.array([(2.0 * a / W - 1.0, 2.0 * b / D - 1.0, 2.0 * c / H - 1.0) for _, a, b, c in keys])
    n /= np.linalg.norm(n, axis=1)[:, None]
    low = n[:, 2] < -0.72  # these rays would run down the neck
    n[low, 2] = -0.72
    n /= np.linalg.norm(n, axis=1)[:, None]
    hit = first_hit(CENTER + 0.42 * n, -n, reach=0.42, strict=False)
    for k, p in zip(keys, hit):
        cg.set(k, p, pinned=False)
    # The front of the face.
    for c, row in enumerate(FACE):
        for j, entry in enumerate(row):
            if entry is None:
                continue
            p = from_front([entry])[0] if len(entry) == 2 else to_surface(np.array([entry]), 8)[0]
            for sx in ((1,) if j == 0 else (1, -1)):
                q = p * (sx, 1, 1)
                if j == 0:
                    q[0] = 0.0
                cg.set(("L", W // 2 + sx * j, 0, c), q)
    for (b, c), th in zip(*ear_loop()):
        y, z, _ = ear_outline(th, EAR_ROOT)
        p = first_hit((0.25, y, z), (-1.0, 0.0, 0.0))[0]
        cg.set(("L", W, b, c), p)
        cg.set(("L", 0, b, c), p * (-1, 1, 1))
    for key, p in zip(neck_loop(), neck):
        cg.set(key, p)
        cg.fixed[cg.keys[key]] = True
    relax(cg)


def neighbors(cg):
    nb = [set() for _ in cg.target]
    for verts, _ in cg.faces:
        for j, i in enumerate(verts):
            nb[i].add(verts[j - 1])
            nb[i].add(verts[(j + 1) % len(verts)])
    return nb


def relax(cg, rounds=500):
    """Spread the unpinned box points evenly over the surface."""
    nb = neighbors(cg)
    p = np.array(cg.target)
    free = np.array([not pin and len(nb[i]) > 0 for i, pin in enumerate(cg.pinned)])
    idx = np.nonzero(free)[0]
    width = max(len(nb[i]) for i in idx)
    table = np.array([sorted(nb[i]) + [-1] * (width - len(nb[i])) for i in idx])
    count = (table >= 0).sum(axis=1)[:, None]
    mask = (table >= 0)[:, :, None]
    mirror = np.array([cg.keys[mirror_key(k)] for k in cg.keys])
    flip = np.array((-1.0, 1.0, 1.0))
    # The underside starts between the jaw and the neck ring, not on a ray.
    under = np.array([k[3] == 0 for k in cg.keys])[idx]
    for _ in range(150):
        avg = (p[table] * mask).sum(axis=1) / count
        p[idx[under]] = avg[under]
    p[idx[under]] = to_surface(p[idx[under]], 8)
    for _ in range(rounds):
        avg = (p[table] * mask).sum(axis=1) / count
        g = gradient(p[idx])
        g /= np.linalg.norm(g, axis=1)[:, None]
        step = avg - p[idx]
        step -= (step * g).sum(axis=1)[:, None] * g
        p[idx] = to_surface(p[idx] + 0.5 * step, 2)
        p = 0.5 * (p + p[mirror] * flip)
    for i in idx:
        cg.target[i] = p[i]
    for k, i in cg.keys.items():
        if k[0] == "L" and k[1] * 2 == W:
            cg.target[i][0] = 0.0


def eye_margin(deg, scale=1.0):
    th = math.radians(deg)
    s = math.sin(th)
    rz, arch = (EYE_UPPER, EYE_ARCH[0]) if s >= 0 else (EYE_LOWER, EYE_ARCH[1])
    duct = max(0.0, -math.cos(th)) ** 8
    x = EYE_CENTER[0] + scale * (EYE_HALF_WIDTH * math.cos(th) - EYE_DUCT[0] * duct)
    z = EYE_CENTER[1] + scale * (EYE_SLANT * math.cos(th) - EYE_DUCT[1] * duct + rz * math.copysign(abs(s) ** arch, s))
    return x, z


def eyes(cg):
    a0, a1, c0, c1 = EYE_HOLE
    loop = [(a, c0) for a in range(a0, a1 + 1)] + [(a1, c) for c in range(c0 + 1, c1)]
    loop += [(a, c1) for a in range(a1, a0 - 1, -1)] + [(a0, c) for c in range(c1 - 1, c0, -1)]
    outer = np.array([cg.target[cg.keys[("L", a, 0, c)]] for a, c in loop])
    edge = np.array([eye_margin(d) for d in EYE_ANGLES])
    above = np.array([0.0 < d < 180.0 for d in EYE_ANGLES])
    at = np.where(above, EYE_CREASE[0], EYE_MID)[:, None]
    mid = from_front(outer[:, (0, 2)] + at * (edge - outer[:, (0, 2)]))
    mid[above, 1] += EYE_CREASE[1]
    lid = from_front(edge)
    inner = from_front(np.array([eye_margin(d, EYE_INNER[0]) for d in EYE_ANGLES]))
    inner[:, 1] = lid[:, 1] + EYE_INNER[1]
    for sx in (1, -1):
        rings = [[cg.keys[("L", a if sx > 0 else W - a, 0, c)] for a, c in loop]]
        for r, pts in enumerate((mid, lid, inner)):
            rings.append([cg.add(("E", sx, r, j), p * (sx, 1, 1), pinned=True) for j, p in enumerate(pts)])
        for r in range(3):
            cg.band(rings[r], rings[r + 1], "skin")
        ball = from_front([EYE_CENTER])[0] + (0.0, EYE_BALL, 0.0)
        close(cg, rings[-1], cg.add(("C", sx), ball * (sx, 1, 1), pinned=True))


def mouth(cg):
    a0, a1, c0, c1 = MOUTH_HOLE
    loop = [(a, c0) for a in range(a0, a1 + 1)] + [(a1, c0 + 1)]
    loop += [(a, c1) for a in range(a1, a0 - 1, -1)] + [(a0, c0 + 1)]
    rings = [[cg.keys[("L", a, 0, c)] for a, c in loop]]
    behind = None
    for r, (xs, up, low, zc, depth) in enumerate(LIPS):
        x1, x2, xc = xs
        xz = [(-x2, low[2]), (-x1, low[1]), (0.0, low[0]), (x1, low[1]), (x2, low[2]), (xc, zc),
              (x2, up[2]), (x1, up[1]), (0.0, up[0]), (-x1, up[1]), (-x2, up[2]), (-xc, zc)]
        if r < len(LIPS) - 1:
            pts = from_front(np.array(xz))
            pts[:, 1] += depth
            if r == 0:
                pts[8, 1] += PHILTRUM[0]
                pts[(7, 9), 1] -= PHILTRUM[1]
            behind = pts
        else:
            pts = np.array([(x, y, z) for (x, z), y in zip(xz, behind[:, 1] + depth)])
        pts[(2, 8), 0] = 0.0
        rings.append([cg.add(("M", r, j), p, pinned=True) for j, p in enumerate(pts)])
        cg.band(rings[r], rings[r + 1], "skin")
    back = (0.0, pts[2][1] + MOUTH_BACK, LIPS[-1][3])
    close(cg, rings[-1], cg.add(("B", 0), back, pinned=True))


def nose(cg):
    a0, a1, c0, c1 = NOSE_HOLE
    loop = [(a, c0) for a in range(a0, a1 + 1)] + [(a1, c) for c in range(c0 + 1, c1)]
    loop += [(a, c1) for a in range(a1, a0 - 1, -1)] + [(a0, c) for c in range(c1 - 1, c0, -1)]
    rings = [[cg.keys[("L", a, 0, c)] for a, c in loop]]
    flip = np.array((-1.0, 1.0, 1.0))
    for r, (under, corner, side, upper, top) in enumerate(NOSE_RINGS):
        left = [np.array(v) for v in (corner, side, upper)]
        pts = [left[0] * flip, np.array(under), left[0], left[1], left[2], np.array(top), left[2] * flip,
               left[1] * flip]
        rings.append([cg.add(("O", r, j), q, pinned=True) for j, q in enumerate(pts)])
    tip = cg.add(("O", len(NOSE_RINGS) - 1, 8), NOSE_TIP, pinned=True)
    cg.band(rings[0], rings[1], "skin")
    mid, end = rings[1], rings[2]
    for j in range(8):
        if j not in (0, 1):  # the two faces under the nose hold the nostrils
            cg.faces.append(((mid[j], mid[(j + 1) % 8], end[(j + 1) % 8], end[j]), "skin"))
    for j in (1, 3, 5, 7):
        cg.faces.append(((tip, end[j], end[(j + 1) % 8], end[(j + 2) % 8]), "skin"))
    for sx, quad in ((1, (mid[1], mid[2], end[2], end[1])), (-1, (mid[1], mid[0], end[0], end[1]))):
        pts = np.array([cg.target[i] for i in quad])
        inner = pts + NOSTRIL_INSET * (pts.mean(axis=0) - pts) + np.array(NOSTRIL_LIFT)
        inner[:, 0] = sx * np.maximum(sx * inner[:, 0], NOSTRIL_APART)
        r1 = [cg.add(("N", sx, j), q, pinned=True) for j, q in enumerate(inner)]
        cg.band(list(quad), r1, "skin")
        cg.faces.append((tuple(r1), "skin"))


def ear_loop():
    """The cells' corners around the ear patch, and the angle of each around the ear."""
    b0, b1, c0, c1 = EAR_PATCH
    loop = [(b, c0) for b in range(b0, b1 + 1)] + [(b1, c) for c in range(c0 + 1, c1)]
    loop += [(b, c1) for b in range(b1, b0 - 1, -1)] + [(b0, c) for c in range(c1 - 1, c0, -1)]
    bm, cm = 0.5 * (b0 + b1), 0.5 * (c0 + c1)
    angles = [math.atan2((c - cm) / (0.5 * (c1 - c0)), (b - bm) / (0.5 * (b1 - b0))) for b, c in loop]
    return loop, angles


def ear_outline(th, scale, shift=(0.0, 0.0)):
    """A point of the ear's outline seen from the side: y, z, and how far back it is (0 to 1)."""
    ct, st = math.cos(EAR_TILT), math.sin(EAR_TILT)
    ey = scale * EAR_HALF[0] * math.cos(th) * (1.0 + EAR_TOP * math.sin(th))
    ez = scale * EAR_HALF[1] * math.sin(th)
    back = 0.5 * (ey / EAR_HALF[0] + 1.0)
    return EAR_CENTER[0] + shift[0] + ey * ct + ez * st, EAR_CENTER[1] + shift[1] - ey * st + ez * ct, back


def ears(cg):
    loop, angles = ear_loop()
    outline = ear_outline
    x_ref = first_hit((0.25, EAR_CENTER[0], EAR_CENTER[1]), (-1.0, 0.0, 0.0))[0][0]

    for sx in (1, -1):
        rings = [[cg.keys[("L", W if sx > 0 else 0, b, c)] for b, c in loop]]
        for r, (scale, off, back, dip, shift) in enumerate(EAR_RINGS):
            ring = []
            for j, th in enumerate(angles):
                y, z, s = outline(th, scale, shift)
                # Where the head swells past the ear's plane the ear rides on it.
                x = max(x_ref, first_hit((0.25, y, z), (-1.0, 0.0, 0.0))[0][0]) + off + back * s
                x -= dip * (0.3 + 0.7 * float(smooth(-0.9, 0.1, math.sin(th))))
                if r == len(EAR_RINGS) - 1:
                    x += EAR_TRAGUS * float(smooth(0.3, 0.9, -math.cos(th)))
                ring.append(cg.add(("R", sx, r, j), (sx * x, y, z), pinned=True))
            rings.append(ring)
            cg.band(rings[r], rings[r + 1], "skin")
        # The floor of the bowl: two points down its middle.
        last = rings[-1]
        shift = EAR_RINGS[-1][4]
        mids = []
        for j, dz in enumerate((-0.33, 0.33)):
            y, z, s = outline(math.copysign(0.5 * math.pi, dz), abs(dz) * EAR_RINGS[-1][0], shift)
            mids.append(cg.add(("F", sx, j), (sx * (x_ref + EAR_FLOOR[0] + EAR_FLOOR[1] * s), y, z), pinned=True))
        lo, hi = mids
        # `last` runs: bottom row (3), back side (2), top row (3), front side (2).
        cg.faces.append(((last[0], last[1], lo, last[9]), "skin"))
        cg.faces.append(((last[1], last[2], last[3], lo), "skin"))
        cg.faces.append(((last[9], lo, hi, last[8]), "skin"))
        cg.faces.append(((lo, last[3], last[4], hi), "skin"))
        cg.faces.append(((last[8], hi, last[6], last[7]), "skin"))
        cg.faces.append(((hi, last[4], last[5], last[6]), "skin"))


def guides(cg, below):
    """The body's rings below the neck ring, so the join subdivides as it will on the body."""
    prev = [cg.keys[k] for k in neck_loop()]
    for r, pts in enumerate(below):
        ring = [cg.add(("G", r, j), p, pinned=True, fixed=True) for j, p in enumerate(pts)]
        cg.band(prev, ring, "guide")
        prev = ring


def build_cage(neck, below):
    cg = Cage()
    box(cg)
    place_box(cg, neck)
    eyes(cg)
    mouth(cg)
    nose(cg)
    ears(cg)
    guides(cg, below)
    # Faces of the box that stand on edge to the surface: a sign of a fold.
    names = list(cg.keys)
    folded = 0
    for verts, _ in cg.faces:
        if all(names[i][0] == "L" for i in verts):
            q = np.array([cg.target[i] for i in verts])
            nrm = np.cross(q[2] - q[0], q[3] - q[1])
            g = gradient(q.mean(axis=0)[None, :])[0]
            folded += abs(nrm @ g) < 0.25 * np.linalg.norm(nrm) * np.linalg.norm(g)
    used = sorted({i for verts, _ in cg.faces for i in verts})
    new = {old: k for k, old in enumerate(used)}
    keys = [None] * len(used)
    for key, old in cg.keys.items():
        if old in new:
            keys[new[old]] = key
    index = {key: k for k, key in enumerate(keys)}
    soft = [k[0] == "L" and cg.target[cg.keys[k]][2] < SOFT_BELOW and not cg.pinned[cg.keys[k]] for k in keys]
    nb = neighbors(cg)
    return {
        "keys": keys,
        "target": np.array([cg.target[i] for i in used]),
        "fixed": np.array([cg.fixed[i] for i in used]),
        "soft": {k: [new[j] for j in sorted(nb[used[k]])] for k in range(len(used)) if soft[k]},
        "faces": [([new[i] for i in verts], tag) for verts, tag in cg.faces],
        "mirror": np.array([index[mirror_key(k)] for k in keys]),
        "neck": [index[k] for k in neck_loop()],
        "tilted_faces": int(folded),
    }


# The texture layout: the head flattened in one piece, cut up the back.

SEAM_END = 1  # the cut runs up the back and over the top to this row of the box
UNWRAP_ROUNDS = 60


def seam_keys():
    mid = W // 2
    return [("L", mid, D, c) for c in range(H + 1)] + [("L", mid, b, H) for b in range(D - 1, SEAM_END - 1, -1)]


def unwrap(cage, faces):
    """Each face's corners in the flat layout, in meters: one {vertex: (u, v)} per face.

    The surface is first flattened keeping its angles (a least-squares
    conformal map), which shrinks whatever stands out of it, the nose and the
    ears most. From there each triangle is drawn back toward its true size
    and shape, as near to rigid as the whole allows. `faces` wind the same
    way round.
    """
    n = len(cage["target"])
    index = {k: i for i, k in enumerate(cage["keys"])}
    seam = [index[k] for k in seam_keys()]
    twin = {i: n + k for k, i in enumerate(seam[:-1])}  # the copy on the right of the cut
    p = np.vstack([cage["target"], cage["target"][seam[:-1]]])
    m = len(p)
    quads = []
    for verts in faces:
        right = cage["target"][verts, 0].mean() < 0.0
        quads.append([twin.get(i, i) if right else i for i in verts])
    # Each quad as its four triangles, so neither diagonal is favored.
    tris = np.array([(q[a], q[b], q[c]) for q in quads for a, b, c in ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3))])
    e = p[tris[:, 1]] - p[tris[:, 0]]
    f = p[tris[:, 2]] - p[tris[:, 0]]
    nrm = np.cross(e, f)
    area = np.linalg.norm(nrm, axis=1)
    ex = e / np.linalg.norm(e, axis=1)[:, None]
    ey = np.cross(nrm / area[:, None], ex)
    # Each triangle laid flat on its own: its corners as complex numbers.
    x = np.stack([np.zeros(len(tris), dtype=complex), np.linalg.norm(e, axis=1) + 0j,
                  (f * ex).sum(axis=1) + 1j * (f * ey).sum(axis=1)], axis=1)
    rows = np.arange(len(tris))

    # The conformal map. Two points fix it: the chin below the top of the forehead.
    w = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1) / np.sqrt(area)[:, None]
    a = np.zeros((2 * len(tris), 2 * m))
    for j in range(3):
        np.add.at(a, (2 * rows, tris[:, j]), w[:, j].real)
        np.add.at(a, (2 * rows, m + tris[:, j]), -w[:, j].imag)
        np.add.at(a, (2 * rows + 1, tris[:, j]), w[:, j].imag)
        np.add.at(a, (2 * rows + 1, m + tris[:, j]), w[:, j].real)
    low, high = index[("L", W // 2, 0, 0)], index[("L", W // 2, 0, H)]
    pinned = np.array([low, high, m + low, m + high])
    free = np.setdiff1d(np.arange(2 * m), pinned)
    uv = np.zeros(2 * m)
    uv[m + high] = np.linalg.norm(p[high] - p[low])
    uv[free] = np.linalg.lstsq(a[:, free], -a[:, pinned] @ uv[pinned], rcond=None)[0]
    z = uv[:m] + 1j * uv[m:]

    # Toward rigid: each triangle votes for where its corners should sit,
    # turned to match the layout so far, and the votes are reconciled.
    other = np.concatenate([cage["mirror"], np.zeros(m - n, dtype=int)])
    for i, k in twin.items():
        other[i], other[k] = k, i
    cot = np.empty((len(tris), 3))  # the weight of the edge opposite each corner
    for j in range(3):
        d1, d2 = x[:, (j + 1) % 3] - x[:, j], x[:, (j + 2) % 3] - x[:, j]
        cot[:, j] = np.maximum((d1 * d2.conj()).real / area, 0.02)
    lap = np.zeros((m, m))
    for j in range(3):
        b, c = tris[:, (j + 1) % 3], tris[:, (j + 2) % 3]
        np.add.at(lap, (b, b), cot[:, j])
        np.add.at(lap, (c, c), cot[:, j])
        np.add.at(lap, (b, c), -cot[:, j])
        np.add.at(lap, (c, b), -cot[:, j])
    keep = np.zeros(m, dtype=bool)
    keep[tris] = True
    keep[low] = False
    solve = np.linalg.inv(lap[np.ix_(keep, keep)])
    for _ in range(UNWRAP_ROUNDS):
        turn = np.zeros(len(tris), dtype=complex)
        for j in range(3):
            b, c = (j + 1) % 3, (j + 2) % 3
            turn += cot[:, j] * (z[tris[:, b]] - z[tris[:, c]]) * (x[:, b] - x[:, c]).conj()
        turn /= np.maximum(np.abs(turn), 1e-12)
        rhs = np.zeros(m, dtype=complex)
        for j in range(3):
            b, c = (j + 1) % 3, (j + 2) % 3
            vote = cot[:, j] * turn * (x[:, b] - x[:, c])
            np.add.at(rhs, tris[:, b], vote)
            np.add.at(rhs, tris[:, c], -vote)
        z[keep] = solve @ rhs[keep]
        z[low] = 0.0
        z = 0.5 * (z - z[other].conj())  # the two halves mirror each other
    z *= 1j * abs(z[high]) / z[high]  # the forehead straight above the chin
    z = 0.5 * (z - z[other].conj())
    u, v = z.real, z.imag
    flat = (u[tris[:, 1]] - u[tris[:, 0]]) * (v[tris[:, 2]] - v[tris[:, 0]]) \
        - (u[tris[:, 2]] - u[tris[:, 0]]) * (v[tris[:, 1]] - v[tris[:, 0]])
    stretch = np.sqrt(np.abs(flat) / area)
    stats = {"uv_flipped": int((flat <= 0.0).sum()), "uv_scale_min": float(stretch.min()),
             "uv_scale_max": float(stretch.max())}
    return [{i: (float(u[c]), float(v[c])) for i, c in zip(verts, q)} for verts, q in zip(faces, quads)], stats


# Blender.

def cage_object(scene, cage):
    me = bpy.data.meshes.new("HeadCage")
    me.from_pydata(cage["target"].tolist(), [], [verts for verts, _ in cage["faces"]])
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("HeadCage", me)
    scene.collection.objects.link(ob)
    mod = ob.modifiers.new("Subdivision", "SUBSURF")
    mod.levels = LEVELS
    mod.render_levels = LEVELS
    return ob


def solve(scene, ob, cage, rounds=14):
    """Move the cage until the subdivided surface passes through the targets."""
    target = cage["target"]
    free = ~cage["fixed"]
    exact = free.copy()
    exact[list(cage["soft"])] = False
    flip = np.array((-1.0, 1.0, 1.0))
    p = target.copy()
    n = len(p)
    layer = scene.view_layers[0]
    err = 0.0
    for _ in range(rounds):
        ob.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
        ob.data.update()
        layer.update()
        ev = ob.evaluated_get(layer.depsgraph).data
        co = np.empty(len(ev.vertices) * 3, dtype=np.float32)
        ev.vertices.foreach_get("co", co)
        miss = target - co.reshape(-1, 3)[:n]  # the cage's own vertices come first
        err = float(np.abs(miss[exact]).max())
        p[free] += miss[free]
        # A soft point gives way toward its neighbors, which keeps the cage
        # from folding where the surface turns sharply between few points.
        even = p.copy()
        for i, around in cage["soft"].items():
            even[i] += SOFT * (p[around].mean(axis=0) - p[i])
        p = np.where(free[:, None], 0.5 * (even + even[cage["mirror"]] * flip), p)
    return p, err


def cage(neck, below):
    """The head's cage on the neck ring `neck`, given the body's rings `below` it.

    Returns the cage points (the neck ring's at "neck", in order), the point
    of the finished surface each stands for, the faces, each face's corners in
    the texture layout, and numbers to check the head by.
    """
    cg = build_cage(np.array(neck, dtype=float), [np.array(r, dtype=float) for r in below])
    scene = bpy.data.scenes.new(SCENE)
    ob = cage_object(scene, cg)
    co, miss = solve(scene, ob, cg)
    skin = [f for f, (_, tag) in enumerate(cg["faces"]) if tag == "skin"]
    faces = [list(ob.data.polygons[f].vertices) for f in skin]
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)
    bpy.data.scenes.remove(scene)
    uvs, stats = unwrap(cg, faces)
    stats.update({"head_target_miss": miss, "head_tilted_cage_faces": cg["tilted_faces"]})
    return {"co": co, "surface": cg["target"], "faces": faces, "uvs": uvs, "neck": cg["neck"], "stats": stats}
