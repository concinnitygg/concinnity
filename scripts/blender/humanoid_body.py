# Builds crates/concinnity-cook/src/compile/character/humanoid_body.glb, the
# body of the bundled humanoid schema, in Blender: a quad cage of lofted rings
# with the head of humanoid_head.py on its neck, subdivided, with texture
# coordinates, regions as materials, skin weights, the schema's shape keys and
# a rig.
#
# Run inside Blender 5, with this folder on sys.path, naming the file above:
#   import humanoid_body; humanoid_body.build(); humanoid_body.export(PATH)
# It works in a scene of its own and leaves every other scene alone.
# Blender axes: Z up, the body faces -Y, its left is +X.

import math

import bmesh
import bpy
from mathutils import Vector

import humanoid_head

SCENE = "BaseBody"
FRONT = Vector((0.0, -1.0, 0.0))
LEFT = Vector((1.0, 0.0, 0.0))
UP = Vector((0.0, 0.0, 1.0))

# Joint heads, as in the body this one replaces (meters).
SHOULDER = Vector((0.190, 0.0, 1.410))
ELBOW = Vector((0.349, 0.0, 1.156))
WRIST = Vector((0.503, -0.016, 0.944))
HIP = Vector((0.092, 0.0, 0.890))
KNEE = Vector((0.095, -0.006, 0.490))
ANKLE = Vector((0.092, 0.012, 0.090))
TOE = Vector((0.092, -0.140, 0.030))

TORSO_N = 16
LIMB_N = 10

# z, center y, half width, front depth, back depth, squareness
TORSO = [
    (0.825, 0.010, 0.178, 0.090, 0.106, 2.4),
    (0.870, 0.014, 0.181, 0.094, 0.114, 2.4),
    (0.915, 0.014, 0.178, 0.098, 0.116, 2.3),
    (0.960, 0.010, 0.167, 0.098, 0.108, 2.3),
    (1.015, 0.002, 0.150, 0.097, 0.092, 2.2),
    (1.080, -0.002, 0.138, 0.094, 0.082, 2.2),
    (1.150, 0.000, 0.148, 0.100, 0.090, 2.3),
    (1.220, 0.006, 0.166, 0.112, 0.108, 2.4),
    (1.270, 0.010, 0.180, 0.124, 0.118, 2.5),
    (1.310, 0.014, 0.188, 0.128, 0.124, 2.5),
    (1.350, 0.016, 0.198, 0.124, 0.126, 2.5),
    (1.390, 0.016, 0.208, 0.112, 0.122, 2.5),
    (1.436, 0.014, 0.208, 0.094, 0.110, 2.9),
    (1.464, 0.012, 0.172, 0.074, 0.094, 2.5),
    (1.486, 0.010, 0.078, 0.062, 0.072, 2.0),  # the neck ring: the head stands on it
]
ARM_ROWS = (9, 12)  # torso rings the arm opening spans
WAIST_ROW = 4  # trousers below this torso ring, a top above it
# The strip between the legs: its half width, then (y, z) front to back.
CROTCH_HALF = 0.016
CROTCH = [(-0.055, 0.802), (0.010, 0.784), (0.085, 0.804)]

# z, center x, center y, outer, inner, front, back, squareness
LEG = [
    (0.765, 0.094, 0.008, 0.080, 0.066, 0.083, 0.094, 2.2),
    (0.690, 0.096, 0.004, 0.076, 0.067, 0.086, 0.088, 2.1),
    (0.615, 0.096, 0.000, 0.071, 0.064, 0.082, 0.080, 2.1),
    (0.550, 0.096, -0.002, 0.067, 0.062, 0.072, 0.068, 2.1),
    (0.515, 0.095, -0.004, 0.061, 0.057, 0.064, 0.061, 2.1),
    (0.490, 0.095, -0.006, 0.059, 0.056, 0.066, 0.058, 2.1),
    (0.465, 0.095, -0.006, 0.057, 0.054, 0.062, 0.059, 2.1),
    (0.420, 0.094, -0.002, 0.059, 0.054, 0.053, 0.070, 2.1),
    (0.350, 0.094, 0.002, 0.057, 0.052, 0.049, 0.074, 2.1),
    (0.260, 0.093, 0.006, 0.045, 0.042, 0.043, 0.054, 2.1),
    (0.170, 0.092, 0.012, 0.031, 0.029, 0.034, 0.038, 2.0),
    (0.112, 0.092, 0.012, 0.030, 0.028, 0.036, 0.040, 2.0),
]
# Side profile of the foot: the top or front point and the bottom or back
# point of each ring as (y, z), then outer and inner half widths and center x.
FOOT = [
    ((-0.036, 0.086), (0.060, 0.076), 0.034, 0.032, 0.092),
    ((-0.048, 0.070), (0.070, 0.042), 0.034, 0.032, 0.092),
    ((-0.064, 0.058), (0.062, 0.006), 0.034, 0.031, 0.092),
    ((-0.088, 0.049), (0.022, -0.002), 0.037, 0.032, 0.092),
    ((-0.116, 0.041), (-0.040, 0.004), 0.043, 0.033, 0.093),
    ((-0.144, 0.034), (-0.100, -0.002), 0.053, 0.042, 0.094),
    ((-0.176, 0.031), (-0.158, -0.002), 0.051, 0.042, 0.094),
    ((-0.204, 0.025), (-0.199, 0.002), 0.043, 0.037, 0.092),
]
# distance from the shoulder, front, back, outer, inner
ARM = [
    (0.045, 0.060, 0.062, 0.050, 0.054),
    (0.100, 0.057, 0.057, 0.053, 0.050),
    (0.160, 0.051, 0.050, 0.049, 0.046),
    (0.230, 0.045, 0.045, 0.043, 0.042),
    (0.275, 0.041, 0.043, 0.040, 0.040),
    (0.300, 0.040, 0.044, 0.039, 0.040),
    (0.325, 0.042, 0.042, 0.041, 0.040),
    (0.370, 0.043, 0.041, 0.042, 0.040),
    (0.440, 0.036, 0.034, 0.035, 0.034),
    (0.500, 0.030, 0.028, 0.028, 0.026),
]
# distance from the shoulder, front half width, back half width, back-of-hand, palm
HAND = [
    (0.562, 0.027, 0.025, 0.018, 0.017),
    (0.585, 0.036, 0.032, 0.016, 0.015),
    (0.620, 0.043, 0.038, 0.015, 0.014),
    (0.655, 0.042, 0.040, 0.012, 0.012),
]
# Subdivision pulls a ring's surface inside its cage points, so the cage is
# drawn a little fuller than the limb it makes.
LEG_FULL = (1.0, 1.0, 1.0, 1.13, 1.13, 1.13, 1.13, 1.0)
LEG = [tuple(v * k for v, k in zip(row, LEG_FULL)) for row in LEG]
ARM = [(d,) + tuple(v * 1.14 for v in rest) for d, *rest in ARM]

FINGERS = ["index", "middle", "ring", "pinky"]
FINGER_LEN = [0.072, 0.080, 0.074, 0.058]
FINGER_FAN = [0.07, 0.02, -0.03, -0.09]
FINGER_STOPS = [0.18, 0.36, 0.52, 0.68, 0.84, 0.97]


def smooth(lo, hi, x):
    t = min(1.0, max(0.0, (x - lo) / (hi - lo)))
    return t * t * (3.0 - 2.0 * t)


def sgnpow(x, p):
    return math.copysign(abs(x) ** p, x)


def ring_points(c, a, b, ap, an, bp, bn, n, e=2.0, phase=0.0):
    """n points around c: `a` at angle 0, `b` a quarter turn on."""
    pts = []
    for j in range(n):
        ph = 2.0 * math.pi * (j + phase) / n
        ca = sgnpow(math.cos(ph), 2.0 / e)
        sb = sgnpow(math.sin(ph), 2.0 / e)
        pts.append(c + a * (ca * (ap if ca >= 0 else an)) + b * (sb * (bp if sb >= 0 else bn)))
    return pts


def flat_ring(c, a, b, wf, wb, tp, tn):
    """Ten points of a flattened ring: five across the top, five back along the bottom."""
    xs = [wf + (-wb - wf) * i / 4.0 for i in range(5)]
    arch = [0.75, 1.0, 1.0, 1.0, 0.75]
    top = [c + a * x + b * (tp * k) for x, k in zip(xs, arch)]
    bot = [c + a * x - b * (tn * k) for x, k in zip(reversed(xs), reversed(arch))]
    return top + bot


class Cage:
    """The low mesh the body is subdivided from.

    Every face belongs to one island of the texture layout, and a vertex has
    one (u, v) in each island it touches: u runs once around the island and v
    is a distance along it in meters.
    """

    def __init__(self):
        self.co = []
        self.w = []
        self.uvs = {}  # (island, vertex) -> (u, v)
        self.faces = []  # (vertices, island)
        self.flat = {}  # face -> {vertex: (u, v)}, for a face laid out flat in meters
        self.stats = {}  # numbers to check the build by
        self.joints = {}  # name -> (head, parent)

    def add(self, co, w):
        self.co.append(Vector(co))
        self.w.append(dict(w))
        return len(self.co) - 1

    def ring(self, pts, w, islands, v):
        n = len(pts)
        ws = w if isinstance(w, list) else [w] * n
        r = [self.add(p, ws[j]) for j, p in enumerate(pts)]
        for isl in islands:
            for j, i in enumerate(r):
                self.uvs[(isl, i)] = (j / n, v)
        return r

    def quad(self, a, b, c, d, island):
        self.faces.append(((a, b, c, d), island))

    def band(self, r0, r1, island, skip=()):
        n = len(r0)
        for j in range(n):
            if j in skip:
                continue
            k = (j + 1) % n
            self.quad(r0[j], r0[k], r1[k], r1[j], island)

    def bridge(self, loop_a, loop_b, island):
        """Quads between two loops of equal length, matched by position.

        `loop_b` is already in `island`; `loop_a` joins it, each vertex a
        step before its match.
        """
        n = len(loop_a)
        best = None
        for rev in (False, True):
            lb = list(reversed(loop_b)) if rev else list(loop_b)
            for off in range(n):
                d = sum((self.co[loop_a[i]] - self.co[lb[(i + off) % n]]).length for i in range(n))
                if best is None or d < best[0]:
                    best = (d, [lb[(i + off) % n] for i in range(n)])
        lb = best[1]
        for i in range(n):
            u, v = self.uvs[(island, lb[i])]
            self.uvs[(island, loop_a[i])] = (u, v - (self.co[loop_a[i]] - self.co[lb[i]]).length)
            k = (i + 1) % n
            self.quad(loop_a[i], loop_a[k], lb[k], lb[i], island)

    def cap(self, ring, island):
        """Close a ring with one face, laid out as a disc of its own."""
        n = len(ring)
        c = sum((self.co[i] for i in ring), Vector()) / n
        r = sum((self.co[i] - c).length for i in ring) / n
        for j, i in enumerate(ring):
            ph = 2.0 * math.pi * j / n
            self.uvs[(island, i)] = (r * math.cos(ph), r * math.sin(ph))
        self.faces.append((tuple(ring), island))


def side(name, sx):
    return name + ("_l" if sx > 0 else "_r")


def mx(v, sx):
    return Vector((v.x * sx, v.y, v.z))


def blend(pairs):
    out = {}
    for name, w in pairs:
        if w > 1e-4:
            out[name] = out.get(name, 0.0) + w
    return out


def thigh_share(z):
    """How much of the skin at height z follows the thigh, not the hips."""
    return smooth(0.92, 0.70, z)


def torso_weights(p):
    z, x = p.z, abs(p.x)
    chain = [("hips", None), ("spine", 1.000), ("chest", 1.140), ("upper_chest", 1.300),
             ("neck", 1.450), ("head", 1.515)]
    ws = [1.0] + [0.0] * (len(chain) - 1)
    for i in range(1, len(chain)):
        h = (0.06, 0.06, 0.06, 0.03, 0.04)[i - 1]
        t = smooth(chain[i][1] - h, chain[i][1] + h, z)
        ws[i] = ws[i - 1] * t
        ws[i - 1] *= 1.0 - t
    pairs = [(chain[i][0], ws[i]) for i in range(len(chain))]
    # Toward a limb the trunk hands over to it gradually, so a slider on one
    # region fades out across the join.
    wc = smooth(0.07, 0.17, x) * smooth(1.30, 1.37, z) * (1.0 - smooth(1.47, 1.50, z)) * 0.7
    wu = smooth(0.14, 0.21, x) * smooth(1.27, 1.34, z) * (1.0 - smooth(1.44, 1.47, z)) * 0.4
    wt = smooth(0.02, 0.08, x) * thigh_share(z)
    for name, share in (("clavicle", wc), ("upper_arm", wu), ("thigh", wt)):
        if share > 0.0 and p.x != 0.0:
            pairs = [(n, w * (1.0 - share)) for n, w in pairs] + [(side(name, p.x), share)]
    return blend(pairs)


def build_torso(cg):
    rings = []
    n = TORSO_N
    for k, (z, cy, sw, fr, bk, e) in enumerate(TORSO):
        c = Vector((0.0, cy, z))
        pts = ring_points(c, FRONT, LEFT, fr, bk, sw, sw, n, e)
        ws = [torso_weights(p) for p in pts]
        rings.append(cg.ring(pts, ws, ("pelvis", "trunk"), z))
    lo, hi = ARM_ROWS
    for k in range(len(rings) - 1):
        skip = (3, 4, 11, 12) if lo <= k < hi else ()
        cg.band(rings[k], rings[k + 1], "pelvis" if k < WAIST_ROW else "trunk", skip)
    build_head(cg, rings)
    # Between the legs: a strip of faces, so the thighs part around a
    # surface, not a point.
    r0 = rings[0]
    strip = {sx: [cg.add((sx * CROTCH_HALF, y, z), {"hips": 1.0}) for y, z in CROTCH] for sx in (1, -1)}
    fl, ml, bl = strip[1]
    fr_, mr, br = strip[-1]
    patch = [(r0[n - 1], r0[0], r0[1], fl, fr_), (fr_, fl, ml, mr), (mr, ml, bl, br), (br, bl, r0[7], r0[8], r0[9])]
    for face in patch:
        for i in face:
            cg.uvs[("crotch_cap", i)] = (cg.co[i].x, cg.co[i].y)
        cg.faces.append((face, "crotch_cap"))
    openings = {}
    for sx, cols in ((1, (3, 4, 5)), (-1, (13, 12, 11))):
        a, m, b = cols
        loop = [rings[lo][a], rings[lo][m], rings[lo][b]]
        loop += [rings[k][b] for k in range(lo + 1, hi)]
        loop += [rings[hi][b], rings[hi][m], rings[hi][a]]
        loop += [rings[k][a] for k in range(hi - 1, lo, -1)]
        openings[("arm", sx)] = loop
    openings[("leg", 1)] = [r0[j] for j in range(1, 8)] + [bl, ml, fl]
    openings[("leg", -1)] = [r0[j] for j in range(9, 16)] + [fr_, mr, br]
    cg.joints.update({
        "root": (Vector((0, 0, 0)), None),
        "hips": (Vector((0, 0, 0.890)), "root"),
        "spine": (Vector((0, 0, 1.000)), "hips"),
        "chest": (Vector((0, -0.004, 1.140)), "spine"),
        "upper_chest": (Vector((0, -0.006, 1.300)), "chest"),
        "neck": (Vector((0, 0.006, 1.450)), "upper_chest"),
        "head": (Vector((0, 0.012, 1.525)), "neck"),
    })
    return openings


def head_weights(p):
    """The neck hands over to the head as the trunk's joints do: by height
    alone, so a turned head cannot fold the neck."""
    return torso_weights(Vector(p))


def build_head(cg, rings):
    """The head of humanoid_head.py, on the torso's last ring."""
    below = [[tuple(cg.co[i]) for i in ring] for ring in (rings[-2], rings[-3])]
    head = humanoid_head.cage([tuple(cg.co[i]) for i in rings[-1]], below)
    at = dict(zip(head["neck"], rings[-1]))
    for verts, uvs in zip(head["faces"], head["uvs"]):
        for i in verts:
            if i not in at:
                at[i] = cg.add(head["co"][i], head_weights(head["surface"][i]))
        cg.flat[len(cg.faces)] = {at[i]: uv for i, uv in uvs.items()}
        cg.quad(*(at[i] for i in verts), "head")
    cg.stats.update(head["stats"])


def build_leg(cg, sx, opening):
    thigh, shin, foot, toe = (side(s, sx) for s in ("thigh", "shin", "foot", "toe"))
    isl, foot_isl = side("leg", sx), side("foot", sx)
    prev = None
    for k, (z, cx, cy, ro, ri, rf, rb, e) in enumerate(LEG):
        c = Vector((cx, cy, z))
        pts = [mx(p, sx) for p in ring_points(c, FRONT, LEFT, rf, rb, ro, ri, LIMB_N, e, 0.5)]
        tk = smooth(KNEE.z - 0.08, KNEE.z + 0.08, z)
        ta = smooth(ANKLE.z - 0.03, ANKLE.z + 0.05, z)
        th = thigh_share(z)
        w = blend([("hips", 1.0 - th), (thigh, tk * th),
                   (shin, (1.0 - tk) * ta), (foot, (1.0 - tk) * (1.0 - ta))])
        r = cg.ring(pts, w, (isl, foot_isl), 0.89 - z)
        if prev is None:
            cg.bridge(opening, r, isl)
        else:
            cg.band(prev, r, isl)
        prev = r
    v = 0.89 - LEG[-1][0]
    last_c = Vector((LEG[-1][1], LEG[-1][2], LEG[-1][0]))
    for top, bot, ro, ri, cx in FOOT:
        tp = Vector((cx, top[0], top[1]))
        bt = Vector((cx, bot[0], bot[1]))
        c = (tp + bt) * 0.5
        a = (tp - bt).normalized()
        half = (tp - bt).length * 0.5
        v += (c - last_c).length
        last_c = c
        pts = [mx(p, sx) for p in ring_points(c, a, LEFT, half, half, ro, ri, LIMB_N, 2.6, 0.5)]
        tt = smooth(TOE.y + 0.02, TOE.y - 0.02, c.y)
        r = cg.ring(pts, blend([(foot, 1.0 - tt), (toe, tt)]), (foot_isl,), v)
        cg.band(prev, r, foot_isl)
        prev = r
    cg.cap(prev, side("toe_cap", sx))
    cg.joints[thigh] = (mx(HIP, sx), "hips")
    cg.joints[shin] = (mx(KNEE, sx), thigh)
    cg.joints[foot] = (mx(ANKLE, sx), shin)
    cg.joints[toe] = (mx(TOE, sx), foot)


def arm_frame(s):
    """Center, travel direction and ring axes at distance s from the shoulder."""
    d1 = (ELBOW - SHOULDER)
    l1 = d1.length
    d1 = d1.normalized()
    d2 = (WRIST - ELBOW).normalized()
    c = SHOULDER + d1 * s if s <= l1 else ELBOW + d2 * (s - l1)
    t = smooth(l1 - 0.04, l1 + 0.04, s)
    d = (d1 * (1.0 - t) + d2 * t).normalized()
    a = (FRONT - d * FRONT.dot(d)).normalized()
    b = a.cross(d).normalized()
    if b.z < 0:
        b = -b
    return c, d, a, b


def build_arm(cg, sx, opening, fingers=True):
    clav, upper, fore, hand, thumb = (side(s, sx) for s in ("clavicle", "upper_arm", "forearm", "hand", "thumb"))
    isl, hand_isl = side("arm", sx), side("hand", sx)
    l1 = (ELBOW - SHOULDER).length
    lw = l1 + (WRIST - ELBOW).length
    prev = None
    for s, rf, rb, ro, ri in ARM:
        c, d, a, b = arm_frame(s)
        pts = [mx(p, sx) for p in ring_points(c, a, b, rf, rb, ro, ri, LIMB_N, 2.0, 0.5)]
        te = smooth(l1 - 0.05, l1 + 0.05, s)
        tw = smooth(lw - 0.035, lw + 0.035, s)
        sh = 0.3 * (1.0 - smooth(0.03, 0.12, s))
        w = blend([(clav, sh), (upper, (1.0 - sh) * (1.0 - te)), (fore, te * (1.0 - tw)), (hand, te * tw)])
        r = cg.ring(pts, w, (isl, hand_isl), s)
        if prev is None:
            cg.bridge(opening, r, isl)
        else:
            cg.band(prev, r, isl)
        prev = r
    palm = []
    for s, wf, wb, tp, tn in HAND:
        c, d, a, b = arm_frame(s)
        pts = [mx(p, sx) for p in flat_ring(c, a, b, wf, wb, tp, tn)]
        tw = smooth(lw - 0.035, lw + 0.035, s)
        r = cg.ring(pts, blend([(fore, 1.0 - tw), (hand, tw)]), (hand_isl,), s)
        palm.append(r)
    cg.band(prev, palm[0], hand_isl)
    cg.band(palm[0], palm[1], hand_isl)
    cg.band(palm[1], palm[2], hand_isl, skip=(9,))
    cg.band(palm[2], palm[3], hand_isl)
    cg.joints[clav] = (mx(Vector((0.020, 0.004, 1.425)), sx), "upper_chest")
    cg.joints[upper] = (mx(SHOULDER, sx), clav)
    cg.joints[fore] = (mx(ELBOW, sx), upper)
    cg.joints[hand] = (mx(WRIST, sx), fore)
    c, d, a, b = arm_frame(HAND[-1][0])
    end = palm[3]
    for i, name in enumerate(FINGERS):
        loop = [end[i], end[i + 1], end[8 - i], end[9 - i]]
        base = sum((cg.co[v] for v in loop), Vector()) / 4.0
        base = mx(base, sx)  # work on the left, mirror on the way out
        fd = (d + a * FINGER_FAN[i]).normalized()
        fa = (a - fd * a.dot(fd)).normalized()
        fb = fa.cross(fd).normalized()
        if fb.dot(b) < 0:
            fb = -fb
        length = FINGER_LEN[i]
        hw, ht = 0.0118, 0.0108
        prev_r = loop
        names = [side("%s_%d" % (name, n), sx) for n in (1, 2, 3)]
        for t in FINGER_STOPS:
            taper = 1.0 - 0.22 * t
            cc = base + fd * (length * t) - fb * (0.016 * t * t)
            pts = [cc + fa * hw * taper + fb * ht * taper, cc - fa * hw * taper + fb * ht * taper,
                   cc - fa * hw * taper - fb * ht * taper, cc + fa * hw * taper - fb * ht * taper]
            t2 = smooth(0.30, 0.42, t)
            t3 = smooth(0.62, 0.74, t)
            w = blend([(names[0], 1.0 - t2), (names[1], t2 * (1.0 - t3)), (names[2], t2 * t3)]) if fingers else {hand: 1.0}
            r = cg.ring([mx(p, sx) for p in pts], w, (names[0],), length * t)
            if prev_r is loop:
                cg.bridge(loop, r, names[0])
            else:
                cg.band(prev_r, r, names[0])
            prev_r = r
        cg.cap(prev_r, names[0] + "_cap")
        if fingers:
            cg.joints[names[0]] = (mx(base, sx), hand)
            cg.joints[names[1]] = (mx(base + fd * length * 0.36, sx), names[0])
            cg.joints[names[2]] = (mx(base + fd * length * 0.68, sx), names[1])
    # Thumb, out of the front edge of the palm.
    loop = [palm[1][0], palm[2][0], palm[2][9], palm[1][9]]
    base = mx(sum((cg.co[v] for v in loop), Vector()) / 4.0, sx)
    td = (a * 0.52 + d * 0.82 - b * 0.24).normalized()
    ta_ = (d - td * d.dot(td)).normalized()
    tb = ta_.cross(td).normalized()
    if tb.dot(b) < 0:
        tb = -tb
    prev_r = loop
    tnames = [thumb, side("thumb_2", sx)]
    for t in (0.22, 0.42, 0.60, 0.80, 0.97):
        taper = 1.0 - 0.25 * t
        cc = base + td * (0.066 * t) - tb * (0.008 * t)
        hw, ht = 0.0140 * taper, 0.0128 * taper
        pts = [cc + ta_ * hw + tb * ht, cc - ta_ * hw + tb * ht, cc - ta_ * hw - tb * ht, cc + ta_ * hw - tb * ht]
        t2 = smooth(0.50, 0.66, t)
        w = blend([(tnames[0], 1.0 - t2), (tnames[1], t2)]) if fingers else {thumb: 1.0}
        r = cg.ring([mx(p, sx) for p in pts], w, (thumb,), 0.066 * t)
        if prev_r is loop:
            cg.bridge(loop, r, thumb)
        else:
            cg.band(prev_r, r, thumb)
        prev_r = r
    cg.cap(prev_r, thumb + "_cap")
    cg.joints[thumb] = (mx(base, sx), hand)
    if fingers:
        cg.joints[tnames[1]] = (mx(base + td * 0.066 * 0.58, sx), thumb)


def build_cage(fingers=True):
    cg = Cage()
    openings = build_torso(cg)
    for sx in (1, -1):
        build_leg(cg, sx, openings[("leg", sx)])
        build_arm(cg, sx, openings[("arm", sx)], fingers)
    return cg


REGIONS = {"skin": (0.80, 0.62, 0.52), "top": (0.55, 0.60, 0.68),
           "trousers": (0.32, 0.36, 0.45), "shoes": (0.20, 0.18, 0.17)}
# Where each island's seam runs, as a u: down the back of the trunk, the
# inside of a leg, the underside of an arm and the palm side of a finger.
SEAMS = {"pelvis": 0.5, "trunk": 0.5, "leg": 0.7, "foot": 0.7, "arm": 0.7, "hand": 0.7}
UV_MARGIN = 0.004


def region_of(island):
    base = island.rsplit("_", 1)[0] if island[-2:] in ("_l", "_r") else island
    if base in ("pelvis", "leg", "crotch_cap"):
        return "trousers"
    if base in ("trunk", "arm"):
        return "top"
    if base in ("foot", "toe_cap"):
        return "shoes"
    return "skin"


def seam_of(island):
    base = island.rsplit("_", 1)[0] if island[-2:] in ("_l", "_r") else island
    return SEAMS.get(base, 0.5)


def face_uvs(cg, face):
    """The island-space (u, v) of each corner of one face."""
    verts, island = cg.faces[face]
    if face in cg.flat:
        return [cg.flat[face][i] for i in verts]
    if island.endswith("_cap"):
        return [cg.uvs[(island, i)] for i in verts]
    seam = seam_of(island)
    uv = [((cg.uvs[(island, i)][0] - seam) % 1.0, cg.uvs[(island, i)][1]) for i in verts]
    if max(u for u, _ in uv) - min(u for u, _ in uv) > 0.5:
        uv = [(u + 1.0 if u < 0.5 else u, v) for u, v in uv]
    return uv


def layout(cg):
    """Pack every island into the unit square; returns per-face corner uvs."""
    per_face = [face_uvs(cg, face) for face in range(len(cg.faces))]
    # Meters across one turn of each island, from its faces' own edges.
    num, den = {}, {}
    for (verts, isl), uv in zip(cg.faces, per_face):
        n = len(verts)
        for a in range(n):
            b = (a + 1) % n
            du = abs(uv[a][0] - uv[b][0])
            if du > 1e-6 and abs(uv[a][1] - uv[b][1]) < 1e-6:
                num[isl] = num.get(isl, 0.0) + (cg.co[verts[a]] - cg.co[verts[b]]).length
                den[isl] = den.get(isl, 0.0) + du
    boxes = {}
    for face, ((verts, isl), uv) in enumerate(zip(cg.faces, per_face)):
        k = 1.0 if isl.endswith("_cap") or face in cg.flat else num[isl] / den[isl]
        for u, v in uv:
            x = u * k
            b = boxes.setdefault(isl, [x, v, x, v, k])
            b[0], b[1], b[2], b[3] = min(b[0], x), min(b[1], v), max(b[2], x), max(b[3], v)
    # Shelf packing, tallest first, at the largest scale that fits.
    order = sorted(boxes, key=lambda i: -(boxes[i][3] - boxes[i][1]))

    def pack(scale):
        x = y = shelf = 0.0
        out = {}
        for isl in order:
            b = boxes[isl]
            w = (b[2] - b[0]) * scale + 2 * UV_MARGIN
            h = (b[3] - b[1]) * scale + 2 * UV_MARGIN
            if x + w > 1.0:
                x, y, shelf = 0.0, y + shelf, 0.0
            if w > 1.0 or y + h > 1.0:
                return None
            out[isl] = (x + UV_MARGIN, y + UV_MARGIN)
            x, shelf = x + w, max(shelf, h)
        return out

    lo, hi = 0.05, 4.0
    for _ in range(40):
        mid = (lo + hi) * 0.5
        if pack(mid) is None:
            hi = mid
        else:
            lo = mid
    at = pack(lo)
    out = []
    for (verts, isl), uv in zip(cg.faces, per_face):
        b = boxes[isl]
        ox, oy = at[isl]
        out.append([(ox + (u * b[4] - b[0]) * lo, oy + (v - b[1]) * lo) for u, v in uv])
    return out, lo


def scene():
    sc = bpy.data.scenes.get(SCENE) or bpy.data.scenes.new(SCENE)
    return sc


def remove_object(name):
    old = bpy.data.objects.get(name)
    if old is not None:
        data = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if data is not None and data.users == 0:
            (bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)


def material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = REGIONS[name] + (1.0,)
    return mat


def cage_object(cg):
    """The cage as a mesh object carrying weights, texture coordinates and regions."""
    used = sorted({i for verts, _ in cg.faces for i in verts})
    new = {old: k for k, old in enumerate(used)}
    faces = [[new[i] for i in verts] for verts, _ in cg.faces]
    me = bpy.data.meshes.new("BodyCage")
    me.from_pydata([cg.co[i] for i in used], [], faces)
    # from_pydata keeps the faces in order but the bridges wind either way.
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    open_edges = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    bm.to_mesh(me)
    bm.free()
    names = list(REGIONS)
    for name in names:
        me.materials.append(material(name))
    uvs, scale = layout(cg)
    layer = me.uv_layers.new(name="UVMap")
    for poly, (verts, isl), uv in zip(me.polygons, cg.faces, uvs):
        poly.use_smooth = True
        poly.material_index = names.index(region_of(isl))
        at = {new[i]: c for i, c in zip(verts, uv)}
        for li in poly.loop_indices:
            layer.data[li].uv = at[me.loops[li].vertex_index]
    ob = bpy.data.objects.new("BodyCage", me)
    scene().collection.objects.link(ob)
    for name in cg.joints:
        ob.vertex_groups.new(name=name)
    for old, k in new.items():
        for name, w in cg.w[old].items():
            ob.vertex_groups[name].add([k], w, "REPLACE")
    stats = {"cage_verts": len(used), "cage_faces": len(faces), "open_or_nonmanifold_edges": open_edges,
             "texels_per_meter_at_4k": round(scale * 4096)}
    return ob, stats


def subdivide(cage, levels):
    """A new mesh: the cage after `levels` rounds of subdivision."""
    mod = cage.modifiers.new("Subdivision", "SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(cage.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    me.name = "Humanoid"
    return me


def positions(me):
    import numpy as np
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


WEIGHT_SMOOTHING = 12


def weights(ob):
    """Per joint, each vertex's skin weight; at most four per vertex, summing to one."""
    import numpy as np
    me = ob.data
    names = [g.name for g in ob.vertex_groups]
    w = np.zeros((len(me.vertices), len(names)))
    for v in me.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    # The head's cage does not run in level rings, so its weights are set
    # from each vertex's own place, not carried up from the cage or averaged.
    head = np.array([v.co.z > TORSO[-1][0] for v in me.vertices])
    exact = np.zeros((int(head.sum()), len(names)))
    for k, i in enumerate(np.nonzero(head)[0]):
        for name, share in head_weights(me.vertices[i].co).items():
            exact[k, names.index(name)] = share
    w[head] = exact
    # The cage sets weights ring by ring; a few rounds of averaging each
    # vertex with its neighbors turn those steps into even ramps.
    a, b = np.array([e.vertices[:] for e in me.edges]).T
    count = np.bincount(np.concatenate([a, b]), minlength=len(w))[:, None]
    for _ in range(WEIGHT_SMOOTHING):
        near = np.zeros_like(w)
        np.add.at(near, a, w[b])
        np.add.at(near, b, w[a])
        w = 0.5 * w + 0.5 * near / count
        w[head] = exact
    keep = np.argsort(-w, axis=1)[:, :4]
    mask = np.zeros_like(w, dtype=bool)
    np.put_along_axis(mask, keep, True, axis=1)
    w = np.where(mask & (w > 0.01), w, 0.0)
    w /= w.sum(axis=1, keepdims=True)
    for gi, g in enumerate(ob.vertex_groups):
        on = np.nonzero(w[:, gi] > 0.0)[0]
        off = np.nonzero(w[:, gi] == 0.0)[0]
        g.remove(off.tolist())
        for i in on:
            g.add([int(i)], float(w[i, gi]), "REPLACE")
    return {n: w[:, i] for i, n in enumerate(names)}


# Small forms pressed into the finished surface.
# center, spread, height, direction; mirrored unless it sits on the midline
BUMPS = [
    ((0.088, -0.108, 1.305), 0.052, 0.014, (0.0, -1.0, 0.0)),   # chest
    ((0.090, 0.110, 1.330), 0.050, 0.009, (0.0, 1.0, 0.0)),     # shoulder blade
    ((0.088, 0.110, 0.905), 0.075, 0.008, (0.0, 1.0, 0.0)),     # seat
    ((0.094, 0.066, 0.360), 0.050, 0.009, (0.0, 1.0, 0.0)),     # calf
    ((0.100, -0.088, 0.650), 0.075, 0.008, (0.0, -1.0, 0.0)),   # front of thigh
    ((0.150, 0.000, 0.700), 0.080, 0.005, (1.0, 0.0, 0.0)),     # outer thigh
    ((0.095, 0.058, 0.492), 0.028, -0.005, (0.0, 1.0, 0.0)),    # back of knee
    ((0.170, 0.060, 1.250), 0.060, 0.008, (1.0, 0.4, 0.0)),     # side of back
    ((0.000, -0.110, 1.330), 0.022, -0.005, (0.0, -1.0, 0.0)),  # breastbone
    ((0.000, 0.100, 0.990), 0.035, -0.006, (0.0, 1.0, 0.0)),    # small of back
    ((0.218, 0.000, 1.425), 0.045, 0.016, (0.6, 0.0, 0.8)),     # shoulder cap
    ((0.080, 0.040, 1.470), 0.045, 0.008, (0.0, 0.2, 1.0)),     # neck to shoulder
    ((0.095, -0.066, 0.495), 0.024, 0.007, (0.0, -1.0, 0.0)),   # kneecap
    ((0.095, -0.060, 0.440), 0.018, 0.004, (0.0, -1.0, 0.0)),   # below the kneecap
    ((0.124, 0.018, 0.098), 0.014, 0.007, (1.0, 0.0, 0.0)),     # outer ankle bone
    ((0.062, 0.008, 0.108), 0.014, 0.006, (-1.0, 0.0, 0.0)),    # inner ankle bone
    ((0.066, -0.050, 0.004), 0.030, 0.008, (0.3, 0.0, 1.0)),    # arch
    ((0.092, 0.062, 0.130), 0.020, -0.004, (0.0, 1.0, 0.0)),    # above the heel
    ((0.100, -0.060, 1.445), 0.050, 0.004, (0.0, -1.0, 0.3)),   # collarbone
    ((0.000, -0.060, 1.455), 0.018, -0.005, (0.0, -1.0, 0.0)),  # notch between the collarbones
    ((0.000, -0.095, 1.020), 0.070, 0.005, (0.0, -1.0, 0.0)),   # belly
    ((0.000, 0.095, 1.200), 0.030, -0.007, (0.0, 1.0, 0.0)),    # spine furrow
    ((0.349, 0.045, 1.156), 0.016, 0.005, (0.0, 1.0, 0.0)),     # elbow point
]


def bumps(co, table):
    import numpy as np
    out = np.zeros_like(co)
    for c, sg, h, d in table:
        d = np.array(d, dtype=float)
        d /= np.linalg.norm(d)
        for sx in ((1.0, -1.0) if c[0] != 0.0 else (1.0,)):
            cc = np.array((c[0] * sx, c[1], c[2]))
            r2 = ((co - cc) ** 2).sum(axis=1)
            out += np.exp(-r2 / (2.0 * sg * sg))[:, None] * (d * (sx, 1.0, 1.0)) * h
    return out


def np_smooth(lo, hi, x):
    import numpy as np
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gauss(x, c, sg):
    import numpy as np
    return np.exp(-((x - c) ** 2) / (2.0 * sg * sg))


# Points this near x = 0 are on the center line. A target moves them with the
# left side, less any sideways part.
CENTER = 1e-6


def radial(co, a, b):
    """Unit directions away from the line a-b, mirrored for the right side."""
    import numpy as np
    out = np.zeros_like(co)
    for sx in (1.0, -1.0):
        aa = np.array((a[0] * sx, a[1], a[2]))
        ax = np.array((b[0] * sx, b[1], b[2])) - aa
        ax /= np.linalg.norm(ax)
        d = co - aa
        d -= np.outer(d @ ax, ax)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        out += d * ((co[:, 0:1] >= 0.0) == (sx > 0.0))
    return out


# How far the schema's thigh_girth slider pushes the thigh out at full.
THIGH_GIRTH = 0.02


def slider_targets(co, w):
    """The shape keys the schema's sliders drive, as offsets from the body."""
    import numpy as np
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    n = len(co)
    sgn = np.where(x < 0.0, -1.0, 1.0)
    zero = np.zeros(n)

    def vec(dx=zero, dy=zero, dz=zero):
        return np.stack([dx + zero, dy + zero, dz + zero], axis=1)

    def both(name):
        return w.get(name + "_l", zero) + w.get(name + "_r", zero)

    fingers = sum((both("%s_%d" % (f, k)) for f in FINGERS for k in (1, 2, 3)), zero) + both("thumb") + both("thumb_2")
    arm = both("upper_arm") + both("forearm") + both("hand") + fingers
    trunk = w["hips"] + w["spine"] + w["chest"] + w["upper_chest"] + both("clavicle")
    head = w["head"]
    front = np_smooth(0.03, -0.03, y)
    out_xy = vec(x, y - 0.01)
    out_xy /= np.maximum(np.linalg.norm(out_xy, axis=1, keepdims=True), 1e-6)
    thigh_out = radial(co, HIP, KNEE)
    shin_out = radial(co, KNEE, ANKLE)
    upper_out = radial(co, SHOULDER, ELBOW)
    fore_out = radial(co, ELBOW, WRIST)
    belly_at = gauss(x, 0.0, 0.13) * gauss(z, 1.07, 0.10) * front * trunk

    thigh_fall = 0.35 + 0.65 * np_smooth(0.50, 0.76, z)
    # The inside of the upper thigh moves less, so the gap between the legs
    # keeps its shape as they thicken or thin.
    thigh_fall *= 1.0 - 0.75 * np.clip(-sgn * thigh_out[:, 0], 0.0, 1.0) * np_smooth(0.55, 0.70, z)
    fat = out_xy * (0.022 * trunk * np_smooth(0.76, 0.92, z) * (0.6 + 0.6 * gauss(z, 1.05, 0.14)))[:, None]
    fat += vec(dy=-0.040 * belly_at)
    fat += bumps(co, [((0.088, 0.110, 0.900), 0.080, 0.015, (0.0, 1.0, 0.0)),
                      ((0.088, -0.108, 1.290), 0.060, 0.012, (0.0, -1.0, 0.0))]) * trunk[:, None]
    fat += thigh_out * (0.022 * (both("thigh") + w["hips"] * np_smooth(0.92, 0.80, z)) * thigh_fall)[:, None]
    fat += shin_out * (0.009 * both("shin") * (0.4 + 0.6 * gauss(z, 0.36, 0.09)))[:, None]
    fat += upper_out * (0.013 * both("upper_arm"))[:, None] + fore_out * (0.007 * both("forearm"))[:, None]
    fat += out_xy * (0.008 * w["neck"] + 0.006 * head * gauss(z, 1.56, 0.04))[:, None]

    strong = bumps(co, [
        ((0.088, -0.108, 1.305), 0.055, 0.014, (0.0, -1.0, 0.0)),
        ((0.235, 0.000, 1.400), 0.055, 0.016, (0.8, 0.0, 0.6)),
        ((0.080, 0.040, 1.470), 0.050, 0.012, (0.0, 0.2, 1.0)),
        ((0.170, 0.060, 1.250), 0.070, 0.014, (1.0, 0.5, 0.0)),
        ((0.094, 0.066, 0.360), 0.050, 0.010, (0.0, 1.0, 0.0)),
        ((0.100, -0.088, 0.650), 0.075, 0.009, (0.0, -1.0, 0.0)),
        ((0.088, 0.110, 0.905), 0.070, 0.008, (0.0, 1.0, 0.0)),
    ])
    strong += upper_out * (0.012 * both("upper_arm"))[:, None] + fore_out * (0.006 * both("forearm"))[:, None]
    strong += thigh_out * (0.008 * both("thigh") * thigh_fall)[:, None]
    strong -= out_xy * (0.006 * trunk * gauss(z, 1.06, 0.07))[:, None]

    wide = arm + (1.0 - arm) * trunk * np_smooth(1.22, 1.40, z) * (1.0 - np_smooth(1.46, 1.50, z)) * np.clip(np.abs(x) / 0.19, 0.0, 1.0)
    hip = gauss(z, 0.87, 0.09) * np.clip(np.abs(x) / 0.12, 0.0, 1.0) * (w["hips"] + w["spine"] + both("thigh"))
    chest = gauss(x, 0.0, 0.13) * gauss(z, 1.28, 0.09) * front * trunk
    grow = (co - np.array((0.0, -0.005, 1.63))) * head[:, None]

    out = {
        "weight+": fat,
        "weight-": fat * -0.55,
        "muscle": strong,
        "shoulders+": vec(dx=sgn * 0.035 * wide),
        "shoulders-": vec(dx=sgn * -0.030 * wide),
        "hips+": vec(dx=sgn * 0.032 * hip),
        "hips-": vec(dx=sgn * -0.025 * hip),
        "chest+": vec(dy=-0.032 * chest),
        "chest-": vec(dy=0.020 * chest),
        "belly": vec(dx=sgn * 0.014 * gauss(z, 1.07, 0.10) * np.clip(np.abs(x) / 0.12, 0.0, 1.0) * trunk, dy=-0.055 * belly_at),
        "head+": grow * 0.07,
        "head-": grow * -0.06,
    }
    low = (z < 0.85) & (np.abs(x) < 0.25)
    girth_room = THIGH_GIRTH * both("thigh") * np.clip(-sgn * thigh_out[:, 0], 0.0, 1.0)
    for delta in out.values():
        # No target may carry a leg across the midline into the other, nor
        # into the room the schema's thigh girth slider takes at full.
        room = np.maximum(np.abs(x) - 0.004 - girth_room, 0.0)
        inward = -sgn * delta[:, 0]
        delta[:, 0] = np.where(low & (inward > room), -sgn * room, delta[:, 0])
        delta[np.abs(x) <= CENTER, 0] = 0.0
        # Offsets too small to see are dropped, so each target stores only
        # the vertices it moves.
        delta[np.linalg.norm(delta, axis=1) < 1e-4] = 0.0
    return out


# The child a bone points at, where a joint has several. The engine reads a
# bone's axis from the joint's first child, so the file lists that child first.
AXIS_CHILD = {"hips": "spine", "upper_chest": "neck", "hand_l": "middle_1_l", "hand_r": "middle_1_r"}


def rig(cg):
    """The armature: one bone per joint, pointing at its first child."""
    remove_object("HumanoidRig")
    arm = bpy.data.armatures.new("HumanoidRig")
    ob = bpy.data.objects.new("HumanoidRig", arm)
    scene().collection.objects.link(ob)
    kids = {}
    for name, (_, parent) in cg.joints.items():
        kids.setdefault(parent, []).append(name)
    first = AXIS_CHILD
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bones = {}
    for name, (head, parent) in cg.joints.items():
        b = arm.edit_bones.new(name)
        b.head = head
        child = first.get(name) if first.get(name) in cg.joints else (kids.get(name) or [None])[0]
        if child is not None and (cg.joints[child][0] - head).length > 1e-4:
            b.tail = cg.joints[child][0]
        elif name == "head":
            b.tail = head + Vector((0.0, 0.0, 0.18))
        elif parent is not None and (head - cg.joints[parent][0]).length > 1e-4:
            b.tail = head + (head - cg.joints[parent][0]).normalized() * 0.03
        else:
            b.tail = head + Vector((0.0, 0.0, 0.1))
        if parent is not None:
            b.parent = bones[parent]
        bones[name] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


def build(levels=2, fingers=True):
    """Build the body in its own scene. Returns counts to check it by."""
    import numpy as np
    bpy.context.window.scene = scene()
    for ob in list(scene().objects):
        if ob.type == "MESH":
            remove_object(ob.name)
    for me in list(bpy.data.meshes):
        if me.users == 0 and me.name.split(".")[0] in ("Humanoid", "BodyCage"):
            bpy.data.meshes.remove(me)
    cg = build_cage(fingers)
    cage, stats = cage_object(cg)
    me = subdivide(cage, levels)
    remove_object("BodyCage")
    ob = bpy.data.objects.new("Body", me)
    scene().collection.objects.link(ob)
    for name in cg.joints:
        if name not in ob.vertex_groups:
            ob.vertex_groups.new(name=name)
    w = weights(ob)
    co = positions(me)
    co += bumps(co, BUMPS)
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.update()
    ob.shape_key_add(name="Basis")
    for name, delta in slider_targets(co, w).items():
        key = ob.shape_key_add(name=name)
        key.data.foreach_set("co", (co + delta).astype(np.float32).ravel())
        key.value = 0.0
    armature = rig(cg)
    ob.parent = armature
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = armature
    stats.update(cg.stats)
    stats.update({"verts": len(me.vertices), "triangles": sum(len(p.vertices) - 2 for p in me.polygons),
                  "joints": len(cg.joints), "targets": len(me.shape_keys.key_blocks) - 1})
    return stats


def export(path):
    """Write the body and its rig as one .glb."""
    bpy.context.window.scene = scene()
    for ob in scene().objects:
        ob.select_set(ob.name in ("Body", "HumanoidRig"))
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True, export_yup=True,
        export_apply=False, export_skins=True, export_influence_nb=4, export_animations=False,
        export_morph=True, export_morph_normal=True, export_morph_tangent=False,
        export_try_sparse_sk=True, export_tangents=False, export_materials="EXPORT",
        export_cameras=False, export_lights=False, export_extras=False, use_active_scene=True)
    tidy(path)


NORMAL_EPSILON = 3e-3


def tidy(path):
    """Rewrite a .glb the two ways the exporter cannot be told to write it.

    Each target stores a normal offset only where it turns one; the exporter
    writes rounding noise as an offset on thousands of vertices a target never
    moves. And the skin lists each joint's AXIS_CHILD before its other
    children; the exporter lists children by name.
    """
    import json
    import struct
    import numpy as np
    raw = open(path, "rb").read()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + jlen])
    data = bytearray(raw[20 + jlen + 8:])
    views = doc["bufferViews"]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    kind = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}

    def read(view, offset, dtype, count, n):
        start = views[view].get("byteOffset", 0) + offset
        return np.frombuffer(data, dtype, count * n, start).reshape(count, n)

    def dense(acc):
        n = width[acc["type"]]
        dtype = kind[acc["componentType"]]
        if "bufferView" in acc:
            out = read(acc["bufferView"], acc.get("byteOffset", 0), dtype, acc["count"], n).copy()
        else:
            out = np.zeros((acc["count"], n), dtype)
        if "sparse" in acc:
            sp = acc["sparse"]
            at = read(sp["indices"]["bufferView"], sp["indices"].get("byteOffset", 0),
                      kind[sp["indices"]["componentType"]], sp["count"], 1)[:, 0]
            out[at] = read(sp["values"]["bufferView"], sp["values"].get("byteOffset", 0), dtype, sp["count"], n)
        return out

    # Joint order: parents first, each joint's axis child ahead of the rest.
    nodes = doc["nodes"]
    for skin in doc.get("skins", []):
        old = skin["joints"]
        inside = set(old)
        child_of = {c for i in old for c in nodes[i].get("children", [])}
        order = []

        def visit(i):
            order.append(i)
            kids = [c for c in nodes[i].get("children", []) if c in inside]
            kids.sort(key=lambda c: nodes[c]["name"] != AXIS_CHILD.get(nodes[i]["name"]))
            for c in kids:
                visit(c)

        for i in old:
            if i not in child_of:
                visit(i)
        if order == old:
            continue
        slot = np.array([order.index(i) for i in old])
        acc = doc["accessors"][skin["inverseBindMatrices"]]
        start = views[acc["bufferView"]].get("byteOffset", 0) + acc.get("byteOffset", 0)
        binds = np.frombuffer(bytes(data[start:start + len(old) * 64]), "<f4").reshape(len(old), 16)
        moved = np.empty_like(binds)
        moved[slot] = binds
        data[start:start + len(old) * 64] = moved.tobytes()
        skin["joints"] = order
        seen = set()
        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                i = prim["attributes"].get("JOINTS_0")
                if i is None or i in seen:
                    continue
                seen.add(i)
                acc = doc["accessors"][i]
                dtype = kind[acc["componentType"]]
                start = views[acc["bufferView"]].get("byteOffset", 0) + acc.get("byteOffset", 0)
                size = acc["count"] * 4 * np.dtype(dtype).itemsize
                bound = np.frombuffer(bytes(data[start:start + size]), dtype)
                data[start:start + size] = slot[bound].astype(dtype).tobytes()

    normals = {t["NORMAL"] for m in doc["meshes"] for p in m["primitives"] for t in p.get("targets", []) if "NORMAL" in t}
    kept = {i: dense(doc["accessors"][i]) for i in normals}
    used = set()
    for i, acc in enumerate(doc["accessors"]):
        if i in normals:
            continue
        refs = [acc.get("bufferView")]
        if "sparse" in acc:
            refs += [acc["sparse"]["indices"]["bufferView"], acc["sparse"]["values"]["bufferView"]]
        used.update(r for r in refs if r is not None)
    used.update(img["bufferView"] for img in doc.get("images", []) if "bufferView" in img)

    out = bytearray()
    new_views = []
    renumber = {}

    def push(blob, old=None):
        while len(out) % 4:
            out.append(0)
        view = {k: v for k, v in (old or {}).items() if k not in ("byteOffset", "byteLength")}
        view.update({"buffer": 0, "byteOffset": len(out), "byteLength": len(blob)})
        out.extend(blob)
        new_views.append(view)
        return len(new_views) - 1

    for i in sorted(used):
        start = views[i].get("byteOffset", 0)
        renumber[i] = push(data[start:start + views[i]["byteLength"]], views[i])
    for i, acc in enumerate(doc["accessors"]):
        if i in normals:
            n = kept[i]
            at = np.nonzero(np.linalg.norm(n, axis=1) >= NORMAL_EPSILON)[0]
            acc.pop("bufferView", None)
            acc.pop("byteOffset", None)
            acc.pop("sparse", None)
            acc.pop("min", None)
            acc.pop("max", None)
            if not len(at):
                # An accessor needs some data behind it: one zero offset.
                at = np.zeros(1, dtype=np.int64)
                n[0] = 0.0
            acc["sparse"] = {
                "count": len(at),
                "indices": {"bufferView": push(at.astype("<u4").tobytes()), "componentType": 5125},
                "values": {"bufferView": push(n[at].astype("<f4").tobytes())},
            }
            continue
        if "bufferView" in acc:
            acc["bufferView"] = renumber[acc["bufferView"]]
        if "sparse" in acc:
            for part in ("indices", "values"):
                acc["sparse"][part]["bufferView"] = renumber[acc["sparse"][part]["bufferView"]]
    for img in doc.get("images", []):
        if "bufferView" in img:
            img["bufferView"] = renumber[img["bufferView"]]
    doc["bufferViews"] = new_views
    while len(out) % 4:
        out.append(0)
    doc["buffers"] = [{"byteLength": len(out)}]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(out)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(text), b"JSON"))
        f.write(text)
        f.write(struct.pack("<I4s", len(out), b"BIN\0"))
        f.write(out)
