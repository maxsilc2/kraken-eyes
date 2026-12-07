"""Eyes as flat discs lying on the tangent plane of a rotating head-sphere.

Each eye is a flat disc on the sphere of radius R, tangent to it at the eye centre.
The head pose (yaw, pitch, roll) rotates the whole 3D patch, and the disc is projected
with weak perspective, so the outline stays a clean ellipse on every turn.
The pupil is a second flat disc sitting a bit deeper than the eye, so it lags
the eye on turns (parallax) and reads as "inside" the eye.

Everything is drawn procedurally every frame: no sprites, no GIFs, no baked frames.
"""

import argparse
import colorsys
import logging
import math
import os
import random
import time

from PIL import Image, ImageChops, ImageDraw, ImageFilter

log = logging.getLogger(__name__)

THEMES = {
    "black": dict(bg=(0, 0, 0), head=(11, 11, 11), head_r=146),
    "white": dict(bg=(250, 250, 250), head=(233, 233, 233), head_r=240),
}
W = H = 320
SS = 2

C = (160.0, 160.0)      # head centre, screen px
R = 146.0               # sphere radius, screen px
THETA_E = 0.46          # eye centre longitude, rad (side -1 = left eye, +1 = right)
EYE_A, EYE_B = 0.45, 0.455        # eye half-axes, fraction of R (horizontal, vertical)
EYE_TILT = 0.10                   # in-plane tilt of the eye ellipse, rad, times side
PUPIL_A, PUPIL_B = 0.48, 0.82     # pupil half-axes, fraction of eye half-axes
PUPIL_TILT = 0.12                 # in-plane tilt of the pupil, rad, times side
PUPIL_RANGE = (0.35, 0.22)        # pupil shift for pupil=(+-1, +-1)
PUPIL_DEPTH = 0.30                # pupil plane sunk along the gaze axis (z), fraction of R
F = 4.0                           # weak perspective focal distance (sphere radii)
N_ARC = 24                        # unused by the eye outline (kept for reference)
N_EDGE = 32                       # eye outline points per edge: 32 bottom + 32 lid
N_PUPIL = 40
SLEEP_U = 0.9                     # sleep arc half-width in eye-local u
SLEEP_CENTER = -0.35              # sleep arc centre line, v at the ends
SLEEP_AMP = 0.30                  # how far the arc bows down in the middle
SLEEP_HALF = 0.07                 # half-thickness of the sleep arc band
DROOP_K = 0.9                     # "roof" droop: both lid corners sag by DROOP_K*lid*droop*u^2
SAD_K = 0.9                       # slant<0 (sadness): outer lid drops by |slant|*SAD_K*q(outer)
SMILE_FLAT = -0.15                # smile=0.5: bottom edge is a flat line at this v (eye units)
SMILE_LIFT = 0.72                 # smile=1: bottom edge rises to 0.72 of the local height
                                  # (band of 0.28 of the open eye height, arch "^")
BLINK_NARROW = 0.25               # blink: eye width shrinks by this fraction (chalice, not a squeeze)
BLINK_PUPIL_DROP = 0.25           # blink: pupil slides down by this much (eye-local v), with the lid
BLINK_PUPIL_H = 0.2               # blink: pupil height shrinks by this fraction
BLINK_SLEEP_E0 = 0.70             # blink above this morphs the open eye into the blink arc
BLINK_ARC_BOTTOM = -1.0           # blink arc: lowest point (eye-local v), on the open eye's bottom edge
PUPIL_SHAPES = ("circle", "cat", "oval", "dot")
BLINK_ARC_DROP = BLINK_ARC_BOTTOM - (SLEEP_CENTER - SLEEP_AMP - SLEEP_HALF)   # v shift of the blink arc

CYAN = (34, 214, 232)
RED = (232, 52, 40)
BLACK = (0, 0, 0)
PUPIL_DARKEN = 0.55

_ARC_T = [math.pi * i / (N_ARC - 1) for i in range(N_ARC)]    # sampled by angle
_PUPIL_T = [2.0 * math.pi * i / N_PUPIL for i in range(N_PUPIL)]


def mix(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def mix_hsv(a, b, t):
    """Blend two RGB colours in HSV: hue runs UP from a to b (cyan 186 deg -> blue -> violet ->
    magenta -> red 363 deg), S and V are linear. No grey midpoint, and no sickly green-yellow
    (v8: the owner did not want the old cyan -> green -> yellow path)."""
    ha, sa, va = colorsys.rgb_to_hsv(*(c / 255.0 for c in a))
    hb, sb, vb = colorsys.rgb_to_hsv(*(c / 255.0 for c in b))
    if hb < ha:
        hb += 1.0   # force the upward path (186 deg -> ~3 + 360 deg)
    h = (ha + (hb - ha) * t) % 1.0
    s = sa + (sb - sa) * t
    v = va + (vb - va) * t
    return tuple(int(round(c * 255.0)) for c in colorsys.hsv_to_rgb(h, s, v))


def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def _matmul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def rotation(yaw, pitch, roll):
    """p' = Rz(roll) . Rx(pitch) . Ry(yaw) . p  (yaw>0 right, pitch>0 up, roll>0 clockwise)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy))
    rx = ((1.0, 0.0, 0.0), (0.0, cp, sp), (0.0, -sp, cp))
    rz = ((cr, sr, 0.0), (-sr, cr, 0.0), (0.0, 0.0, 1.0))
    return _matmul(rz, _matmul(rx, ry))


def _basis(side):
    """Eye frame on the sphere: normal n, in-plane right e1, up e2 (unit, before head rotation)."""
    a = side * THETA_E
    n = (math.sin(a), 0.0, math.cos(a))
    e1 = (math.cos(a), 0.0, -math.sin(a))
    e2 = (0.0, 1.0, 0.0)
    return n, e1, e2


def _smoothstep(x, e0, e1):
    t = _clamp((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def _q(x):
    """Smooth edge weight: 0 on the far edge, 0.25 in the middle, 1 on its own edge."""
    return ((1.0 + x) * 0.5) ** 2


def _lid_cut(side, u, lid, slant, droop):
    """Lid line L(u) in eye-local (u, v), before EYE_TILT, unclamped.
    droop: both outer edges sag symmetrically, the middle stays up (roof shape, "домик").
    slant > 0: the inner edge tenses (anger). slant < 0: the outer edge drops, the inner
    edge stays high (sadness, brows "домиком" to the nose)."""
    s = math.sqrt(max(0.0, 1.0 - u * u))
    if slant >= 0.0:
        tense = slant * 1.1 * _q(-side * u) * s      # inner edge (anger)
    else:
        # sadness: monotone slope down to the outer corner, no s factor (no bumps at tips)
        tense = -slant * SAD_K * _q(side * u)
    return (1.0 - 1.9 * lid - DROOP_K * lid * droop * u * u - tense)


def _visible_interval(side, lid, slant, droop):
    """u-range where the lid is above the bottom edge, L(u) + s(u) > 0.
    The smile bottom edge is -s + k*(L+s) with k < 1, so it lies below the lid exactly
    where L + s > 0: the same interval covers the smile. Ends are the linear-interpolated
    zero crossings. None if the eye is closed."""
    N = 200
    us = [-1.0 + 2.0 * i / N for i in range(N + 1)]
    g = [_lid_cut(side, u, lid, slant, droop) + math.sqrt(max(0.0, 1.0 - u * u)) for u in us]
    pos = [i for i, x in enumerate(g) if x > 0.0]
    if not pos:
        return None
    i0, i1 = pos[0], pos[-1]
    if i0 == 0:
        ua = us[0]
    else:
        a, b = i0 - 1, i0
        ua = us[a] + (us[b] - us[a]) * g[a] / (g[a] - g[b])
    if i1 == N:
        ub = us[N]
    else:
        a, b = i1, i1 + 1
        ub = us[a] + (us[b] - us[a]) * g[a] / (g[a] - g[b])
    return ua, ub


def _smile_bottom(s, lv, smile):
    """Bottom edge v at one u for smile in (0, 1]. s: ellipse half-height, lv: clamped lid.
    0 -> -s (ellipse bottom), 0.5 -> flat line SMILE_FLAT (capped by the lid, so the tips
    stay pointed), 1 -> arch lv - (1 - SMILE_LIFT)*(lv + s), always below the lid."""
    flat = min(SMILE_FLAT, lv)
    if smile <= 0.5:
        return -s + (flat + s) * (smile * 2.0)
    arch = -s + SMILE_LIFT * (lv + s)
    return flat + (arch - flat) * ((smile - 0.5) * 2.0)


def _blend(a, b, ws, wb):
    """Mix two arc coordinates by the sleep weight ws and the blink weight wb.
    Pure sleep (wb = 0) returns a and pure blink (ws = 0) returns b, bit for bit."""
    if wb <= 0.0:
        return a
    if ws <= 0.0:
        return b
    return (ws * a + wb * b) / (ws + wb)


def _arc_target(tu, half, ws, wb):
    """Morph target (u, v) for one arc point. Sleep arc: SLEEP_* as before. Blink arc: the
    same arc, u scaled by (1 - BLINK_NARROW) and moved down by BLINK_ARC_DROP. half is
    -SLEEP_HALF for the bottom edge, +SLEEP_HALF for the lid edge."""
    ts = math.sqrt(max(0.0, 1.0 - (tu / SLEEP_U) ** 2))
    sv = SLEEP_CENTER - SLEEP_AMP * ts + half
    bu = tu * (1.0 - BLINK_NARROW)
    bv = sv + BLINK_ARC_DROP
    return _blend(tu, bu, ws, wb), _blend(sv, bv, ws, wb)


def _outline(side, lid, slant, droop, ws, wb, blink, smile=0.0):
    """Visible eye in eye-local (u, v), before EYE_TILT, or None if the eye is closed.

    Only the u-interval where the lid is above the bottom edge is kept, so there are no
    zero-width slivers at the tips. Bottom edge (u ub -> ua) and lid (u ua -> ub) are
    resampled uniformly in u to 32 points each.
    smile (0..1) moves the bottom edge: ellipse bottom -> flat line -> arch (see
    _smile_bottom). At smile 1 the eye is an arch of thickness 0.28 of its height.
    w (0..1) morphs the polygon into the sleep arc: a thin band that bows like a smile,
    centre line v_c = SLEEP_CENTER - SLEEP_AMP*sqrt(1-(u/SLEEP_U)^2), half-thickness
    SLEEP_HALF. Index k maps to the same band position on both edges.
    """
    iv = _visible_interval(side, lid, slant, droop)
    if iv is None:
        if max(ws, wb) <= 0.0:
            return None
        ua, ub = -SLEEP_U, SLEEP_U      # lid is past the eye: only the closed arc is drawn
    else:
        ua, ub = iv
    w = max(ws, wb)                     # morph weight: eye -> arc
    nar = 1.0 - BLINK_NARROW * blink    # eye narrows while blinking
    M = N_EDGE
    # Resample by angle inside the interval: u = cos t, t uniform from arccos(ua) down
    # to arccos(ub). Dense where the edge turns vertical near the tips.
    ta = math.acos(_clamp(ua, -1.0, 1.0))
    tb = math.acos(_clamp(ub, -1.0, 1.0))
    us = [math.cos(ta + (tb - ta) * k / (M - 1.0)) for k in range(M)]   # ua -> ub
    pts = []
    for k in range(M):                 # bottom edge, u ub -> ua
        f = k / (M - 1.0)
        u = us[M - 1 - k]
        s = math.sqrt(max(0.0, 1.0 - u * u))
        bot = -s
        if smile > 0.0:
            lv = _clamp(_lid_cut(side, u, lid, slant, droop), -s, s)
            bot = _smile_bottom(s, lv, smile)
        un = u * nar
        tu, tv = _arc_target(SLEEP_U * (1.0 - 2.0 * f), -SLEEP_HALF, ws, wb)
        pts.append((un + (tu - un) * w, bot + (tv - bot) * w))
    for k in range(M):                 # lid, same u as the bottom arc, u ua -> ub
        f = k / (M - 1.0)
        u = us[k]
        s = math.sqrt(max(0.0, 1.0 - u * u))
        lv = _clamp(_lid_cut(side, u, lid, slant, droop), -s, s)
        un = u * nar
        tu, tv = _arc_target(SLEEP_U * (2.0 * f - 1.0), SLEEP_HALF, ws, wb)
        pts.append((un + (tu - un) * w, lv + (tv - lv) * w))
    return pts


def _pupil_local(side, pu, pv, pscale, shape="circle", drop=0.0, hs=1.0):
    """Pupil outline in eye-local (u, v), without EYE_TILT. No blink warp: the lid is
    a window and the pupil sits behind it, only clipped by the eye outline.
    drop: eye-local v shift (blink slides the pupil down with the lid), hs: height factor.
    shape: circle (default), cat (narrow vertical slit), oval (tall oval pressed to the
    bottom edge, towards the nose), dot (small round point at the centre)."""
    if shape == "cat":
        c, s = 1.0, 0.0
        ra, rb = 0.30 * PUPIL_A * pscale, 1.1 * PUPIL_B * pscale * hs
        cu = pu * PUPIL_RANGE[0]
        cv = pv * PUPIL_RANGE[1] + drop
    elif shape == "oval":
        c, s = 1.0, 0.0
        ra, rb = 0.75 * PUPIL_A * pscale, 1.05 * PUPIL_B * pscale * hs
        cu = -side * 0.30 + pu * PUPIL_RANGE[0]
        cv = (-1.0 + rb) + pv * PUPIL_RANGE[1] + drop  # bottom edge sits on the eye bottom
    elif shape == "dot":
        c, s = 1.0, 0.0
        ra, rb = 0.12 * pscale, 0.12 * pscale * hs
        cu = pu * PUPIL_RANGE[0]
        cv = pv * PUPIL_RANGE[1] + drop
    else:
        c, s = math.cos(side * PUPIL_TILT), math.sin(side * PUPIL_TILT)
        ra, rb = PUPIL_A * pscale, PUPIL_B * pscale * hs
        cu = -side * 0.15 + pu * PUPIL_RANGE[0]     # rest: slightly inward (towards nose)
        cv = -0.18 + pv * PUPIL_RANGE[1] + drop     # rest: low, bottom touches eye bottom
    pts = []
    for t in _PUPIL_T:
        x = ra * math.cos(t)
        y = rb * math.sin(t)
        u = x * c - y * s + cu
        v = x * s + y * c + cv
        pts.append((u, v))
    return pts


def _eye_pt(u, v, basis, tilt, sw=1.0):
    """Eye-local (u, v) with in-plane tilt (rad) -> 3D point in units of R.
    sw: swell, scales the eye in its own plane about the eye centre."""
    n, e1, e2 = basis
    c, s = math.cos(tilt), math.sin(tilt)
    ur = u * c - v * s
    vr = u * s + v * c
    return tuple(n[i] + EYE_A * sw * ur * e1[i] + EYE_B * sw * vr * e2[i] for i in range(3))


def _pupil_pt(u, v, basis, sw=1.0):
    """Pupil-local (u, v) -> 3D point on the pupil plane. The plane is sunk PUPIL_DEPTH
    along the gaze axis (0,0,1), not along the eye normal, so at rest the pupil sits at
    PUPIL_REST and on head turns it lags the eye (parallax). sw: eye swell (see _eye_pt)."""
    n, e1, e2 = basis
    return (n[0] + EYE_A * sw * u * e1[0] + EYE_B * sw * v * e2[0],
            n[1] + EYE_A * sw * u * e1[1] + EYE_B * sw * v * e2[1],
            n[2] - PUPIL_DEPTH + EYE_A * sw * u * e1[2] + EYE_B * sw * v * e2[2])


def _screen(p, m, off, squash, g):
    """3D point (units of R) -> canvas px. Head rotation, weak perspective, head offset."""
    x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2]
    y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2]
    z = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2]
    k = F / (F - (z - 1.0))
    sx = C[0] + off[0] + R * x * k * squash[0]
    sy = C[1] + off[1] - R * y * k * squash[1]
    return (sx * g, sy * g)


def _per_eye(v):
    """Scalar -> (v, v); pair (left, right) -> (left, right). Index 0 = left, 1 = right."""
    if isinstance(v, (tuple, list)):
        return float(v[0]), float(v[1])
    return float(v), float(v)


def _per_eye_pupil(p):
    """(x, y) -> ((x, y), (x, y)); ((xl, yl), (xr, yr)) -> itself."""
    if isinstance(p[0], (tuple, list)):
        return (float(p[0][0]), float(p[0][1])), (float(p[1][0]), float(p[1][1]))
    return (float(p[0]), float(p[1])), (float(p[0]), float(p[1]))


class EyeRenderer:
    def __init__(self, theme="black", pupil_shape="circle"):
        self.theme = THEMES.get(theme, THEMES["black"])
        if pupil_shape not in PUPIL_SHAPES:
            log.warning("unknown pupil_shape %r, using 'circle'", pupil_shape)
            pupil_shape = "circle"
        self.pupil_shape = pupil_shape

    def render(self, yaw=0.0, pitch=0.0, roll=0.0, off=(0.0, 0.0), squash=(1.0, 1.0),
               blink=0.0, lid=0.0, crescent=0.0, slant=0.0, droop=0.0, pupil=(0.0, 0.0),
               pupil_scale=1.0, heat=0.0, smile=0.0, swell=1.0):
        return self.render_at(W, yaw=yaw, pitch=pitch, roll=roll, off=off, squash=squash,
                              blink=blink, lid=lid, crescent=crescent, slant=slant,
                              droop=droop, pupil=pupil, pupil_scale=pupil_scale, heat=heat,
                              smile=smile, swell=swell)

    def render_at(self, out, yaw=0.0, pitch=0.0, roll=0.0, off=(0.0, 0.0), squash=(1.0, 1.0),
                  blink=0.0, lid=0.0, crescent=0.0, slant=0.0, droop=0.0, pupil=(0.0, 0.0),
                  pupil_scale=1.0, heat=0.0, smile=0.0, swell=1.0):
        """Same as render(), but output is out x out px (used for the large preview).

        Per-eye values (blink, lid, slant, smile, pupil_scale, pupil, swell) accept one value
        for both eyes or a pair (left, right); pupil pair is ((x, y), (x, y)).
        slant in -1..1: > 0 anger (inner brow down), < 0 sadness (outer edge down).
        smile in 0..1: bottom edge lifts, eye becomes an arch "^".
        blink 0..1: the lid comes down from the top (effective lid = lid + (1 - lid) * blink),
        the eye narrows, the pupil slides down, and above BLINK_SLEEP_E0 the eye morphs into
        the sleep arc. swell (default 1): eye and pupil scale about the eye centre.
        """
        eye_color = mix_hsv(CYAN, RED, _clamp(heat))
        pupil_color = mix(eye_color, BLACK, PUPIL_DARKEN)
        blinks = [_clamp(v) for v in _per_eye(blink)]
        lids = [_clamp(v) for v in _per_eye(lid)]
        slants = [_clamp(v, -1.0, 1.0) for v in _per_eye(slant)]
        smiles = [_clamp(v) for v in _per_eye(smile)]
        swells = _per_eye(swell)
        pscales = _per_eye(pupil_scale)
        pupils = [(_clamp(x, -1.0, 1.0), _clamp(y, -1.0, 1.0)) for x, y in _per_eye_pupil(pupil)]
        crescent = _clamp(crescent)
        droop = _clamp(droop)
        m = rotation(yaw, pitch, roll)
        off = (float(off[0]), float(off[1]))
        squash = (float(squash[0]), float(squash[1]))

        g = SS * out / W                   # 320-px design space -> canvas px
        size = int(round(out * SS))
        canvas = Image.new("RGB", (size, size), self.theme["bg"])

        # Head disc: centred on C+off, radius head_r scaled by squash (ellipse).
        hr = self.theme["head_r"]
        hx = (C[0] + off[0]) * g
        hy = (C[1] + off[1]) * g
        ImageDraw.Draw(canvas).ellipse(
            [hx - hr * squash[0] * g, hy - hr * squash[1] * g,
             hx + hr * squash[0] * g, hy + hr * squash[1] * g],
            fill=self.theme["head"],
        )

        for side in (-1.0, 1.0):
            i = 0 if side < 0 else 1
            basis = _basis(side)
            lid_e, slant_e, smile_e, blink_e = lids[i], slants[i], smiles[i], blinks[i]
            sw = swells[i]
            # blink comes down from the top: the lid line moves, the bottom edge stays
            lid_b = lid_e + (1.0 - lid_e) * blink_e
            # sleep-arc morph weight: sleep (crescent) or the closed blink, whichever is more
            w_s = crescent * _smoothstep(lid_e, 0.7, 1.0)          # sleep-arc weight
            w_b = _smoothstep(blink_e, BLINK_SLEEP_E0, 1.0)        # blink-arc weight
            w = max(w_s, w_b)                                      # morph weight
            # pupil fades into the arc colour (sleep) and into the eye colour (big smile)
            pupil_draw = mix(pupil_color, eye_color, max(w, _smoothstep(smile_e, 0.6, 1.0)))
            # Corner rounding radius: round lid corners when open (6*SS); thin shapes (sleep
            # arc, blink line, smile arch) keep a small radius so they do not fade (2*SS).
            blur_r = SS * (2.0 + 4.0 * (1.0 - max(w, blink_e, smile_e)))
            pu, pv = pupils[i]
            outline = _outline(side, lid_b, slant_e, droop, w_s, w_b, blink_e, smile_e)
            if outline is None:            # eye fully closed: nothing to draw
                continue
            tilt = side * EYE_TILT * (1.0 - blink_e) * (1.0 - w)   # horizontal when closed/asleep
            vis = [_screen(_eye_pt(u, v, basis, tilt, sw), m, off, squash, g)
                   for u, v in outline]
            xs = [p[0] for p in vis]
            ys = [p[1] for p in vis]
            pad = 8 * SS                  # room for the rounding blur
            x0 = max(0, int(math.floor(min(xs))) - pad)
            y0 = max(0, int(math.floor(min(ys))) - pad)
            x1 = min(size, int(math.ceil(max(xs))) + pad)
            y1 = min(size, int(math.ceil(max(ys))) + pad)
            if x1 <= x0 or y1 <= y0:
                continue
            box = (x0, y0, x1, y1)
            bsize = (x1 - x0, y1 - y0)

            vmask = Image.new("L", bsize, 0)
            ImageDraw.Draw(vmask).polygon([(x - x0, y - y0) for x, y in vis], fill=255)
            # Round sharp corners where the lid meets the edge: blur, then soft threshold.
            # Straight edges stay put; only convex tips get rounded.
            vmask = vmask.filter(ImageFilter.GaussianBlur(blur_r)).point(
                lambda p: int(255 * _clamp((p - 110) / 36.0)))
            canvas.paste(eye_color, box, vmask)

            pup = [_screen(_pupil_pt(u, v, basis, sw), m, off, squash, g)
                   for u, v in _pupil_local(side, pu, pv, pscales[i], self.pupil_shape,
                                            drop=-BLINK_PUPIL_DROP * blink_e,
                                            hs=1.0 - BLINK_PUPIL_H * blink_e)]
            pmask = Image.new("L", bsize, 0)
            ImageDraw.Draw(pmask).polygon([(x - x0, y - y0) for x, y in pup], fill=255)
            canvas.paste(pupil_draw, box, ImageChops.multiply(pmask, vmask))

        return canvas.resize((out, out), Image.LANCZOS)


def _cell(img, label):
    cell = Image.new("RGB", (W, H + 18), (128, 128, 128))
    cell.paste(img, (0, 18))
    ImageDraw.Draw(cell).text((4, 4), label, fill=(255, 255, 255))
    return cell


def _strip(cells, gap=6):
    width = len(cells) * W + (len(cells) - 1) * gap
    sheet = Image.new("RGB", (width, H + 18), (128, 128, 128))
    for i, c in enumerate(cells):
        sheet.paste(c, (i * (W + gap), 0))
    return sheet


def _sheet_specs():
    yaws = [-0.5 + i / 6.0 for i in range(7)]
    yield "v3_turn", [(f"yaw {y:+.2f}", dict(yaw=y)) for y in yaws]
    yield "v3_pitch_roll", [
        ("pitch -0.30", dict(pitch=-0.3)),
        ("pitch 0", dict()),
        ("pitch +0.30", dict(pitch=0.3)),
        ("roll -0.30", dict(roll=-0.3)),
        ("roll +0.30", dict(roll=0.3)),
    ]
    yield "v5_blink", [(f"blink {b:.2f}", dict(blink=b)) for b in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)]
    yield "v5_blink_combo", [
        ("blink 0.5 lid 0.3", dict(blink=0.5, lid=0.3)),
        ("blink 0.5 droop 1 lid 0.6", dict(blink=0.5, droop=1.0, lid=0.6)),
        ("blink 0.5 smile 0.5", dict(blink=0.5, smile=0.5)),
        ("blink (0, 0.6)", dict(blink=(0, 0.6))),
        ("swell (1.2, 1.0) yaw 0.3", dict(swell=(1.2, 1.0), yaw=0.3)),
    ]
    yield "v3_lid", [
        ("lid 0.3 droop 0", dict(lid=0.3, droop=0.0)),
        ("lid 0.6 droop 1", dict(lid=0.6, droop=1.0)),
        ("lid 0.85 droop 1", dict(lid=0.85, droop=1.0)),
        ("lid 1 cres 1 droop 1", dict(lid=1.0, crescent=1.0, droop=1.0)),
        ("lid 0.3 slant 0.6", dict(lid=0.3, slant=0.6)),
    ]
    yield "v3_heat", [(f"heat {h:g}", dict(heat=h)) for h in (0.0, 0.25, 0.5, 0.75, 1.0)]
    yield "v3_pupil", [
        ("pupil +1,0", dict(pupil=(1, 0))),
        ("pupil -1,0", dict(pupil=(-1, 0))),
        ("pupil 0,+1", dict(pupil=(0, 1))),
        ("pupil 0,-1", dict(pupil=(0, -1))),
        ("pupil_scale 0.75", dict(pupil_scale=0.75)),
    ]
    yield "v3_face", [
        ("smile 0.5", dict(smile=0.5)),
        ("smile 1", dict(smile=1.0)),
        ("slant -0.6 (sad)", dict(slant=-0.6)),
        ("slant -0.6 lid 0.2", dict(slant=-0.6, lid=0.2)),
        ("blink 0,1 (wink)", dict(blink=(0, 1))),
    ]
    yield "v3_looks", [
        ("circle", dict(pupil_shape="circle")),
        ("cat", dict(pupil_shape="cat")),
        ("oval", dict(pupil_shape="oval")),
        ("dot", dict(pupil_shape="dot")),
        ("cat pupil 1,0", dict(pupil_shape="cat", pupil=(1, 0))),
    ]


def preview():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preview")
    os.makedirs(out, exist_ok=True)
    for theme, suffix in (("white", ""), ("black", "_black")):
        r = EyeRenderer(theme=theme)
        path = os.path.join(out, f"v3_rest{suffix}.png")
        r.render_at(640).save(path)
        print(path)
        for name, items in _sheet_specs():
            cells = []
            for label, params in items:
                params = dict(params)
                shape = params.pop("pupil_shape", "circle")
                cells.append(_cell(EyeRenderer(theme, pupil_shape=shape).render(**params), label))
            path = os.path.join(out, f"{name}{suffix}.png")
            _strip(cells).save(path)
            print(path)


def bench(frames=300):
    rng = random.Random(7)
    cases = []
    for i in range(frames):
        c = dict(
            yaw=rng.uniform(-0.5, 0.5),
            pitch=rng.uniform(-0.3, 0.3),
            roll=rng.uniform(-0.3, 0.3),
            off=(rng.uniform(-10, 10), rng.uniform(-8, 8)),
            squash=(rng.uniform(0.95, 1.05), rng.uniform(0.95, 1.05)),
            blink=rng.random(),
            lid=rng.random(),
            crescent=rng.random(),
            slant=rng.uniform(-0.6, 0.6),
            smile=rng.random(),
            pupil=(rng.uniform(-1, 1), rng.uniform(-1, 1)),
            pupil_scale=rng.uniform(0.75, 1.0),
            heat=rng.random(),
        )
        # every other pose: per-eye pairs for blink, lid, slant, smile, pupil, pupil_scale
        if i % 2:
            c["blink"] = (rng.random(), rng.random())
            c["lid"] = (rng.random(), rng.random())
            c["slant"] = (rng.uniform(-1, 1), rng.uniform(-1, 1))
            c["smile"] = (rng.random(), rng.random())
            c["pupil"] = ((rng.uniform(-1, 1), rng.uniform(-1, 1)),
                          (rng.uniform(-1, 1), rng.uniform(-1, 1)))
            c["pupil_scale"] = (rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0))
        cases.append(c)
    for theme in ("white", "black"):
        r = EyeRenderer(theme)
        for c in cases[:10]:
            r.render(**c)
        t0 = time.perf_counter()
        for c in cases:
            r.render(**c)
        ms = (time.perf_counter() - t0) * 1000.0 / len(cases)
        print(f"bench theme={theme}: {len(cases)} frames, mean render() = {ms:.2f} ms")


def main():
    ap = argparse.ArgumentParser(description="eyes on a rotating head-sphere")
    ap.add_argument("--bench", action="store_true", help="time render() over 300 random poses")
    args = ap.parse_args()
    if args.bench:
        bench()
    else:
        preview()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
