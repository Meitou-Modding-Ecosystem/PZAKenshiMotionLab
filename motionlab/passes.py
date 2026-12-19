# PZA's Kenshi Motion Lab - combat moves from a sparse animation sheet (.move.json). Author: PZA. GPLv3.
#
# synthesize(driver, spec) turns a handful of body STATES at beat times (pelvis, chest, head, hands, feet, blade
# direction, grip) into a full clip on the driver's own skeleton, in four passes:
#   1. Fritsch-Carlson monotone cubics through the beats (no overshoot), feet locked in place (x, y and z) for each
#      stance interval, swing feet carried between their locks in the pelvis's turning frame (so a spin steps round);
#   2. swing arcs: a beat with `arc` moves the weapon hand on a circle in its plane with minimum-jerk timing (an arc
#      may ask for "timing": "strike" instead: it keeps its speed to the hit), plus overlap: the pelvis leads, then the
#      spine, the weapon, the head;
#   3. grounding (knees and body stay above the floor) and clearance: the blade (hand_pos .. hand_pos + blade_len * dir)
#      is kept out of the torso and head capsules, pushing the hand out along the shortest way;
#   4. closed-loop smoothing, up to smooth_iters times: quaternion log-space (rotations) and position-space averaging,
#      never across an impact frame (hit-stops stay sharp), each round followed by pass 3 and the full driver pose,
#      until the pelvis jerk and the largest hip speed change stop improving.
#
# Clean room: the sheet holds only states at beats, contacts and arc numbers. No frame-by-frame curve goes in or out of
# it; everything between the beats is made here. The sheet's units are pelvis heights (H) and degrees, so one sheet fits
# any body. Frame: x = the body's left, y = up, z = forward at the start; the origin is under the pelvis at t = 0.
import copy, json, math
import numpy as np
from . import mathx as mx
from . import bake
from .motion import ClipDef, smoothstep, q_log, q_exp

FORMAT = 'pza.move.spec'
MAX_BEATS = 64
MAX_LEN_S = 30.0
MAX_ABS = 20.0                 # any position / direction number, in pelvis heights
MAX_YAW = 7200.0               # unwrapped yaw: up to 20 turns
MAX_INTERVALS = 64
EASES = ('smooth', 'fall', 'out', 'lin')
GRIPS = ('1h', '1h_R', '1h_L', '2h', 'none')
LEAD_S = {'pelvis': 0.06, 'spine': 0.03, 'weapon': 0.0, 'head': -0.04}   # overlap: pelvis leads, the head trails
TORSO_R, HEAD_R, BLADE_R = 0.12, 0.10, 0.015    # capsule radii, pelvis heights
HILT = 0.08                    # the first part of the blade (hilt / guard, pelvis heights) is allowed near the body
PASS3_TRIES = 8                # pass 3 re-poses a frame at most this many times
ARM_CLEAR = 0.98
SWIVEL_STEP = 8.0              # an elbow's turn round the torso changes at most this many degrees a frame               # an arm counts as out of the torso at this ellipse value (1 = touching)
FOOT_TWIST = 35.0              # degrees the body may turn over a planted foot before the foot pivots with it
AIR_SETTLE = 0.4               # seconds an airborne foot takes to settle into its hanging place (or onto a landing)
SWING_LIFT = 0.07              # a stepping foot's highest lift, pelvis heights
CONVERGE = 0.02                # pass 4 stops when the pelvis jerk and hip speed change improve less than this
VEC = (('pel', 3), ('rot', 3), ('chest', 3), ('head', 3), ('hand_L', 3), ('hand_R', 3), ('foot_L', 3), ('foot_R', 3),
       ('dir', 3), ('roll', 1), ('two', 1))


class SpecError(ValueError):
    pass


# ------------------------------------------------------------------ the sheet
def _vec(v, n, what, lim=MAX_ABS):
    try: a = np.asarray(v, float).reshape(-1)
    except (TypeError, ValueError): raise SpecError('%s: not numbers' % what)
    if a.size != n: raise SpecError('%s: %d numbers wanted, got %d' % (what, n, a.size))
    if not np.all(np.isfinite(a)) or float(np.max(np.abs(a))) > lim: raise SpecError('%s: out of range' % what)
    return [float(x) for x in a]


def _num(v, what, lo, hi):
    try: x = float(v)
    except (TypeError, ValueError): raise SpecError('%s: not a number' % what)
    if not (math.isfinite(x) and lo <= x <= hi): raise SpecError('%s: %r outside %g..%g' % (what, x, lo, hi))
    return x


def _intervals(v, L, what):
    if v is None: return []
    if not isinstance(v, list) or len(v) > MAX_INTERVALS: raise SpecError('%s: a list of at most %d [t0, t1]' % (what, MAX_INTERVALS))
    out, last = [], -1.0
    for iv in v:
        a, b = _vec(iv, 2, what, lim=MAX_LEN_S)
        if not (0.0 <= a < b <= L + 1e-6) or a < last - 1e-9: raise SpecError('%s: [%g, %g] not inside 0..%g, in order' % (what, a, b, L))
        out.append([a, min(b, L)]); last = b
    return out


def load_spec(src):
    """Read and check a .move.json (path, JSON text or dict) -> a full copy where every beat holds every field
    (a beat that leaves a field out keeps the previous beat's: a hand-edited sheet can stay short). SpecError if
    anything is missing, malformed or out of range."""
    if isinstance(src, dict): js = copy.deepcopy(src)
    else:
        try:
            txt = src if isinstance(src, str) and src.lstrip().startswith('{') else open(src, encoding='utf-8').read()
            js = json.loads(txt)
        except (OSError, ValueError) as e: raise SpecError('cannot read the sheet: %s' % e)
    if not isinstance(js, dict) or js.get('format') != FORMAT: raise SpecError('not a %s file' % FORMAT)
    L = _num(js.get('length_s'), 'length_s', 1e-3, MAX_LEN_S)
    beats = js.get('beats')
    if not isinstance(beats, list) or not 2 <= len(beats) <= MAX_BEATS: raise SpecError('beats: 2..%d wanted' % MAX_BEATS)
    first = {'pelvis': {'pos': [0.0, 1.0, 0.0], 'rot_deg': [0.0, 0.0, 0.0]}, 'chest_deg': [0.0, 0.0, 0.0], 'head_deg': [0.0, 0.0, 0.0],
             'hand_rel': {'L': [0.2, -0.05, 0.05], 'R': [-0.2, -0.05, 0.05]}, 'l_foot': [0.1, 0.09, 0.0], 'r_foot': [-0.1, 0.09, 0.0],
             'dir': [0.0, 0.0, 1.0], 'roll_deg': 0.0, 'grip': '1h', 'tag': 'pose', 'ease': 'smooth'}
    out, prev, last_t = [], first, -1.0
    for i, b in enumerate(beats):
        if not isinstance(b, dict): raise SpecError('beat %d: not an object' % i)
        w = 'beat %d' % i
        t = _num(b.get('t'), w + ' t', 0.0, L + 1e-6)
        if t <= last_t: raise SpecError('%s: times must rise' % w)
        last_t = t
        pv = b.get('pelvis', {}) if isinstance(b.get('pelvis', {}), dict) else None
        if pv is None: raise SpecError(w + ' pelvis: not an object')
        pos = _vec(pv['pos'], 3, w + ' pelvis.pos') if 'pos' in pv else prev['pelvis']['pos']
        rot = _vec(pv['rot_deg'], 3, w + ' pelvis.rot_deg', lim=MAX_YAW) if 'rot_deg' in pv else prev['pelvis']['rot_deg']
        if abs(rot[0]) > 180 or abs(rot[2]) > 180: raise SpecError(w + ' pelvis.rot_deg: pitch / roll beyond 180')
        hr = b.get('hand_rel', {})
        if not isinstance(hr, dict): raise SpecError(w + ' hand_rel: not an object')
        hands = {sd: (_vec(hr[sd], 3, '%s hand_rel.%s' % (w, sd)) if sd in hr else prev['hand_rel'][sd]) for sd in 'LR'}
        g = b.get('grip', prev['grip']); e = b.get('ease', 'smooth' if i else 'smooth')
        if g not in GRIPS: raise SpecError('%s grip: one of %s' % (w, ', '.join(GRIPS)))
        if e not in EASES: raise SpecError('%s ease: one of %s' % (w, ', '.join(EASES)))
        d = _vec(b['dir'], 3, w + ' dir') if 'dir' in b else prev['dir']
        if float(np.linalg.norm(d)) < 1e-3: raise SpecError(w + ' dir: zero length')
        nb = {'t': t, 'tag': str(b.get('tag', 'pose'))[:32], 'ease': e, 'grip': g,
              'pelvis': {'pos': pos, 'rot_deg': rot},
              'chest_deg': _vec(b['chest_deg'], 3, w + ' chest_deg', lim=180) if 'chest_deg' in b else prev['chest_deg'],
              'head_deg': _vec(b['head_deg'], 3, w + ' head_deg', lim=180) if 'head_deg' in b else prev['head_deg'],
              'hand_rel': hands,
              'l_foot': _vec(b['l_foot'], 3, w + ' l_foot') if 'l_foot' in b else prev['l_foot'],
              'r_foot': _vec(b['r_foot'], 3, w + ' r_foot') if 'r_foot' in b else prev['r_foot'],
              'dir': d, 'roll_deg': _num(b.get('roll_deg', prev['roll_deg']), w + ' roll_deg', -720, 720)}
        if 'arc' in b and b['arc'] is not None:
            a = b['arc']
            if not isinstance(a, dict) or i == 0: raise SpecError(w + ' arc: an object, not on the first beat')
            n = _vec(a.get('plane_normal'), 3, w + ' arc.plane_normal')
            if float(np.linalg.norm(n)) < 1e-3: raise SpecError(w + ' arc.plane_normal: zero length')
            sd = a.get('sweep_deg')
            if sd is None: sd = {'ccw': 90.0, 'cw': -90.0}.get(a.get('sweep'), None)
            if sd is None: raise SpecError(w + ' arc: sweep_deg (or sweep cw / ccw) wanted')
            nb['arc'] = {'plane_normal': n, 'sweep_deg': _num(sd, w + ' arc.sweep_deg', -340, 340),
                         'sweep': 'ccw' if float(sd) >= 0 else 'cw', 'hand': a.get('hand') if a.get('hand') in ('L', 'R') else None,
                         'timing': 'strike' if a.get('timing') == 'strike' else 'min_jerk'}
        out.append(nb); prev = nb
    if abs(out[0]['t']) > 1e-6 or abs(out[-1]['t'] - L) > 1e-3: raise SpecError('the first beat must be at 0 s and the last at length_s')
    wp = js.get('weapon', {}) or {}
    if not isinstance(wp, dict): raise SpecError('weapon: not an object')
    res = {'format': FORMAT, 'version': int(_num(js.get('version', 1), 'version', 1, 99)), 'name': str(js.get('name', 'move'))[:64],
           'length_s': L, 'beats': out,
           'stance_L': _intervals(js.get('stance_L'), L, 'stance_L'), 'stance_R': _intervals(js.get('stance_R'), L, 'stance_R'),
           'ankle_height': _num(js.get('ankle_height', 0.09), 'ankle_height', 0.0, 0.5),
           'weapon': {'dom': wp.get('dom', 'R') if wp.get('dom', 'R') in ('L', 'R') else None,
                      'blade_len': _num(wp.get('blade_len', 0.85), 'weapon.blade_len', 0.0, 3.0),
                      'grip_sep': _num(wp.get('grip_sep', 0.1), 'weapon.grip_sep', 0.02, 0.5)}}
    if res['weapon']['dom'] is None: raise SpecError('weapon.dom: L or R')
    for k in ('note', 'source'):
        if k in js: res[k] = js[k]
    return res


def mirror_spec(spec):
    """The sheet mirrored left <-> right (x -> -x): a left-handed reference becomes a right-handed move. Kenshi draws a
    held weapon on Bip01 Prop2, the RIGHT hand (F183): a sheet that swings with the left hand shows the sword in the
    other hand in the base game. Positions flip x; turns are axial vectors, so a rotation vector (rx, ry, rz) becomes
    (rx, -ry, -rz): pitch stays, yaw and roll change sign, an arc's plane normal flips the same way and keeps its sweep;
    L and R swap everywhere (hands, feet, contacts, grips, the weapon hand). Mirroring twice gives the sheet back."""
    sp = load_spec(spec); out = copy.deepcopy(sp)
    fx = lambda v: [-v[0], v[1], v[2]]
    ax = lambda v: [v[0], -v[1], -v[2]]
    sw = {'L': 'R', 'R': 'L'}
    for b, o in zip(sp['beats'], out['beats']):
        o['pelvis'] = {'pos': fx(b['pelvis']['pos']), 'rot_deg': [b['pelvis']['rot_deg'][0], -b['pelvis']['rot_deg'][1], -b['pelvis']['rot_deg'][2]]}
        o['chest_deg'] = ax(b['chest_deg']); o['head_deg'] = ax(b['head_deg'])
        o['hand_rel'] = {sw[k]: fx(v) for k, v in b['hand_rel'].items()}
        o['l_foot'], o['r_foot'] = fx(b['r_foot']), fx(b['l_foot'])
        o['dir'] = fx(b['dir']); o['roll_deg'] = -b['roll_deg']
        o['grip'] = {'1h_L': '1h_R', '1h_R': '1h_L'}.get(b['grip'], b['grip'])
        if b.get('arc'):
            o['arc'] = dict(b['arc'], plane_normal=ax(b['arc']['plane_normal']), hand=sw.get(b['arc'].get('hand')) if b['arc'].get('hand') else None)
    out['stance_L'], out['stance_R'] = copy.deepcopy(sp['stance_R']), copy.deepcopy(sp['stance_L'])
    out['weapon']['dom'] = sw[sp['weapon']['dom']]
    out['name'] = (sp['name'] + '_mirrored')[:64]
    return out


# ------------------------------------------------------------------ pass 1: monotone cubics through the beats
class VecTrack:
    """Vectors at times; between keys a Fritsch-Carlson monotone cubic per component (it never overshoots a key, so a
    pose held between two beats stays held). A key's ease says how the segment arrives at it: 'smooth' (flows through),
    'fall' (speeds up into it: an impact; it leaves the previous key at the speed it already has), 'out' (fast start,
    settles in), 'lin'. A key in `stops` (an impact) is left
    from rest: the body stops on the hit."""

    def __init__(self, ts, V, eases=None, stops=None):
        ts = np.asarray(ts, float); V = np.asarray(V, float)
        if V.ndim == 1: V = V[:, None]
        self.ts, self.V = ts, V
        n = len(ts); h = np.maximum(np.diff(ts), 1e-9); self.h = h
        d = np.diff(V, axis=0) / h[:, None]
        m = np.zeros_like(V)
        for i in range(1, n - 1):
            w1 = 2 * h[i] + h[i - 1]; w2 = h[i] + 2 * h[i - 1]
            a, b = d[i - 1], d[i]; ok = (a * b) > 0
            m[i] = np.where(ok, (w1 + w2) / np.where(ok, w1 / np.where(ok, a, 1) + w2 / np.where(ok, b, 1), 1), 0.0)
        self.m0 = np.empty_like(d); self.m1 = np.empty_like(d)
        eases = eases or ['smooth'] * n
        for k in range(n - 1):
            e = eases[k + 1]
            if e == 'fall':                                        # speeds up into the key, leaving the last one at
                m0 = m[k]                                          # the speed it already had (a spin running into a
                m1 = 2 * d[k] - m0                                 # sweep keeps turning): end slope 2d - start, kept
                lo_, hi_ = np.minimum(d[k], 3 * d[k]), np.maximum(d[k], 3 * d[k])   # between d and 3d (no overshoot)
                self.m0[k], self.m1[k] = m0, np.clip(m1, lo_, hi_)
            elif e == 'out': self.m0[k], self.m1[k] = 2 * d[k], 0.0
            elif e == 'lin': self.m0[k], self.m1[k] = d[k], d[k]
            else: self.m0[k], self.m1[k] = m[k], m[k + 1]
        for k in range(n - 1):                                     # a stop (an impact): the next segment leaves it at
            if stops and stops[k]: self.m0[k] = 0.0                # rest, the hit-stop

    def at(self, t):
        ts = self.ts
        if t <= ts[0]: return self.V[0].copy()
        if t >= ts[-1]: return self.V[-1].copy()
        k = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2))
        h = self.h[k]; u = (t - ts[k]) / h
        h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
        return h00 * self.V[k] + h10 * h * self.m0[k] + h01 * self.V[k + 1] + h11 * h * self.m1[k]


def min_jerk(u):
    u = float(np.clip(u, 0.0, 1.0)); return u ** 3 * (10 - 15 * u + 6 * u * u)


def strike(u):
    """Timing of a swing into an impact: starts at rest like min-jerk, reaches the hit still moving (no slow-down
    before contact: the stop IS the impact)."""
    u = float(np.clip(u, 0.0, 1.0)); return 0.5 * min_jerk(u) + 0.5 * u * u


def ry(deg):
    a = np.radians(deg); c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])


def q_body(rot_deg):
    """Pelvis turn from [pitch (+ leans forward), yaw (unwrapped, + turns left), roll]: yaw * pitch * roll."""
    p, y, r = rot_deg
    return mx.norm(mx.q_mul(mx.q_axis_angle([0, 1, 0], np.radians(y)),
                            mx.q_mul(mx.q_axis_angle([1, 0, 0], np.radians(p)), mx.q_axis_angle([0, 0, 1], np.radians(r)))))


def _plane(n, c):
    """The arc's plane normal made square to the chord (so both ends sit on one circle)."""
    n = np.asarray(n, float); cc = float(c @ c)
    if cc > 1e-12: n = n - c * (n @ c) / cc
    nn = float(np.linalg.norm(n))
    return n / nn if nn > 1e-9 else None


def arc_point(a, b, n, sweep_deg, s):
    """The point a fraction s along a circular arc from a to b, turning sweep_deg about n (right hand rule)."""
    a = np.asarray(a, float); b = np.asarray(b, float); c = b - a
    th = np.radians(sweep_deg); nn = _plane(n, c)
    if nn is None or abs(th) < 1e-3 or float(np.linalg.norm(c)) < 1e-9: return a + c * s
    hc = 0.5 * float(np.linalg.norm(c)); perp = mx.norm(np.cross(nn, c))
    O = 0.5 * (a + b) + perp * (hc / np.tan(th / 2))             # perp = n x chord: + sweep turns a toward perp
    return O + mx.q_rotate(mx.q_axis_angle(nn, s * th), a - O)


def arc_dir(d0, d1, n, sweep_deg, s, chord):
    """The blade direction along an arc: turned with the hand about the plane normal, eased onto the end direction."""
    nn = _plane(n, chord); d0 = mx.norm(d0); d1 = mx.norm(d1)
    if nn is None: return mx.norm(d0 * (1 - s) + d1 * s)
    th = np.radians(sweep_deg)
    d = mx.q_rotate(mx.q_axis_angle(nn, s * th), d0)
    fix = mx.q_between(mx.q_rotate(mx.q_axis_angle(nn, th), d0), d1)
    return mx.norm(mx.q_rotate(mx.q_slerp(mx.q_identity(), fix, s), d))


# ------------------------------------------------------------------ pass 3 geometry
def seg_seg(p0, p1, q0, q1):
    """Closest points of segments p0p1 and q0q1 -> (point on p, point on q, distance)."""
    d1 = p1 - p0; d2 = q1 - q0; r = p0 - q0
    a = float(d1 @ d1); e = float(d2 @ d2); f = float(d2 @ r)
    if a < 1e-12 and e < 1e-12: return p0, q0, float(np.linalg.norm(p0 - q0))
    if a < 1e-12: s, t = 0.0, float(np.clip(f / e, 0, 1))
    else:
        c = float(d1 @ r)
        if e < 1e-12: t, s = 0.0, float(np.clip(-c / a, 0, 1))
        else:
            b = float(d1 @ d2); den = a * e - b * b
            s = float(np.clip((b * f - c * e) / den, 0, 1)) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0: t, s = 0.0, float(np.clip(-c / a, 0, 1))
            elif t > 1: t, s = 1.0, float(np.clip((b - c) / a, 0, 1))
    cp, cq = p0 + d1 * s, q0 + d2 * t
    return cp, cq, float(np.linalg.norm(cp - cq))


class _Body:
    """What the passes need of the driver's body."""

    def __init__(self, drv):
        if drv.plan != 'biped' or len(drv.legs) < 2 or len(drv.arms) < 2:
            raise SpecError('combat moves need a person (two legs, two arms; a Kenshi-style Bip01 rig)')
        if not drv.weapon_rig: raise SpecError('the arms have no hand bones to hold a weapon')
        r = drv.rig; self.drv, self.rig = drv, r
        self.root = r.b(drv.map['root']); self.P0 = r.Wrest[self.root][:3, 3].copy(); self.H = float(self.P0[1])
        if self.H <= 1e-3: raise SpecError('the body has no standing height')
        self.leg = {e['side']: e for e, c in drv.legs if e['side'] in 'LR'}
        if set(self.leg) != {'L', 'R'}: raise SpecError('need a left and a right leg')
        self.ankle = {sd: float(drv.rest_tip[e['name']][1]) for sd, e in self.leg.items()}
        # where a foot hangs in the air, from the pelvis in the body's own frame: the rest leg, a touch bent
        self.hang = {sd: (np.asarray(drv.rest_tip[e['name']], float) - self.P0) * 0.97 for sd, e in self.leg.items()}
        self.head = r.b(drv.map['head'])
        nk = drv.map.get('neck'); self.neck = r.idx.get(nk) if nk in r.idx else None

    def capsules(self, W):
        r = self.rig; H = self.H
        top = W[self.neck][:3, 3] if self.neck is not None else W[self.head][:3, 3]
        Rh = W[self.head][:3, :3] / np.linalg.norm(W[self.head][:3, :3], axis=0)
        hb = W[self.head][:3, 3]; ht = hb + Rh @ r.dir_local[self.head] * max(float(r.length[self.head]), 0.12 * H)
        return [('torso', W[self.root][:3, 3], top, TORSO_R * H), ('head', hb, ht, HEAD_R * H)]


# ------------------------------------------------------------------ the synthesis
def _frames(body, spec, fps):
    """Passes 1 and 2: the target channels of every frame (before clearance and smoothing)."""
    H, P0 = body.H, body.P0; L = spec['length_s']; beats = spec['beats']
    n = max(2, int(round(L * fps))); ts = np.linspace(0.0, L, n + 1)
    bt = [b['t'] for b in beats]
    rows = []
    for b in beats:
        rows.append(np.concatenate([b['pelvis']['pos'], b['pelvis']['rot_deg'], b['chest_deg'], b['head_deg'],
                                    b['hand_rel']['L'], b['hand_rel']['R'], b['l_foot'], b['r_foot'],
                                    mx.norm(np.asarray(b['dir'], float)), [b['roll_deg']], [1.0 if b['grip'] == '2h' else 0.0]]))
    tr = VecTrack(bt, np.array(rows), [b['ease'] for b in beats], [b['tag'] == 'impact' for b in beats])
    # the blade direction turns on the sphere between beats (a slerp along the same timing curve), not component by
    # component: forward to backward over the head would pass near zero length and whip round in a frame or two
    prog = VecTrack(bt, np.arange(len(beats), dtype=float), [b['ease'] for b in beats], [b['tag'] == 'impact' for b in beats])
    dirs = [mx.norm(np.asarray(b['dir'], float)) for b in beats]
    def dir_at(t):
        p_ = float(np.clip(prog.at(float(np.clip(t, 0.0, L)))[0], 0.0, len(beats) - 1))
        k_ = min(int(p_), len(beats) - 2); u_ = p_ - k_
        q_ = mx.q_between(dirs[k_], dirs[k_ + 1])
        return mx.norm(mx.q_rotate(mx.q_slerp(mx.q_identity(), q_, u_), dirs[k_]))
    sl, o = {}, 0
    for k, w in VEC: sl[k] = slice(o, o + w); o += w
    def ch(t): return tr.at(float(np.clip(t, 0.0, L)))
    def fade(t): return smoothstep(t / 0.2) * smoothstep((L - t) / 0.2) if L > 0.4 else 0.0
    def world(rel, origin_v, yaw):  return origin_v + ry(yaw) @ (np.asarray(rel, float) * H)
    def pelvis_at(v):
        p = v[sl['pel']]; return np.array([P0[0] + p[0] * H, p[1] * H, P0[2] + p[2] * H])
    # which hand holds the weapon: a beat's own '1h_R' / '1h_L', else the hand it was already in ('2h', '1h'), starting
    # with weapon.dom; 'none' = no weapon in hand. A frame takes the beat it is moving TOWARD (the swing into a '1h_L'
    # hit is the left hand's)
    side, armed, cur = [], [], spec['weapon']['dom']
    for b in beats:
        if b['grip'] in ('1h_R', '1h_L'): cur = b['grip'][-1]
        side.append(cur); armed.append(b['grip'] != 'none')
    def beat_toward(t): return min(int(np.searchsorted(bt, t - 1e-9)), len(beats) - 1)
    impacts = [b['t'] for b in beats if b['tag'] == 'impact']
    # feet: one lock per stance interval (the foot's sheet place at the interval's start, on the ground)
    ah = spec['ankle_height']
    def foot_world(v, sd):
        f = v[sl['foot_' + sd]]
        return np.array([P0[0] + f[0] * H, body.ankle[sd] + max(0.0, f[1] - ah) * H, P0[2] + f[2] * H])
    locks = {}
    for sd in 'LR':
        locks[sd] = []
        for a, b in spec['stance_' + sd]:
            p = foot_world(ch(a), sd); p[1] = body.ankle[sd]; locks[sd].append((a, b, p))
    out = []
    for t in ts:
        f = fade(t)
        v0 = ch(t); vp = ch(t + LEAD_S['pelvis'] * f); vs = ch(t + LEAD_S['spine'] * f); vh = ch(t + LEAD_S['head'] * f)
        pel_w = pelvis_at(v0); yaw_w = float(v0[sl['rot']][1])          # the weapon's own clock
        F = {'t': float(t), 'pel': pelvis_at(vp), 'rot': q_body(vp[sl['rot']]), 'yaw': float(vp[sl['rot']][1]),
             'chest': q_exp(np.radians(vs[sl['chest']])), 'head': q_exp(np.radians(vh[sl['head']])),
             'hand': {sd: world(v0[sl['hand_' + sd]], pel_w, yaw_w) for sd in 'LR'},
             'dir': ry(yaw_w) @ dir_at(t), 'roll': float(v0[sl['roll']][0]),
             'two': float(np.clip(v0[sl['two']][0], 0.0, 1.0)),
             'impact': any(abs(t - ti) <= 0.5 / fps for ti in impacts)}
        kb = beat_toward(t); F['dom'] = side[kb]; F['armed'] = armed[kb]
        dom = F['dom']
        # pass 2: arcs (the hand on a circle in the beat's plane, min-jerk / strike timing), in the turning body frame
        for k in range(1, len(beats)):
            a_ = beats[k].get('arc')
            if not a_ or not (bt[k - 1] < t <= bt[k] + 1e-9): continue
            sd = a_.get('hand') or dom
            u = (t - bt[k - 1]) / max(bt[k] - bt[k - 1], 1e-9)
            s_ = strike(u) if a_.get('timing') == 'strike' else min_jerk(u)
            pa, pb = np.asarray(beats[k - 1]['hand_rel'][sd]), np.asarray(beats[k]['hand_rel'][sd])
            F['hand'][sd] = world(arc_point(pa, pb, a_['plane_normal'], a_['sweep_deg'], s_), pel_w, yaw_w)
            if sd == dom:
                F['dir'] = ry(yaw_w) @ arc_dir(beats[k - 1]['dir'], beats[k]['dir'], a_['plane_normal'], a_['sweep_deg'], s_, pb - pa)
        # feet: locked through a stance; between two locks carried in the pelvis's turning frame, lifted mid-swing
        F['feet'], F['stance'], F['foot_yaw'], F['foot_full'] = {}, set(), {}, {}
        pel0 = pelvis_at(v0); yaw0 = float(v0[sl['rot']][1])
        for sd in 'LR':
            nm = body.leg[sd]['name']; lk = locks[sd]
            cur = next((p for a, b, p in lk if a - 1e-9 <= t <= b + 1e-9), None)
            if cur is not None:
                F['feet'][nm] = cur.copy(); F['stance'].add(nm)
            else:
                prv = [(b, p) for a, b, p in lk if b < t]; nxt = [(a, p) for a, b, p in lk if a > t]
                if prv and nxt:
                    te, pa = prv[-1]; tsn, pb = nxt[0]
                    ve, vn = ch(te), ch(tsn)
                    ra = ry(float(ve[sl['rot']][1])).T @ (pa - pelvis_at(ve)); rb = ry(float(vn[sl['rot']][1])).T @ (pb - pelvis_at(vn))
                    u = (t - te) / max(tsn - te, 1e-9); w = smoothstep(u)
                    turning = pel0 + ry(yaw0) @ (ra * (1 - w) + rb * w)   # carried round with the body (a spin
                    straight = pa * (1 - w) + pb * w                      # steps round), but lifting off and landing
                    r_ = np.sin(np.pi * u) ** 2                           # along the plain path, at rest at both ends
                    p = turning * r_ + straight * (1 - r_)
                    p[1] = body.ankle[sd] + SWING_LIFT * H * np.sin(np.pi * u) ** 2   # lifts and lands at rest
                else:
                    # in the air with no plant ahead (a flight, a fall, a clip that ends airborne) or none behind: the
                    # foot rides WITH the body, in the pelvis's full turn (pitch and roll too), easing over AIR_SETTLE s
                    # from where it left the ground to its hanging place (the rest leg, a touch bent); a foot that will
                    # land eases from hanging onto its plant in the AIR_SETTLE s before it
                    Rb = mx.q_to_m3(q_body(v0[sl['rot']]))
                    hang = pel0 + Rb @ body.hang[sd]
                    if prv:
                        te, pa = prv[-1]; ve = ch(te)
                        rel0 = mx.q_to_m3(q_body(ve[sl['rot']])).T @ (pa - pelvis_at(ve))
                        w = smoothstep((t - te) / AIR_SETTLE)
                        p = pel0 + Rb @ (rel0 * (1 - w) + body.hang[sd] * w)
                    else:
                        p = hang
                    if nxt and not prv:
                        tsn, pb = nxt[0]; w = smoothstep((t - (tsn - AIR_SETTLE)) / AIR_SETTLE)
                        p = p * (1 - w) + pb * w
                    p[1] = max(p[1], body.ankle[sd])
                    F['foot_full'][nm] = smoothstep((t - prv[-1][0]) / AIR_SETTLE) if prv else (1.0 - (smoothstep((t - (nxt[0][0] - AIR_SETTLE)) / AIR_SETTLE) if nxt else 0.0))
                F['feet'][nm] = p
            # a planted foot keeps its own heading until the body has turned more than FOOT_TWIST away from it, then
            # pivots with it (a spin turns on the ball of the foot); a lifted foot faces where the body faces
            def body_yaw(tt): return float(ch(tt + LEAD_S['pelvis'] * fade(tt))[sl['rot']][1])
            def planted_yaw(tt, start): py0 = body_yaw(tt); return py0 - float(np.clip(py0 - body_yaw(start), -FOOT_TWIST, FOOT_TWIST))
            py_ = float(vp[sl['rot']][1])
            iv = next((a for a, b, p_ in lk if a - 1e-9 <= t <= b + 1e-9), None)
            if iv is not None: F['foot_yaw'][nm] = planted_yaw(t, iv)
            else:                                          # in the air (no snap at lift-off or landing)
                prv = [(a, b) for a, b, p_ in lk if b < t]
                nxt = [a for a, b, p_ in lk if a > t]
                if prv and nxt:                            # between two plants: from the heading it lifted with to
                    a0, te = prv[-1]; tsn = nxt[0]          # the body's heading at the landing, eased at both ends,
                    w_ = smoothstep((t - te) / max(tsn - te, 1e-9))   # so it lands without turning
                    F['foot_yaw'][nm] = planted_yaw(te, a0) * (1 - w_) + body_yaw(tsn) * w_
                elif prv:
                    a0, te = prv[-1]; off0 = planted_yaw(te, a0) - body_yaw(te)
                    w_ = smoothstep((t - te) / 0.3)
                    F['foot_yaw'][nm] = py_ + off0 * (1 - w_)
                else: F['foot_yaw'][nm] = py_
        out.append(F)
    return ts, out


def _driver_spec(body, spec, F):
    H = body.H; wp = spec['weapon']; dom = F['dom']; off = 'L' if dom == 'R' else 'R'
    feet = dict(F['feet']); feet['_stance'] = set(F['stance'])
    sp = {'root_offset': tuple(F['pel'] - body.P0), 'root_rot': F['rot'], 'body_rot': F['chest'], 'head_rot': F['head'],
          'feet': feet, 'foot_delta': {nm: mx.q_slerp(mx.q_axis_angle([0, 1, 0], np.radians(y)), F['rot'], F['foot_full'].get(nm, 0.0))
                                       for nm, y in F['foot_yaw'].items()},    # an airborne foot turns with the body
          'knee_floor': 0.035 * H, 'body_floor': 0.03 * H,
          'weapon': {'dom': dom, 'grip_w': F['two'], 'hand_pos': F['hand'][dom].copy(), 'dir': F['dir'].copy(),
                     'roll_deg': F['roll'], 'grip_sep': wp['grip_sep'] * H,
                     'off_pos': F['hand'][off].copy()}}                  # the free hand's place (the hilt pulls it by grip_w)
    if not F['armed']:                                                     # 'none': both hands free, no weapon:
        sp.pop('weapon'); sp['free_hands'] = {sd: F['hand'][sd].copy() for sd in 'LR'}   # the full arm solver places
                                                                                          # them (reach, shoulder, torso)
    return sp


def _pose_all(body, spec, frames, fps):
    """Pass 3 + the full pose of every frame: blade clearance pushes the weapon hand (stored back into the frame, so
    the next smoothing works on the cleared path), then the driver poses it. -> (Q, T, S, W, frame specs, numbers)."""
    drv, H = body.drv, body.H; wp = spec['weapon']
    bl = wp['blade_len'] * H
    Q, T, S, Ws, specs = [], [], [], [], []
    pushes, worst, grip_miss, lock, hand_pushes, arm_e, arm_pushes = 0, float('inf'), 0.0, 0.0, 0, float('inf'), 0
    need = []
    drv.reset()
    for F in frames:
        dom = F['dom']; off = 'L' if dom == 'R' else 'R'
        fwd_tries, last_e = 0, -1.0
        for attempt in range(PASS3_TRIES):
            last = attempt == PASS3_TRIES - 1
            sp = _driver_spec(body, spec, F)
            q, t, s, W = drv.pose(sp, dt=1.0 / fps)
            # (a) hands kept out of the torso (a hand target inside the body would drag the arm through it)
            tor = drv.torso(W); moved = False
            for sd in ((dom, off) if F['armed'] else ('L', 'R')):
                if not F['armed'] or sd == dom or F['two'] < 1.0:
                    np_, m_ = drv.push_out_of_torso(F['hand'][sd], tor)
                    if m_: F['hand'][sd] = np_; moved = True; hand_pushes += 1
            if moved and not last: continue
            # (b) an arm the elbow swivel could not take round the torso (an off-hand reaching across the chest to a
            #     hilt on the far side): both hands come forward, away from the chest, until it clears
            e_min = min(drv._arm_clear(drv.rig.chain_points(ch, W), tor) for e, ch in drv.arms)
            if e_min < ARM_CLEAR and not last and fwd_tries < 3 and e_min > last_e + 0.005:   # (only while it helps)
                fwd = tor[3]; step = 1.5 * (ARM_CLEAR - e_min) * tor[5] + 0.01 * H
                for sd in 'LR': F['hand'][sd] = F['hand'][sd] + fwd * step
                arm_pushes += 1; fwd_tries += 1; last_e = e_min; continue
            if not F['armed']: break
            # (c) the blade kept out of the torso and head capsules
            g = drv.socket_pos(dom, W); d = F['dir']
            p0, p1 = g + HILT * H * d, g + bl * d
            hit = None
            for nm, a, b, R in body.capsules(W):
                cp, cq, dist = seg_seg(p0, p1, a, b)
                gap = dist - (R + BLADE_R * H)
                if hit is None or gap < hit[0]: hit = (gap, cp, cq)
            if bl <= HILT * H or hit is None: break
            if hit[0] >= -1e-4 or last:
                worst = min(worst, hit[0]); break
            nrm = hit[1] - hit[2]
            nrm = nrm / np.linalg.norm(nrm) if np.linalg.norm(nrm) > 1e-9 else mx.q_rotate(F['rot'], [0.0, 0.0, 1.0])
            F['hand'][dom] = F['hand'][dom] + nrm * (-hit[0] + 0.004 * H)
            if F['two'] > 0: F['hand'][off] = F['hand'][off] + nrm * (-hit[0] + 0.004 * H)
            pushes += 1
        if F['armed'] and F['two'] >= 0.999:
            grip_miss = max(grip_miss, float(np.linalg.norm(drv.socket_pos(off, W) - (drv.socket_pos(dom, W) - wp['grip_sep'] * H * F['dir']))))
        tor = drv.torso(W)
        for e, ch in drv.arms:
            arm_e = min(arm_e, drv._arm_clear(drv.rig.chain_points(ch, W), tor))
        for e, ch in drv.legs:
            if e['name'] in F['stance']:
                lock = max(lock, float(np.linalg.norm(drv.rig.chain_points(ch, W)[-1] - F['feet'][e['name']])))
        Q.append(q.copy()); T.append(t.copy()); S.append(s.copy()); Ws.append(W.copy()); specs.append(sp)
        need.append(dict(drv._swivel_prev))
    # the elbow turns round the torso are spread over the neighbouring frames (at most SWIVEL_STEP degrees a frame,
    # starting early instead of snapping when an arm first needs to go round), then every frame is posed again with them
    sides = sorted({sd for d in need for sd in d})
    if sides and any(abs(v) > 1e-6 for d in need for v in d.values()):
        env = {}
        for sd in sides:
            v = np.array([d.get(sd, 0.0) for d in need]); mag = np.abs(v); n_ = len(v); e = np.zeros(n_); sg = np.ones(n_)
            for k in range(n_):
                cand = mag - SWIVEL_STEP * np.abs(np.arange(n_) - k)
                j = int(np.argmax(cand)); e[k] = max(0.0, float(cand[j])); sg[k] = np.sign(v[j]) or 1.0
            env[sd] = e * sg
        Q, T, S, Ws = [], [], [], []
        drv.reset()
        for k, sp in enumerate(specs):
            if 'weapon' in sp: sp['weapon']['swivel'] = {sd: float(env[sd][k]) for sd in sides}
            q, t, s, W = drv.pose(sp, dt=1.0 / fps)
            Q.append(q.copy()); T.append(t.copy()); S.append(s.copy()); Ws.append(W.copy())
        arm_e = float('inf')
        for W in Ws:
            tor = drv.torso(W)
            for e_, ch in drv.arms: arm_e = min(arm_e, drv._arm_clear(drv.rig.chain_points(ch, W), tor))
    nums = {'clearance_pushes': pushes, 'min_blade_clearance_m': (None if worst == float('inf') else round(float(worst), 4)),
            'grip_miss_m': round(grip_miss, 4), 'foot_lock_miss_m': round(lock, 4), 'hand_torso_pushes': hand_pushes,
            'arm_torso_min': round(float(arm_e), 3), 'arm_forward_pushes': arm_pushes}
    return np.array(Q), np.array(T), np.array(S), np.array(Ws), specs, nums


def _metrics(body, Ws, frames, fps):
    root = Ws[:, body.root, :3, 3]
    v = np.diff(root, axis=0) * fps
    dv = np.linalg.norm(np.diff(v, axis=0), axis=1)
    jerk = np.linalg.norm(np.diff(root, n=3, axis=0), axis=1) * fps ** 3 if len(root) > 3 else np.zeros(1)
    sock = np.array([body.drv.socket_pos(F['dom'], W) for W, F in zip(Ws, frames)])
    sharp, speed = [], []
    for k, F in enumerate(frames):
        if F['impact'] and 1 <= k < len(frames) - 1 and frames[k - 1]['dom'] == F['dom'] == frames[k + 1]['dom']:
            vin = float(np.linalg.norm(sock[k] - sock[k - 1])) * fps; vout = float(np.linalg.norm(sock[k + 1] - sock[k])) * fps
            sharp.append(vin / max(vout, 0.05)); speed.append(vin)
    return {'pelvis_jerk': round(float(np.sqrt(np.mean(jerk ** 2))), 3), 'max_hip_dv': round(float(dv.max()) if len(dv) else 0.0, 4),
            'impact_sharpness': round(min(sharp), 3) if sharp else None, 'impact_speed_m_s': round(min(speed), 3) if speed else None}


def _smooth(frames):
    """One round of pass 4: [1 2 1]/4 averaging per channel, positions straight, rotations in quaternion log-space
    about each frame's own value. The clip's first and last frames stay. Impact frames are masked out: every channel
    (body and weapon) keeps its value there, so no window averages the swing in with the stop after it: frames before
    the hit lean on the hit's own pose, frames after it too, and the hit-stop stays sharp."""
    n = len(frames); new = [dict(F, hand=dict(F['hand'])) for F in frames]
    avg = lambda x, y, z: 0.25 * x + 0.5 * y + 0.25 * z
    for k in range(1, n - 1):
        a, F, b = frames[k - 1], frames[k], frames[k + 1]
        nf = new[k]
        if F['impact']: continue                                           # masked: the hit holds
        nf['pel'] = avg(a['pel'], F['pel'], b['pel'])
        for key in ('rot', 'chest', 'head'):
            q0 = F[key]
            la = q_log(mx.q_mul(mx.q_conj(q0), a[key])); lb = q_log(mx.q_mul(mx.q_conj(q0), b[key]))
            nf[key] = mx.norm(mx.q_mul(q0, q_exp(0.25 * la + 0.25 * lb)))
        nf['hand'] = {sd: avg(a['hand'][sd], F['hand'][sd], b['hand'][sd]) for sd in F['hand']}
        nf['dir'] = mx.norm(avg(a['dir'], F['dir'], b['dir']))
        nf['two'] = float(np.clip(avg(a['two'], F['two'], b['two']), 0, 1)); nf['roll'] = float(avg(a['roll'], F['roll'], b['roll']))
    return new


def synthesize(drv, spec, fps=30, smooth_iters=4, name=None):
    """A .move.json (path / text / dict) + a person's Driver -> (bake.Clip, telemetry). The clip carries `world`
    (per-frame world matrices) and `frame_specs` (the driver spec of every frame: clipdef() replays them)."""
    spec = load_spec(spec)
    fps = int(fps)
    if not 5 <= fps <= 120: raise SpecError('fps: 5..120')
    smooth_iters = int(np.clip(smooth_iters, 0, 16))
    body = _Body(drv)
    ts, frames = _frames(body, spec, fps)
    Q, T, S, Ws, specs, nums = _pose_all(body, spec, frames, fps)
    m1 = _metrics(body, Ws, frames, fps); hist = [m1]; used = 0; pushes = nums['clearance_pushes']
    best = (Q, T, S, Ws, specs, nums, m1, 0)
    for it in range(smooth_iters):
        frames = _smooth(frames)
        Q, T, S, Ws, specs, nums = _pose_all(body, spec, frames, fps); pushes += nums['clearance_pushes']
        m = _metrics(body, Ws, frames, fps); hist.append(m)
        bm = best[6]
        gain_j = (bm['pelvis_jerk'] - m['pelvis_jerk']) / max(bm['pelvis_jerk'], 1e-9)
        gain_v = (bm['max_hip_dv'] - m['max_hip_dv']) / max(bm['max_hip_dv'], 1e-9)
        if gain_j > 0 and gain_v > -CONVERGE: best = (Q, T, S, Ws, specs, nums, m, it + 1)   # closed loop: keep the
        if gain_j < CONVERGE and gain_v < CONVERGE: break                                     # best round, stop when
    Q, T, S, Ws, specs, nums, mbest, used = best                                              # it stops improving
    rig = drv.rig; nm = name or spec['name']
    clip = bake.clip_from_frames(rig, nm, ts, Q, T, S, loop=False, speed=0.0, note='combat move from %s' % spec['name'])
    clip.world = Ws; clip.frame_specs = specs; clip.fps = fps
    root = Ws[:, body.root, :3, 3]; trav = root[-1] - root[0]; trav[1] = 0.0
    yaws = [b['pelvis']['rot_deg'][1] for b in spec['beats']]
    hits = [round(b['t'], 4) for b in spec['beats'] if b['tag'] == 'impact']
    tel = {'format': 'pza.move.telemetry', 'name': nm, 'length_s': round(float(ts[-1]), 4), 'fps': fps, 'frames': len(ts),
           'beats': len(spec['beats']), 'hit_frames_s': hits, 'hit_frames': [int(round(h * fps)) for h in hits],
           'passes': {'pass1': m1, 'pass4': mbest, 'smoothing_rounds': used, 'history': hist},
           'travel_m': [round(float(x), 4) for x in trav], 'yaw_turned_deg': round(float(yaws[-1] - yaws[0]), 2),
           'yaw_span_deg': round(float(max(yaws) - min(yaws)), 2),
           'counters': {'clav_lifts': drv.clav_lifts, 'weapon_reach_clamps': drv.weapon_reach_clamps,
                        'knee_floor_hits': drv.knee_floor_hits, 'body_floor_lifts': drv.body_floor_lifts,
                        'hand_releases': drv.hand_releases, 'clearance_pushes': pushes, 'arm_swivels': drv.arm_swivels}}
    tel.update({k: v for k, v in nums.items() if k != 'clearance_pushes'})
    tel['warnings'] = []
    if any(sp_.get('weapon', {}).get('dom') == 'L' for sp_ in specs):
        tel['warnings'].append('left_hand_weapon: some beats hold the weapon in the LEFT hand; Kenshi draws a held weapon on '
                               'Bip01 Prop2 (the right hand), so the base game shows the sword in the other hand. Mirror the '
                               'sheet (passes.mirror_spec, --mirror) unless a mod attaches weapons to the left hand.')
    tel['arm_torso_note'] = 'arm_torso_min: smallest torso ellipse value along the arms (>= 1 = outside the body)'
    return clip, tel


def clipdef(clip):
    """A one-shot ClipDef that replays a synthesized clip through the driver (for check.foot_check / move_check)."""
    specs = clip.frame_specs; fps = clip.fps; L = float(clip.times[-1])
    def fn(t, T): return copy.copy(specs[int(np.clip(round(t * fps), 0, len(specs) - 1))])
    return ClipDef(clip.name, L, fn, loop=False, speed=0.0, note=clip.note)
