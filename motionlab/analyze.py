# PZA's Kenshi Motion Lab - the animation-sheet reader: a reference clip in, a sparse .move.json out.
# Author: PZA. GPLv3.
#
#   python -m motionlab analyze <clip.glb | body.skeleton> -o <out.move.json> [--clip name] [--fps 60]
#
# Reads a skeleton clip from any of the usual rigs (Mixamo, Rigify, SMPL / BlendCap, Rokoko / QuickMagic / DeepMotion,
# Kenshi's own Bip01) and writes what a person would write on an animation sheet: 6-12 beats (when the hands peak and
# stop, the pelvis dips and rises, the body turns), the body's state at each beat, which hand holds the weapon, when
# each foot is planted, and the planes the strikes swing in. Numbers only: positions in pelvis heights and angles in
# degrees at a dozen moments, never a frame-by-frame curve. passes.synthesize() makes a new clip from the sheet.
#
# A noisy video-to-3D capture is smoothed for DETECTION only (contacts, speeds, turns); beat states are read from the
# smoothed body too, so one shaky frame never becomes a beat.
import json, os, re
import numpy as np
from . import mathx as mx
from .passes import FORMAT, load_spec, SpecError

from .reference import RIGS, match_rig, _bare
NEED = ('hips', 'l_thigh', 'r_thigh', 'l_foot', 'r_foot', 'l_hand', 'r_hand', 'head')
GRIP_2H = 0.22                     # hands closer than this (x pelvis height) hold one hilt
IMPACT_DECEL = 15.0                # pelvis heights / s^2: the least deceleration an impact has
IMPACT_SCORE = 12.0                # deceleration x share of speed lost (see analyze)
MAX_FRAMES = 36000                 # 10 minutes at 60 fps: a longer clip is refused, never sampled
MAX_LEN_S = 600.0


class AnalyzeError(ValueError):
    pass


def match_roles(names):
    """(rig family, {role: bone index}) for the rig table that finds the most roles (reference.match_rig);
    AnalyzeError when even the best one misses a role the sheet needs."""
    fam, got = match_rig(names)
    miss = [r for r in NEED if r not in got]
    if miss: raise AnalyzeError('no %s bones found (best match: %s rig)' % (', '.join(miss), fam or 'none'))
    return fam, got


# ------------------------------------------------------------------ reading a clip
WEAPON_BONES = ('prop2', 'weapon', 'sword', 'blade', 'katana', 'prop', 'prop1')   # names of held-weapon bones, best first


def _weapon_rank(bare):
    for i, w in enumerate(WEAPON_BONES):
        if bare == 'bip01 ' + w or bare.endswith(w) or ('weapon' in bare and w == 'weapon'): return i
    return None


def load_clip(path, clip=None, fps=60, rotations=False):
    """(bone names, world positions (frames, bones, 3), times) of a skeleton clip: a .glb (first clip, or `clip`) or
    a Kenshi / Ogre .skeleton (its clip `clip`, or the first). rotations=True adds a 4th value: {bone index: world
    rotations (frames, 3, 3)} for the bones named like a held weapon (Kenshi's Bip01 Prop2, 'weapon', 'sword' ...)."""
    fps = float(fps)
    if not 10 <= fps <= 240: raise AnalyzeError('fps: 10..240')
    if path.lower().endswith('.skeleton'):
        from . import profiles
        m, anims = profiles.skeleton_model(path)
        if not anims: raise AnalyzeError('no animations in %s' % os.path.basename(path))
        name = clip or sorted(anims)[0]
        if name not in anims: raise AnalyzeError('no clip %r (has %d clips)' % (name, len(anims)))
        smp, L = profiles.sampler(m.skeleton, anims, [name])
        sk = m.skeleton
        sample = lambda t: sk.world(smp(t))
    else:
        from .reference import load_reference
        from .bake import sample_read_clip
        from .gltf import read_clips, GlbError
        try:
            sk, nodes, L = load_reference(path)
            if clip:
                rc = read_clips(path)
                if clip not in rc: raise AnalyzeError('no clip %r in the file' % clip)
                nodes = rc[clip]; L = max(float(ch['times'][-1]) for ch in nodes.values())
        except GlbError as e: raise AnalyzeError(str(e))
        sample = lambda t: sk.world(sample_read_clip(sk, nodes, t))
    if not (np.isfinite(L) and 0 < L <= MAX_LEN_S): raise AnalyzeError('clip length %r s (limit %g)' % (L, MAX_LEN_S))
    n = int(round(L * fps)) + 1
    if n > MAX_FRAMES: raise AnalyzeError('too many frames')
    ts = np.linspace(0.0, L, n)
    wb = [i for i, nm in enumerate(sk.names) if _weapon_rank(_bare(nm)) is not None]
    P, ROT = [], {i: [] for i in wb}
    root = next(i for i, p in enumerate(sk.parents) if p < 0)
    Rr0 = sk.world_rest()[root][:3, :3]; Rr0 = Rr0 / np.maximum(np.linalg.norm(Rr0, axis=0), 1e-12)
    for t in ts:
        Wt = sample(t); P.append(Wt[:, :3, 3])
        if t == ts[0]: Rt0 = Wt[root][:3, :3] / np.maximum(np.linalg.norm(Wt[root][:3, :3], axis=0), 1e-12)
        for i in wb: ROT[i].append(Wt[i][:3, :3] / np.maximum(np.linalg.norm(Wt[i][:3, :3], axis=0), 1e-12))
    P = np.array(P)
    if not np.all(np.isfinite(P)) or float(np.max(np.abs(P))) > 1e4: raise AnalyzeError('the clip has broken positions')
    if rotations:
        out = {i: np.array(v) for i, v in ROT.items()}
        out['root_turn'] = Rt0 @ Rr0.T                       # the root's turn from rest at the first frame (facing)
        return list(sk.names), P, ts, out
    return list(sk.names), P, ts


def _smooth(x, sigma):
    """Gaussian smoothing along time (frames), edges held; for detection, never written out."""
    if sigma <= 0: return x
    r = int(3 * sigma) + 1; k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode='valid'), 0, pad)


def _frame(side, up):
    """Orthonormal body frame [left, up, forward] (columns) from a left-right axis and an up axis."""
    up = mx.norm(up); left = mx.norm(side - up * (side @ up)); fwd = np.cross(left, up)
    return np.column_stack([left, up, fwd])


def _rotvec_deg(R):
    return np.degrees(mx.q_log(mx.m3_to_q(R)))


def _peaks(v, min_prom):
    """Indices of local maxima of v standing min_prom above their surroundings."""
    out = []
    for k in range(1, len(v) - 1):
        if v[k] >= v[k - 1] and v[k] > v[k + 1]:
            lo_l = v[max(0, k - 30):k].min() if k > 0 else v[k]; lo_r = v[k + 1:k + 31].min()
            if v[k] - max(lo_l, lo_r) >= min_prom: out.append(k)
    return out


def _intervals(mask, ts, min_len=0.1, gap=0.08):
    iv, k = [], 0
    while k < len(mask):
        if mask[k]:
            j = k
            while j + 1 < len(mask) and mask[j + 1]: j += 1
            iv.append([float(ts[k]), float(ts[j])]); k = j + 1
        else: k += 1
    merged = []
    for a, b in iv:
        if merged and a - merged[-1][1] <= gap: merged[-1][1] = b
        else: merged.append([a, b])
    return [[round(a, 3), round(b, 3)] for a, b in merged if b - a >= min_len]


# ------------------------------------------------------------------ the sheet
def analyze(path, clip=None, fps=60, max_beats=12, min_beats=6, name=None, noise=None):
    """Read a reference clip and return its .move.json sheet (a dict, checked by passes.load_spec)."""
    names, P, ts, ROT = load_clip(path, clip, fps, rotations=True)
    fam, R = match_roles(names)
    fps = float(fps); n = len(ts); L = float(ts[-1])
    sig = noise if noise is not None else 1.5                      # frames; ~25 ms at 60 fps
    def at(role): return _smooth(P[:, R[role]], sig)
    hips = at('hips'); lt, rt = at('l_thigh'), at('r_thigh')
    toe = {s: at(s + '_toe') if (s + '_toe') in R else at(s + '_foot') for s in 'lr'}
    foot = {s: at(s + '_foot') for s in 'lr'}
    hand = {s: at(s + '_hand') for s in 'lr'}
    elbow = {s: at(s + '_elbow') if (s + '_elbow') in R else None for s in 'lr'}
    head = at('head'); neck = at('neck') if 'neck' in R else head
    chest = at('chest') if 'chest' in R else 0.5 * (hips + neck)
    shl = {s: at(s + '_shoulder') if (s + '_shoulder') in R else chest for s in 'lr'}
    up_w = np.array([0.0, 1.0, 0.0])
    ground = float(min(np.minimum(toe['l'][:, 1], foot['l'][:, 1]).min(), np.minimum(toe['r'][:, 1], foot['r'][:, 1]).min()))
    H0 = float(hips[0, 1] - ground)
    if H0 <= 1e-3: raise AnalyzeError('the pelvis starts on the ground: no standing height to measure from')
    # the start frame: origin under the pelvis, x = left, y = up, z = forward
    # facing at the start: the ROOT's turn from rest (rest faces +Z), so a clip that opens in a stance with the hips
    # turned keeps that turn in the pelvis angles instead of turning the whole move (the character faces its root's way
    # in game); a root with no usable facing falls back to the hips' left-right line
    f0 = ROT['root_turn'] @ np.array([0.0, 0.0, 1.0]); f0[1] = 0.0
    if np.linalg.norm(f0) > 0.3:
        f0 = f0 / np.linalg.norm(f0); B = _frame(np.cross(up_w, f0), up_w)
    else: B = _frame(lt[0] - rt[0], up_w)
    org = np.array([hips[0, 0], ground, hips[0, 2]])
    def body(p): return (np.asarray(p) - org) @ B / H0              # world -> sheet units (rows)
    # pelvis frame per frame, its turn against the start (yaw unwrapped, then pitch / roll)
    Fp = np.array([_frame(lt[k] - rt[k], chest[k] - hips[k]) for k in range(n)])
    D = np.array([B.T @ Fp[k] for k in range(n)])                  # the pelvis's turn from upright, facing the start
    yaw = np.degrees(np.unwrap(np.arctan2(D[:, 0, 2], D[:, 2, 2])))
    pitch, roll = np.zeros(n), np.zeros(n)
    for k in range(n):
        M = ry_m(-yaw[k]) @ D[k]
        pitch[k] = np.degrees(np.arctan2(M[2, 1], M[1, 1])); roll[k] = np.degrees(np.arctan2(-M[0, 1], np.hypot(M[1, 1], M[2, 1])))
    Fc = np.array([_frame(shl['l'][k] - shl['r'][k], neck[k] - chest[k]) for k in range(n)])
    Fh = np.array([_frame(shl['l'][k] - shl['r'][k], head[k] - neck[k]) for k in range(n)])
    # speeds (sheet units / s) and contacts
    def speed(x): v = np.gradient(x, ts, axis=0); return np.linalg.norm(v, axis=1)
    hsp = {s: speed(hand[s]) / H0 for s in 'lr'}
    stance = {}
    for s in 'lr':
        lowp = np.minimum(toe[s][:, 1], foot[s][:, 1]) - ground
        fs = speed(np.column_stack([foot[s][:, 0], foot[s][:, 2], foot[s][:, 2] * 0])) / H0
        stance[s] = _intervals((lowp < 0.06 * H0) & (fs < 0.35), ts)
    # ---- beats: candidates with priorities
    cand = [(0.0, 9, 'start'), (L, 9, 'end')]
    act = np.maximum(hsp['l'], hsp['r'])
    vmax = float(act.max()) if n else 0.0
    impacts = []
    for k in _peaks(act, max(0.4, 0.25 * vmax)):
        cand.append((float(ts[k]), 5, 'strike'))
    # an impact: the weapon hand (the one that travels furthest) is moving fast (>= 1 pelvis height / s) just before
    # and stops hard: its time is where it slows hardest (the contact). Score = deceleration x the share of speed lost
    # in 0.08 s; a windup slowing into the top of its swing loses speed too, but gently (score ~8 vs >= 17 for a hit)
    plen = {s: float(np.sum(np.linalg.norm(np.diff(hand[s], axis=0), axis=1))) for s in 'lr'}
    dom = 'R' if plen['r'] >= plen['l'] else 'L'
    # a held-weapon bone (Kenshi's Bip01 Prop2, or one named weapon / sword / blade) that stays near a hand: the weapon
    # is in THAT hand, its grip point is the bone, and the blade runs along the bone (Kenshi: local +Y, F183); mocap
    # with no weapon bone falls back to the hands
    wsock = None
    for i in sorted((i for i in ROT if isinstance(i, int)), key=lambda i: (_weapon_rank(_bare(names[i])), i)):
        sp_ = _smooth(P[:, i], sig); dl = {sd: float(np.median(np.linalg.norm(sp_ - hand[sd], axis=1))) for sd in 'lr'}
        sd = min(dl, key=dl.get)
        if dl[sd] < 0.25 * H0:
            Rw = ROT[i]
            if fam == 'kenshi': ax = np.array([0.0, 1.0, 0.0])
            else:                                                     # the bone axis that points along the forearm
                e_ = elbow[sd] if elbow[sd] is not None else shl[sd]
                fa = mx.norm(hand[sd] - e_)
                axes = [np.eye(3)[j] * g_ for j in range(3) for g_ in (1.0, -1.0)]
                ax = max(axes, key=lambda a: float(np.mean(np.einsum('kij,j,ki->k', Rw, a, fa))))
            wsock = {'side': sd.upper(), 'pos': sp_, 'R': Rw, 'axis': ax, 'bone': names[i]}
            dom = sd.upper(); break
    av = hsp[dom.lower()]
    decel = -np.gradient(av, ts)
    wb, wa = max(1, int(round(0.07 * fps))), max(1, int(round(0.08 * fps)))
    for k in _peaks(decel, 10.0):
        if k - wb < 0 or k + wa >= n: continue
        vin, vout = float(av[k - wb]), float(av[k + wa])
        if vin >= 1.0 and decel[k] >= IMPACT_DECEL and decel[k] * (1.0 - vout / vin) >= IMPACT_SCORE:
            # a hand stopping while it travels UP or BACK (in the turning body frame) is the top of a windup, not a
            # hit: strikes land moving down, out or forward
            # (UP is in the world; BACK is against the turning body, and only while the body is not turning fast: at the
            # end of a spin the body carries the hand round, and a hand trailing a leading pelvis is a sweep, not an arm
            # drawing back)
            hd_ = hand[dom.lower()]
            wv = hd_[k] - hd_[k - wb]; wv = wv / max(np.linalg.norm(wv), 1e-9)
            rel_k = lambda j: ry_m(yaw[j]).T @ (B.T @ (hd_[j] - hips[j]))
            yv = rel_k(k) - rel_k(k - wb); yv = yv / max(np.linalg.norm(yv), 1e-9)
            spinning = abs(float(yaw[k] - yaw[k - wb])) / max(float(ts[k] - ts[k - wb]), 1e-9) > 90.0
            if wv[1] > 0.5 or (yv[2] < -0.6 and not spinning):
                cand.append((float(ts[k]), 6, 'windup')); continue
            impacts.append(k); cand.append((float(ts[k]), 8, 'impact'))
            h = k + wa                                             # a hit-stop: the hand stays slow after it
            while h + 1 < n and av[h + 1] < 0.35 * vin and ts[h + 1] - ts[k] < 0.5: h += 1
            if ts[h] - ts[k] > 0.15: cand.append((float(ts[h]), 6, 'hold'))
    py = (hips[:, 1] - ground) / H0
    for k in _peaks(py, 0.03): cand.append((float(ts[k]), 4, 'rise'))
    for k in _peaks(-py, 0.03): cand.append((float(ts[k]), 4, 'dip'))
    yr = np.abs(np.gradient(yaw, ts))
    turning = yr > 90.0
    for a, b in _intervals(turning, ts, min_len=0.08, gap=0.05):
        cand += [(a, 3, 'turn'), (b, 3, 'turn')]
        ka, kb = int(round(a * fps)), int(round(b * fps))
        sweep = yaw[min(kb, n - 1)] - yaw[min(ka, n - 1)]
        for j in range(1, int(abs(sweep) // 150) + 1):            # a spin keeps a beat every 150 degrees, so the
            target = yaw[ka] + np.sign(sweep) * 150.0 * j         # unwrapped yaw has no shortcut between beats
            kk = ka + int(np.argmin(np.abs(yaw[ka:kb + 1] - target)))
            cand.append((float(ts[kk]), 7, 'spin'))
    gap = max(0.08, L / (3 * max_beats))
    chosen = []
    for t, pr, tag in sorted(cand, key=lambda c: (-c[1], c[0])):
        if any(abs(t - c[0]) < gap for c in chosen):
            continue
        chosen.append((t, pr, tag))
    keep = [c for c in chosen if c[2] in ('start', 'end')]
    rest = sorted([c for c in chosen if c[2] not in ('start', 'end')], key=lambda c: -c[1])[:max(0, max_beats - 2)]
    chosen = sorted(keep + rest)
    while len(chosen) < min_beats:                                 # fill the widest gaps with plain pose beats
        g = max(range(len(chosen) - 1), key=lambda i: chosen[i + 1][0] - chosen[i][0])
        chosen.insert(g + 1, (0.5 * (chosen[g][0] + chosen[g + 1][0]), 1, 'pose'))
    # ---- the weapon hand and the grip at each beat
    ds, os_ = dom.lower(), ('l' if dom == 'R' else 'r')
    def yawm(k): return ry_m(yaw[k])
    beats, prev_k, hand_side = [], 0, dom
    imp_t = {round(float(ts[j]), 6) for j in impacts}
    for t, pr, tag in chosen:
        k = int(np.clip(round(t * fps), 0, n - 1))
        Yk = yawm(k)
        rel = lambda p: [round(float(x), 4) for x in Yk.T @ (body(p[k]) - body(hips[k]))]
        hd = float(np.linalg.norm(hand['l'][k] - hand['r'][k])) / H0
        # the grip from how far apart the hands are (pelvis heights): together on a hilt = 2H; apart = one-handed, in
        # the hand that is working (faster over +-0.25 s). The hand only changes when the other one is clearly busier
        # (1.5x), so a still moment does not flip it
        if hd < GRIP_2H: grip = '2h'
        elif wsock is not None: grip = '1h_' + wsock['side']          # the weapon bone says which hand
        else:
            w = slice(max(0, k - int(0.25 * fps)), min(n, k + int(0.25 * fps) + 1))
            act_s = {sd: float(hsp[sd.lower()][w].mean()) for sd in 'LR'}
            o = 'L' if hand_side == 'R' else 'R'
            if act_s[o] > 1.5 * act_s[hand_side] + 1e-6: hand_side = o
            grip = '1h_' + hand_side
        if wsock is not None:
            dvec = wsock['R'][k] @ wsock['axis']                      # the real blade
        elif grip == '2h':
            dvec = hand[ds][k] - hand[os_][k]
        else:
            e = elbow[ds]; dvec = hand[ds][k] - (e[k] if e is not None else shl[ds][k])
        dvec = Yk.T @ (B.T @ mx.norm(dvec))
        chest_rel = Fp[k].T @ Fc[k]; head_rel = Fc[k].T @ Fh[k]
        b = {'t': round(float(ts[k]) if tag not in ('end',) else L, 4), 'tag': 'impact' if tag == 'impact' else tag,
             'ease': 'fall' if tag == 'impact' else ('lin' if tag == 'hold' else 'smooth'), 'grip': grip,
             'pelvis': {'pos': [round(float(x), 4) for x in body(hips[k])], 'rot_deg': [round(float(pitch[k]), 2), round(float(yaw[k]), 2), round(float(roll[k]), 2)]},
             'chest_deg': [round(float(x), 2) for x in _rotvec_deg(chest_rel)],
             'head_deg': [round(float(x), 2) for x in _rotvec_deg(head_rel)],
             'hand_rel': {sd.upper(): rel(wsock['pos'] if (wsock is not None and wsock['side'] == sd.upper()) else hand[sd]) for sd in 'lr'},
             'l_foot': [round(float(x), 4) for x in body(foot['l'][k])], 'r_foot': [round(float(x), 4) for x in body(foot['r'][k])],
             'dir': [round(float(x), 4) for x in mx.norm(dvec)]}
        b['pelvis']['pos'][1] = round(float(py[k]), 4)
        if beats and tag == 'impact' or (beats and path_len(hand[ds], prev_k, k) > 0.6 * H0):
            arc = _arc(hand[ds], hips, yaw, B, H0, prev_k, k)
            if arc:
                if tag == 'impact': arc['timing'] = 'strike'     # it reached the hit still moving (a hard stop)
                b['arc'] = arc
        beats.append(b); prev_k = k
    beats[0]['t'] = 0.0; beats[-1]['t'] = round(L, 4)
    ank = [float(foot[s][k, 1] - ground) / H0 for s in 'lr' for a, b_ in stance[s] for k in [int(round(0.5 * (a + b_) * fps))]]
    sheet = {'format': FORMAT, 'version': 1, 'name': name or os.path.splitext(os.path.basename(path))[0][:64],
             'note': 'Read by the Motion Lab: beats, contacts and arcs only (no frame curves).',
             'source': {'rig': fam, 'fps': fps, 'frames': n, 'file': os.path.basename(path),
                        'weapon_bone': wsock['bone'] if wsock is not None else None},
             'length_s': round(L, 4), 'ankle_height': round(float(np.median(ank)) if ank else 0.09, 4),
             'weapon': {'dom': dom, 'blade_len': 0.85, 'grip_sep': 0.1},
             'stance_L': stance['l'], 'stance_R': stance['r'], 'beats': beats}
    load_spec(sheet)                                               # the sheet must read back
    return sheet


def ry_m(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def path_len(p, a, b):
    return float(np.sum(np.linalg.norm(np.diff(p[a:b + 1], axis=0), axis=1))) if b > a else 0.0


def _arc(hand, hips, yaw, B, H0, a, b):
    """The plane a hand swings in between frames a and b (in the turning body frame) and how far it turns about the
    circle that best fits the path in that plane; None when the path is not a clean arc (not flat, nearly straight,
    a poor circle, or turning back on itself)."""
    if b - a < 3: return None
    rel = np.array([ry_m(yaw[k]).T @ (B.T @ (hand[k] - hips[k])) / H0 for k in range(a, b + 1)])
    c = rel.mean(axis=0); U, S, Vt = np.linalg.svd(rel - c)
    if S[0] < 1e-6 or S[2] / S[0] > 0.35: return None
    nrm = Vt[2]; e1 = Vt[0]; e2 = np.cross(nrm, e1)
    x, y = (rel - c) @ e1, (rel - c) @ e2
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])         # Kasa circle fit in the plane
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = sol[0], sol[1]; r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0)))
    if not (1e-3 < r < 2.5): return None
    if float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2))) > 0.15 * r: return None
    ang = np.unwrap(np.arctan2(y - cy, x - cx)); step = np.diff(ang)
    sweep = float(np.degrees(ang[-1] - ang[0]))
    if abs(sweep) < 20 or float(np.abs(step[np.sign(step) != np.sign(sweep)]).sum()) > 0.25 * abs(np.radians(sweep)): return None
    if abs(sweep) > 340: sweep = float(np.sign(sweep) * 340)
    return {'plane_normal': [round(float(x), 4) for x in nrm], 'sweep': 'ccw' if sweep >= 0 else 'cw', 'sweep_deg': round(sweep, 1)}


# ------------------------------------------------------------------ the clean-room check
def audit(sheet, reference=None, synth_world=None, synth_names=None, clip=None, fps=60):
    """Independence report. The sheet: how many numbers it holds against the reference's samples, and that no field is
    a curve (any list longer than 3 numbers outside the contact intervals is flagged). With synth_world (the clip made
    from the sheet, world matrices per frame, its bone names) and the reference: how often the made clip sits on the
    reference's own pose (role positions within 1% of the pelvis height in the same frame) - beats only, ideally."""
    sheet = load_spec(sheet) if not isinstance(sheet, dict) or 'beats' not in sheet else sheet
    nums, long_lists = 0, []
    def walk(x, path):
        nonlocal nums
        if isinstance(x, dict):
            for k, v in x.items(): walk(v, path + '.' + str(k))
        elif isinstance(x, list):
            flat = all(isinstance(v, (int, float)) for v in x)
            if flat and len(x) > 3 and not re.search(r'stance_[LR]', path): long_lists.append(path)
            for i, v in enumerate(x): walk(v, path + '[%d]' % i)
        elif isinstance(x, (int, float)) and not isinstance(x, bool): nums += 1
    walk({k: v for k, v in sheet.items() if k not in ('source', 'note')}, '')
    rep = {'sheet_numbers': nums, 'curve_like_fields': long_lists, 'beats': len(sheet['beats'])}
    if reference is not None:
        names, P, ts = load_clip(reference, clip, fps)
        rep['reference_samples'] = int(P.size); rep['density'] = round(nums / max(P.size, 1), 5)
        if synth_world is not None and synth_names is not None:
            fam, R = match_roles(names); fam2, R2 = match_roles(synth_names)
            sw = np.asarray(synth_world)[:, :, :3, 3]
            m = min(len(sw), len(P)); idx_r = np.linspace(0, len(P) - 1, m).astype(int); idx_s = np.linspace(0, len(sw) - 1, m).astype(int)
            H = float(P[0, R['hips'], 1] - P[:, [R['l_foot'], R['r_foot']], 1].min())
            roles = [r for r in ('hips', 'l_hand', 'r_hand', 'l_foot', 'r_foot', 'head') if r in R and r in R2]
            def norm_pose(X, RR, k): return np.array([X[k, RR[r]] - X[k, RR['hips']] for r in roles])
            same = sum(1 for a, b in zip(idx_r, idx_s) if np.abs(norm_pose(P, R, a) - norm_pose(sw, R2, b)).max() < 0.01 * H)
            rep['frames_on_reference_pose'] = round(same / max(m, 1), 4)
    rep['independent'] = not long_lists and rep.get('density', 0.0) < 0.05
    return rep


def main(path, out, clip=None, fps=60, log=print, mirror=False):
    sheet = analyze(path, clip=clip, fps=fps)
    if mirror:
        from .passes import mirror_spec
        sheet = mirror_spec(sheet)
    if any(b['grip'] == '1h_L' for b in sheet['beats']):
        log('note: the weapon is in the LEFT hand at some beats; Kenshi draws held weapons in the right hand (use --mirror)')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f: json.dump(sheet, f, indent=1)
    log('wrote %s (%s rig, %.2f s, %d beats, %d impacts)' % (out, sheet['source']['rig'], sheet['length_s'], len(sheet['beats']),
                                                             sum(1 for b in sheet['beats'] if b['tag'] == 'impact')))
    return sheet
