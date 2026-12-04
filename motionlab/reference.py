# PZA's Kenshi Motion Lab - reference clips (Mixamo downloads converted with tools/fbx_to_glb.py, Rigify, SMPL /
# BlendCap, Rokoko / QuickMagic / DeepMotion exports, Kenshi's own Bip01): load a skeleton-only .glb, map its bones to
# roles whatever the rig names them, and measure falls / knockdowns, get-ups, rolls, jumps. Only NUMBERS come out
# (timings, heights relative to the body, angles, contact times); no animation data is kept. Author: PZA. GPLv3.
import re
import numpy as np
from . import mathx as mx
from .gltf import read_glb_raw, read_clips, node_worlds, node_local, GlbError, _at
from .model import Skeleton

# role -> candidate bone names (matched case-insensitively, after any 'prefix:' or 'prefix|')
RIGS = {
    'mixamo': {'hips': ['Hips'], 'spine': ['Spine'], 'chest': ['Spine2', 'Spine1'], 'neck': ['Neck'], 'head': ['Head'], 'head_top': ['HeadTop_End'],
               'l_thigh': ['LeftUpLeg'], 'l_knee': ['LeftLeg'], 'l_foot': ['LeftFoot'], 'l_toe': ['LeftToeBase'],
               'r_thigh': ['RightUpLeg'], 'r_knee': ['RightLeg'], 'r_foot': ['RightFoot'], 'r_toe': ['RightToeBase'],
               'l_shoulder': ['LeftArm'], 'l_elbow': ['LeftForeArm'], 'l_hand': ['LeftHand'],
               'r_shoulder': ['RightArm'], 'r_elbow': ['RightForeArm'], 'r_hand': ['RightHand']},
    'rigify': {'hips': ['DEF-spine', 'ORG-spine'], 'spine': ['DEF-spine.001'], 'chest': ['DEF-spine.003', 'DEF-spine.002'],
               'neck': ['DEF-spine.004'], 'head': ['DEF-spine.006', 'DEF-spine.005'],
               'l_thigh': ['DEF-thigh.L'], 'l_knee': ['DEF-shin.L'], 'l_foot': ['DEF-foot.L'], 'l_toe': ['DEF-toe.L'],
               'r_thigh': ['DEF-thigh.R'], 'r_knee': ['DEF-shin.R'], 'r_foot': ['DEF-foot.R'], 'r_toe': ['DEF-toe.R'],
               'l_shoulder': ['DEF-upper_arm.L'], 'l_elbow': ['DEF-forearm.L'], 'l_hand': ['DEF-hand.L'],
               'r_shoulder': ['DEF-upper_arm.R'], 'r_elbow': ['DEF-forearm.R'], 'r_hand': ['DEF-hand.R']},
    'smpl': {'hips': ['Pelvis', 'pelvis', 'm_avg_Pelvis'], 'spine': ['Spine1', 'spine1', 'm_avg_Spine1'],
             'chest': ['Spine3', 'spine3', 'm_avg_Spine3'], 'neck': ['Neck', 'neck', 'm_avg_Neck'], 'head': ['Head', 'head', 'm_avg_Head'],
             'l_thigh': ['L_Hip', 'left_hip', 'm_avg_L_Hip'], 'l_knee': ['L_Knee', 'left_knee', 'm_avg_L_Knee'],
             'l_foot': ['L_Ankle', 'left_ankle', 'm_avg_L_Ankle'], 'l_toe': ['L_Foot', 'left_foot', 'm_avg_L_Foot'],
             'r_thigh': ['R_Hip', 'right_hip', 'm_avg_R_Hip'], 'r_knee': ['R_Knee', 'right_knee', 'm_avg_R_Knee'],
             'r_foot': ['R_Ankle', 'right_ankle', 'm_avg_R_Ankle'], 'r_toe': ['R_Foot', 'right_foot', 'm_avg_R_Foot'],
             'l_shoulder': ['L_Shoulder', 'left_shoulder', 'm_avg_L_Shoulder'], 'l_elbow': ['L_Elbow', 'left_elbow', 'm_avg_L_Elbow'],
             'l_hand': ['L_Wrist', 'left_wrist', 'm_avg_L_Wrist'],
             'r_shoulder': ['R_Shoulder', 'right_shoulder', 'm_avg_R_Shoulder'], 'r_elbow': ['R_Elbow', 'right_elbow', 'm_avg_R_Elbow'],
             'r_hand': ['R_Wrist', 'right_wrist', 'm_avg_R_Wrist']},
    # Rokoko / QuickMagic / DeepMotion exports mostly use these (or Mixamo's names, matched above)
    'rokoko': {'hips': ['Hips', 'hip', 'pelvis'], 'spine': ['Spine', 'spine', 'abdomen'], 'chest': ['Spine2', 'Chest', 'chest', 'spine2'],
               'neck': ['Neck', 'neck'], 'head': ['Head', 'head'],
               'l_thigh': ['LeftThigh', 'LeftUpLeg', 'lThigh', 'l_thigh', 'thigh_l'], 'l_knee': ['LeftShin', 'LeftLeg', 'lShin', 'l_calf', 'calf_l'],
               'l_foot': ['LeftFoot', 'lFoot', 'l_foot', 'foot_l'], 'l_toe': ['LeftToe', 'LeftToeBase', 'lToe', 'l_toe', 'ball_l'],
               'r_thigh': ['RightThigh', 'RightUpLeg', 'rThigh', 'r_thigh', 'thigh_r'], 'r_knee': ['RightShin', 'RightLeg', 'rShin', 'r_calf', 'calf_r'],
               'r_foot': ['RightFoot', 'rFoot', 'r_foot', 'foot_r'], 'r_toe': ['RightToe', 'RightToeBase', 'rToe', 'r_toe', 'ball_r'],
               'l_shoulder': ['LeftArm', 'LeftUpperArm', 'lShldr', 'upperarm_l'], 'l_elbow': ['LeftForeArm', 'LeftLowerArm', 'lForeArm', 'lowerarm_l'],
               'l_hand': ['LeftHand', 'lHand', 'hand_l'],
               'r_shoulder': ['RightArm', 'RightUpperArm', 'rShldr', 'upperarm_r'], 'r_elbow': ['RightForeArm', 'RightLowerArm', 'rForeArm', 'lowerarm_r'],
               'r_hand': ['RightHand', 'rHand', 'hand_r']},
    'kenshi': {'hips': ['Bip01 Pelvis', 'Bip01'], 'spine': ['Bip01 Spine'], 'chest': ['Bip01 Spine2', 'Bip01 Spine1'],
               'neck': ['Bip01 Neck'], 'head': ['Bip01 Head'],
               'l_thigh': ['Bip01 L Thigh'], 'l_knee': ['Bip01 L Calf'], 'l_foot': ['Bip01 L Foot'], 'l_toe': ['Bip01 L Toe0'],
               'r_thigh': ['Bip01 R Thigh'], 'r_knee': ['Bip01 R Calf'], 'r_foot': ['Bip01 R Foot'], 'r_toe': ['Bip01 R Toe0'],
               'l_shoulder': ['Bip01 L UpperArm'], 'l_elbow': ['Bip01 L Forearm'], 'l_hand': ['Bip01 L Hand'],
               'r_shoulder': ['Bip01 R UpperArm'], 'r_elbow': ['Bip01 R Forearm'], 'r_hand': ['Bip01 R Hand']},
}


def _bare(name):
    return re.split(r'[:|]', name)[-1].strip().lower()


def match_rig(names):
    """(rig family, {role: bone index}) for the table in RIGS that finds the most roles. Names match case-insensitively
    after any 'prefix:' / 'prefix|' (mixamorig:Hips, Armature|Hips, hips all match 'Hips')."""
    bare = [_bare(n) for n in names]
    best = (None, {})
    for fam, tab in RIGS.items():
        got = {}
        for role, cands in tab.items():
            for c in cands:
                hit = [i for i, b in enumerate(bare) if b == c.lower()]
                if hit: got[role] = hit[0]; break
        if len(got) > len(best[1]): best = (fam, got)
    return best


MIXAMO = {  # role -> bone name suffix after "mixamorig:"
    'hips': 'Hips', 'spine': 'Spine', 'chest': 'Spine2', 'neck': 'Neck', 'head': 'Head', 'head_top': 'HeadTop_End',
    'l_thigh': 'LeftUpLeg', 'l_knee': 'LeftLeg', 'l_foot': 'LeftFoot', 'l_toe': 'LeftToeBase',
    'r_thigh': 'RightUpLeg', 'r_knee': 'RightLeg', 'r_foot': 'RightFoot', 'r_toe': 'RightToeBase',
    'l_shoulder': 'LeftArm', 'l_elbow': 'LeftForeArm', 'l_hand': 'LeftHand',
    'r_shoulder': 'RightArm', 'r_elbow': 'RightForeArm', 'r_hand': 'RightHand',
}


def load_reference(path):
    """(Skeleton, clip nodes, length in s) of a skeleton-only .glb. Parent nodes above the skin's joints (Mixamo's
    'Armature', which converts centimetres / Z up) are folded into the root's world transform."""
    js, binc = read_glb_raw(path)
    W, par = node_worlds(js)
    nodes = js.get('nodes', [])
    if not js.get('skins'): raise GlbError('no skeleton in the file')
    joints = js['skins'][0].get('joints') or []
    jset = set(joints)
    sk = Skeleton(); sk.root_world = []
    for j in joints:
        nd = _at(nodes, j, 'joint node')
        sk.names.append(nd.get('name', 'joint_%d' % j))
        p = par[j]
        while p >= 0 and p not in jset: p = par[p]
        sk.parents.append(joints.index(p) if p >= 0 else -1)
        t, q, s = mx.decompose(node_local(nd))
        sk.rest_t.append(t); sk.rest_q.append(q); sk.rest_s.append(s)
        sk.root_world.append(W[par[j]] if (sk.parents[-1] < 0 and par[j] >= 0) else np.eye(4))
    clips = read_clips(path)
    if not clips: raise GlbError('no animation in the file')
    clip = next(iter(clips.values()))
    length = max(float(ch['times'][-1]) for ch in clip.values())
    return sk, clip, length


def roles(sk, table=None):
    """{role: bone index}. table None: the best of RIGS for this skeleton's names (any supported rig); a dict
    {role: name suffix} (like MIXAMO): the old exact matching."""
    if table is None: return match_rig(sk.names)[1]
    out = {}
    for role, suffix in table.items():
        hit = [i for i, n in enumerate(sk.names) if n == suffix or n.endswith(':' + suffix)]
        if hit: out[role] = hit[0]
    return out


def sample_positions(sk, clip, length, fps=60):
    """World positions of the role bones at fps: {role: (frames, 3)} plus times."""
    from .bake import sample_read_clip
    R = roles(sk)
    ts = np.linspace(0, length, int(round(length * fps)) + 1)
    pos = {r: [] for r in R}
    for t in ts:
        W = sk.world(sample_read_clip(sk, clip, t))
        for r, i in R.items(): pos[r].append(W[i][:3, 3].copy())
    return ts, {r: np.array(v) for r, v in pos.items()}


def _first(ts, mask):
    i = np.argmax(mask) if mask.any() else -1
    return float(ts[i]) if i >= 0 and mask[i] else None


def measure_fall(ts, P):
    """A fall / knockdown: everything relative to the standing pelvis height H0 at the first frame."""
    hips = P['hips']; ground = min(P['l_toe'][:, 1].min(), P['r_toe'][:, 1].min(), hips[:, 1].min()) if 'l_toe' in P else 0.0
    y = hips[:, 1] - ground; H0 = float(y[0])
    head_y = P['head'][:, 1] - ground
    fwd0 = mx.norm(np.cross(P['l_thigh'][0] - P['r_thigh'][0], [0, 1, 0]))     # facing at the start (left x up = forward)
    torso = P['neck'] - P['hips']
    pitch = np.degrees(np.arccos(np.clip(mx.norm(torso)[:, 1], -1, 1)))         # 0 = upright, 90 = lying
    t_drop = _first(ts, y < 0.95 * H0)
    lying = y < 0.30 * H0
    t_ground = _first(ts, lying)
    v = np.gradient(y, ts)
    settle = None
    if t_ground is not None:
        after = ts >= t_ground
        still = after & (np.abs(v) < 0.05 * H0)
        # settled = still for the rest of the clip
        for k in np.nonzero(after)[0]:
            if still[k:].all(): settle = float(ts[k]); break
    bounce = 0.0
    if t_ground is not None:
        k0 = int(np.argmax(lying)); y_after = y[k0:]
        kmin = int(np.argmin(y_after[: max(2, int(0.4 * 60))]))
        bounce = float(max(0.0, y_after[kmin:].max() - y_after[kmin]) / H0)
    travel = hips[-1] - hips[0]; travel[1] = 0
    along = float(travel @ fwd0) / H0
    chest_up = None
    if 'chest' in P and 'l_shoulder' in P:
        # lying on the back = the chest faces up at the end
        across = P['l_shoulder'][-1] - P['r_shoulder'][-1]; spine = P['neck'][-1] - P['hips'][-1]
        front = mx.norm(np.cross(across, spine)); chest_up = float(front[1])
    hand_ground = {}
    for h in ('l_hand', 'r_hand'):
        if h in P: hand_ground[h] = _first(ts, (P[h][:, 1] - ground) < 0.12 * H0)
    knee = []
    for s in 'lr':
        a, b, c = P[s + '_thigh'], P[s + '_knee'], P[s + '_foot']
        u = a - b; w = c - b
        knee.append(180 - np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', u, w) / np.linalg.norm(u, axis=1) / np.linalg.norm(w, axis=1), -1, 1))))
    knee = np.max(knee, axis=0)
    drop_time = (t_ground - t_drop) if (t_ground is not None and t_drop is not None) else None
    return {'pelvis_height_m': H0, 'length_s': float(ts[-1]),
            't_start_drop_s': t_drop, 't_ground_s': t_ground, 'drop_time_s': drop_time, 't_settled_s': settle,
            'bounce': round(bounce, 3), 'travel_along_facing': round(along, 3),
            'ends_on': None if chest_up is None else ('back' if chest_up > 0.3 else 'stomach' if chest_up < -0.3 else 'side'),
            'torso_pitch_end_deg': round(float(pitch[-1]), 1), 'knee_bend_max_deg': round(float(knee.max()), 1),
            'hands_down_s': hand_ground, 'head_lowest': round(float(head_y.min() / H0), 3),
            'pelvis_curve': [round(float(x / H0), 3) for x in y[:: max(1, len(y) // 40)]]}


def measure_getup(ts, P):
    """A get-up: phases by pelvis height (relative to the final standing height), supports by contact."""
    hips = P['hips']; ground = min(P['l_toe'][:, 1].min(), P['r_toe'][:, 1].min())
    y = hips[:, 1] - ground; Hs = float(y[-1])
    phases = {}
    for name, lo in (('off_ground', 0.30), ('half_up', 0.55), ('crouch', 0.80), ('standing', 0.95)):
        phases[name] = _first(ts, y >= lo * Hs)
    contacts = {}
    for part in ('l_hand', 'r_hand', 'l_knee', 'r_knee'):
        if part in P:
            down = (P[part][:, 1] - ground) < 0.12 * Hs
            # intervals when the part carries weight
            iv = []; k = 0
            while k < len(down):
                if down[k]:
                    j = k
                    while j + 1 < len(down) and down[j + 1]: j += 1
                    if ts[j] - ts[k] > 0.1: iv.append([round(float(ts[k]), 2), round(float(ts[j]), 2)])
                    k = j + 1
                else: k += 1
            contacts[part] = iv
    torso = P['neck'] - P['hips']
    pitch = np.degrees(np.arccos(np.clip(mx.norm(torso)[:, 1], -1, 1)))
    yaw = np.degrees(np.unwrap(np.arctan2(torso[:, 0], torso[:, 2])))
    return {'stand_pelvis_height_m': Hs, 'length_s': float(ts[-1]), 'phase_times_s': phases, 'contacts': contacts,
            'torso_pitch_start_deg': round(float(pitch[0]), 1), 'torso_pitch_at_half_up_deg':
                round(float(pitch[np.argmax(y >= 0.55 * Hs)]), 1) if phases['half_up'] else None,
            'pelvis_curve': [round(float(x / Hs), 3) for x in y[:: max(1, len(y) // 40)]]}


def measure_roll(ts, P):
    """A forward roll: the body's pitch turned through (summed about the side axis, 360 = one full turn), when it is
    upside down, pelvis and head heights, how tight the tuck is, travel, and hand / back contacts."""
    hips = P['hips']; ground = min(P['l_toe'][:, 1].min(), P['r_toe'][:, 1].min(), P['head'][:, 1].min())
    y = hips[:, 1] - ground; H0 = float(y[0])
    side = mx.norm(P['l_thigh'] - P['r_thigh'])
    torso = P['neck'] - P['hips']
    fwd0 = mx.norm(np.cross(side[0], [0, 1, 0]))
    # pitch angle of the torso in the plane (forward, up): 0 = upright, +90 = leaning flat forward, 180 = upside down
    ang = np.unwrap(np.arctan2(torso @ fwd0, torso[:, 1]))
    ang = np.degrees(ang - ang[0])
    inv = ang > 135
    tuck = np.linalg.norm(0.5 * (P['l_knee'] + P['r_knee']) - P['chest'], axis=1) / H0
    travel = hips[-1] - hips[0]; travel[1] = 0
    back_down = (P['chest'][:, 1] - ground) < 0.25 * H0
    hd = {h: _first(ts, (P[h][:, 1] - ground) < 0.12 * H0) for h in ('l_hand', 'r_hand') if h in P}
    t_inv = _first(ts, inv)
    t_back = [round(float(t), 2) for t in (ts[back_down][0], ts[back_down][-1])] if back_down.any() else None
    t_up = None
    if t_inv is not None:
        k = int(np.argmax(inv)); after = np.nonzero((y >= 0.9 * H0) & (np.arange(len(y)) > k))[0]
        t_up = float(ts[after[0]]) if len(after) else None
    return {'pelvis_height_m': H0, 'length_s': float(ts[-1]), 'turned_deg': round(float(ang.max()), 1),
            't_hands_down_s': hd, 't_upside_down_s': t_inv, 'upside_down_for_s': round(float(inv.sum() * (ts[1] - ts[0])), 3),
            'back_on_ground_s': t_back, 't_standing_again_s': t_up,
            'pelvis_min': round(float(y.min() / H0), 3), 't_pelvis_min_s': float(ts[np.argmin(y)]),
            'head_lowest': round(float((P['head'][:, 1] - ground).min() / H0), 3),
            'tuck_min': round(float(tuck.min()), 3), 'travel_along_facing': round(float(travel @ fwd0) / H0, 3),
            'pelvis_curve': [round(float(x / H0), 3) for x in y[:: max(1, len(y) // 40)]],
            'pitch_curve_deg': [round(float(x)) for x in ang[:: max(1, len(ang) // 40)]]}


def measure_jump(ts, P):
    """A jump or landing: ground = the lowest the feet reach in the clip, heights relative to the standing pelvis
    height at the END (H). Crouch before take-off, take-off and touch-down (both feet off / a foot back down), peak,
    the landing dip and when the body is up again, travel, and how high the arms swing."""
    toes = {s: np.minimum(P[s + '_toe'][:, 1], P[s + '_foot'][:, 1]) for s in 'lr'}
    ground = float(min(toes['l'].min(), toes['r'].min()))
    hips = P['hips']; y = hips[:, 1] - ground; H = float(y[-1])
    lift = {s: toes[s] - ground for s in 'lr'}
    off = (lift['l'] > 0.05 * H) & (lift['r'] > 0.05 * H)
    fwd0 = mx.norm(np.cross(P['l_thigh'][0] - P['r_thigh'][0], [0, 1, 0]))
    t_off = t_land = None; k_off = k_land = None
    if off.any():
        # the longest airborne stretch
        best = (0, 0); k = 0
        while k < len(off):
            if off[k]:
                j = k
                while j + 1 < len(off) and off[j + 1]: j += 1
                if j - k > best[1] - best[0]: best = (k, j)
                k = j + 1
            else: k += 1
        k_off, k_land = best[0], min(best[1] + 1, len(ts) - 1)
        t_off, t_land = float(ts[k_off]), float(ts[k_land])
    starts_in_air = bool(off[0])
    pre = y[:k_off] if (k_off and not starts_in_air) else y[:1]
    k_crouch = int(np.argmin(pre)) if len(pre) else 0
    post = y[k_land:] if k_land is not None else y
    k_dip = (k_land or 0) + int(np.argmin(post))
    up_again = None
    for k in range(k_dip, len(y)):
        if y[k] >= 0.97 * H: up_again = float(ts[k]); break
    hand_up = max(float(((P['l_hand'][:, 1] - P['l_shoulder'][:, 1]) / H).max()),
                  float(((P['r_hand'][:, 1] - P['r_shoulder'][:, 1]) / H).max()))
    trav = hips[-1] - hips[0]; trav[1] = 0
    return {'pelvis_height_end_m': H, 'length_s': float(ts[-1]), 'starts_in_air': starts_in_air,
            'start_height': round(float(y[0] / H), 3),
            'crouch': round(float(pre[k_crouch] / H), 3) if len(pre) else None, 't_crouch_s': float(ts[k_crouch]),
            't_takeoff_s': t_off, 't_touchdown_s': t_land, 'air_s': (t_land - t_off) if t_off is not None and t_land is not None else None,
            'peak': round(float(y.max() / H), 3), 't_peak_s': float(ts[int(np.argmax(y))]),
            'feet_lift_max': round(float(np.minimum(lift['l'], lift['r']).max() / H), 3),
            'dip': round(float(y[k_dip] / H), 3), 't_dip_s': float(ts[k_dip]), 't_up_again_s': up_again,
            'travel_along_facing': round(float(trav @ fwd0) / H, 3), 'hand_above_shoulder_max': round(hand_up, 3),
            'pelvis_curve': [round(float(x / H), 3) for x in y[:: max(1, len(y) // 40)]]}
