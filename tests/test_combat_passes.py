# PZA's Kenshi Motion Lab - combat moves: clavicle + weapon sockets, the 4-pass synthesis from a .move.json, the
# sheet reader round trip and the Kenshi export. Author: PZA. GPLv3.   python tests/test_combat_passes.py
# (no game files: a procedural Bip01 body with Prop sockets the Kenshi way)
import os, sys, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from synthetic import make_biped
import struct
from motionlab import existing, motion, passes, analyze, check, gltf, kenshi_export as ke, mathx as mx
from motionlab.ogre import skeleton_read

def kenshi_skeleton_bytes(sk, version='[Serializer_v1.80]'):
    """A bones-only Ogre .skeleton like Kenshi's (decimetres, handle = bone index), as tests/test_kenshi_export.py."""
    out = bytearray(struct.pack('<H', 0x1000) + version.encode() + b'\n')
    out += struct.pack('<HIH', 0x1010, 8, 0)
    for i, nm in enumerate(sk.names):
        t = np.array(sk.rest_t[i]) * 10.0; q = mx.norm(sk.rest_q[i])
        out += struct.pack('<HI', 0x2000, 6 + 2 + 12 + 16) + nm.encode() + b'\n' + struct.pack('<H3f4f', i, *t, *q)
    for i, p in enumerate(sk.parents):
        if p >= 0: out += struct.pack('<HIHH', 0x3000, 10, i, p)
    return bytes(out)


fails = []
def ok(c, msg):
    print(('PASS ' if c else 'FAIL ') + msg)
    if not c: fails.append(msg)

SPECS = os.path.join(os.path.dirname(__file__), '..', 'motionlab', 'data', 'specs')
m = make_biped(props=True)
rm = existing.rigmap_from_skeleton(m)
arms = {a['side']: a for a in rm['arms']}
ok(arms['L'].get('clavicle') == 'Bip01 L Clavicle' and arms['R'].get('clavicle') == 'Bip01 R Clavicle', 'clavicles mapped onto the arms')
ok(arms['L'].get('prop') == 'Bip01 Prop1' and arms['R'].get('prop') == 'Bip01 Prop2', 'sockets matched by parent: Prop1 left, Prop2 right')
drv = motion.Driver(motion.Rig(m.skeleton, rm))

# 1. the weapon solver on its own: the socket reaches, the blade lies along dir, the off-hand holds the hilt, an
#    overhead hand lifts the clavicle
for hp, d, g in (((-0.1, 1.3, 0.35), (0, 0, 1), '1h'), ((-0.02, 1.78, 0.0), (0, 0.3, -1), '2h'), ((-0.05, 1.15, 0.42), (0, -0.5, 1), '2h')):
    drv.reset(); q, t, s, W = drv.pose({'weapon': {'dom': 'R', 'grip': g, 'hand_pos': hp, 'dir': d, 'grip_sep': 0.1}})
    dn = mx.norm(np.array(d, float)); sock = drv.socket_pos('R', W); bl, ed = drv.socket_axes('R', W)
    miss = float(np.linalg.norm(sock - np.array(hp))); ang = float(np.degrees(np.arccos(np.clip(bl @ dn, -1, 1))))
    off = float(np.linalg.norm(drv.socket_pos('L', W) - (sock - 0.1 * dn))) if g == '2h' else 0.0
    ok(miss < 0.03 and ang < 1.0 and off < 0.01, '%s weapon at %s: socket miss %.3f m, blade off by %.2f deg, off-hand off the hilt %.4f m'
       % (g, hp, miss, ang, off))
drv.reset(); drv.pose({'weapon': {'dom': 'R', 'grip': '2h', 'hand_pos': (-0.02, 1.78, 0.0), 'dir': (0, 0.3, -1)}})
ok(drv.clav_lifts == 2, 'overhead 2H grip lifts both clavicles (%d lifts)' % drv.clav_lifts)
W0 = drv.pose({'weapon': {'dom': 'R', 'grip': '1h', 'hand_pos': (-0.1, 1.3, 0.35), 'dir': (0, 0, 1)}})[3]
W1 = drv.pose({'weapon': {'dom': 'R', 'grip': '1h', 'hand_pos': (-0.1, 1.3, 0.35), 'dir': (0, 0, 1), 'roll_deg': 90}})[3]
e0 = drv.socket_axes('R', W0)[1]; e1 = drv.socket_axes('R', W1)[1]
ok(abs(float(e0 @ e1)) < 0.05, 'roll_deg turns the edge about the blade (dot %.3f at 90 deg)' % float(e0 @ e1))
sp = {'weapon': {'dom': 'R', 'grip': '2h', 'hand_pos': (0, 1.0, 0.3), 'dir': (0, 0, 1)}}
ok({'L', 'R'} <= drv._placed_arms(sp, drv.rig.Wrest), 'weapon hands count as placed (body_floor leaves them to the weapon)')

# 2. arcs land on their end beat (the sheet's states are exact at the beats)
rng = np.random.default_rng(7); worst = 0.0
for _ in range(500):
    a, b, n = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3); th = rng.uniform(-340, 340)
    worst = max(worst, float(np.linalg.norm(passes.arc_point(a, b, n, th, 1.0) - b)), float(np.linalg.norm(passes.arc_point(a, b, n, th, 0.0) - a)))
ok(worst < 1e-6, 'arc ends land on both beats (worst %.1e)' % worst)

# 3. both starter sheets on the body
d = tempfile.mkdtemp(); res = {}
for nm in ('overhead_slam', 'katana_combo_3hit'):
    sp = passes.load_spec(os.path.join(SPECS, nm + '.move.json'))
    ok(6 <= len(sp['beats']) <= 12, '%s: %d beats' % (nm, len(sp['beats'])))
    clip, tel = passes.synthesize(drv, sp)
    res[nm] = (sp, clip, tel)
    p1, p4 = tel['passes']['pass1'], tel['passes']['pass4']
    ok(p4['pelvis_jerk'] < 0.6 * p1['pelvis_jerk'] and p4['max_hip_dv'] < p1['max_hip_dv'],
       '%s: pass 4 smooths the pelvis (jerk %.0f -> %.0f, hip speed step %.2f -> %.2f m/s, %d rounds)'
       % (nm, p1['pelvis_jerk'], p4['pelvis_jerk'], p1['max_hip_dv'], p4['max_hip_dv'], tel['passes']['smoothing_rounds']))
    ok(p4['impact_sharpness'] >= 1.5 and p4['impact_sharpness'] >= 0.8 * p1['impact_sharpness'],
       '%s: hit-stops stay sharp (speed in / out %.2f, before smoothing %.2f)' % (nm, p4['impact_sharpness'], p1['impact_sharpness']))
    ok(tel['grip_miss_m'] < 0.01, '%s: off-hand locked on the hilt in 2H frames (worst %.4f m)' % (nm, tel['grip_miss_m']))
    ok(tel['foot_lock_miss_m'] < 0.005, '%s: stance feet locked (worst %.4f m)' % (nm, tel['foot_lock_miss_m']))
    ok(tel['min_blade_clearance_m'] is not None and tel['min_blade_clearance_m'] > -0.01,
       '%s: blade kept out of torso / head (closest %.3f m, %d pushes)' % (nm, tel['min_blade_clearance_m'], tel['counters']['clearance_pushes']))
    ok(tel['hit_frames_s'] == [b['t'] for b in sp['beats'] if b['tag'] == 'impact'], '%s: hits at %s s' % (nm, tel['hit_frames_s']))
    # replay through the driver and run the standing checks
    cd = passes.clipdef(clip)
    fc = check.foot_check(drv, cd); mc = check.move_check(drv, cd)
    slip = max(fc['slip_m_per_s'].values(), default=0.0); miss = max(fc['ik_miss_m'].values(), default=0.0)
    ok(slip < 0.05 and miss < 0.01 and min(fc['planted_frames'].values(), default=0) > 10,
       '%s: planted feet do not slip (%.4f m/s, miss %.4f m, planted frames %s)' % (nm, slip, miss, fc['planted_frames']))
    ok(mc['lowest_joint'] > -0.03 and abs(mc['pelvis_start'] - 0.98) < 0.05, '%s: lowest joint %.3f, pelvis %.2f -> %.2f -> %.2f'
       % (nm, mc['lowest_joint'], mc['pelvis_start'], mc['pelvis_min'], mc['pelvis_end']))
ok(abs(res['katana_combo_3hit'][2]['yaw_turned_deg'] + 360) < 1 and res['katana_combo_3hit'][2]['yaw_span_deg'] > 360,
   'katana: the spin turns a full 360 degrees unwrapped (span %.0f)' % res['katana_combo_3hit'][2]['yaw_span_deg'])
Wk = np.asarray(res['katana_combo_3hit'][1].world); rb = drv.rig.b('Bip01')
fw = [Wk[k][rb][:3, :3] @ np.array([0, 0, 1.0]) for k in range(len(Wk))]
turn = np.degrees(np.unwrap([np.arctan2(f[0], f[2]) for f in fw]))
ok(turn.min() < -360, 'katana: the posed pelvis really spins (unwrapped facing reaches %.0f deg)' % turn.min())

# 3b. a hit stops the weapon even when the sheet carries on the same way (a thrust through its target), and a blade
#     drawn straight through the body is pushed out of it
thrust = {'format': 'pza.move.spec', 'name': 'thrust', 'length_s': 0.8, 'weapon': {'dom': 'R', 'blade_len': 0.8, 'grip_sep': 0.1},
          'stance_L': [[0.0, 0.8]], 'stance_R': [[0.0, 0.8]],
          'beats': [{'t': 0.0, 'grip': '1h_R', 'hand_rel': {'R': [-0.2, 0.25, 0.05]}, 'dir': [0, 0, 1]},
                    {'t': 0.5, 'tag': 'impact', 'ease': 'fall', 'hand_rel': {'R': [-0.15, 0.3, 0.35]}},
                    {'t': 0.8, 'tag': 'end', 'hand_rel': {'R': [-0.1, 0.32, 0.6]}}]}
clip, tel = passes.synthesize(drv, thrust, smooth_iters=0)
W = np.asarray(clip.world); sk_ = np.array([drv.socket_pos('R', w) for w in W]); k = tel['hit_frames'][0]
vin = float(np.linalg.norm(sk_[k] - sk_[k - 1])) * 30; vout = float(np.linalg.norm(sk_[k + 1] - sk_[k])) * 30
ok(vout < 0.35 * vin, 'a thrust that carries on still stops on the hit (speed in %.2f, out %.2f m/s)' % (vin, vout))
through = {'format': 'pza.move.spec', 'name': 'through', 'length_s': 0.6, 'weapon': {'dom': 'R', 'blade_len': 0.9, 'grip_sep': 0.1},
           'stance_L': [[0.0, 0.6]], 'stance_R': [[0.0, 0.6]],
           'beats': [{'t': 0.0, 'grip': '1h_R', 'hand_rel': {'R': [-0.03, 0.35, 0.35]}, 'dir': [0, 0, -1]}, {'t': 0.6}]}
clip, tel = passes.synthesize(drv, through)
ok(tel['counters']['clearance_pushes'] > 0 and tel['min_blade_clearance_m'] > -0.01,
   'a blade pointed back through the chest is pushed clear (%d pushes, closest %.3f m)' % (tel['counters']['clearance_pushes'], tel['min_blade_clearance_m']))

# 4. no frame curve in or out: the sheets are sparse, and a sheet with a dense list is refused as a curve
for nm, (sp, clip, tel) in res.items():
    rep = analyze.audit(sp)
    ok(rep['independent'] and not rep['curve_like_fields'], '%s: sheet holds %d numbers, no curve-like field' % (nm, rep['sheet_numbers']))
bad = json.loads(open(os.path.join(SPECS, 'overhead_slam.move.json'), encoding='utf-8').read())
bad['beats'][1]['pelvis']['pos'] = [0.0] * 60
try: passes.load_spec(bad); ok(False, 'a 60-number pelvis position was accepted')
except passes.SpecError as e: ok(True, 'a dense list where a state belongs is refused (%s)' % e)

# 5. export: the clips become a Kenshi .skeleton, and the combat contract names the hits
src = os.path.join(d, 'moves.glb')
gltf.write_glb(src, m, [res[n][1] for n in res], tails=rm.get('tails'))
skp = os.path.join(d, 'body.skeleton'); base = kenshi_skeleton_bytes(m.skeleton); open(skp, 'wb').write(base)
anims, info = ke.build(src, skp, list(res))
out = os.path.join(d, 'pza_combat.skeleton'); ke.write_skeleton(base, anims, out)
v, bones, parents, an = skeleton_read.read(out)
ok([a[0] for a in an] == ['pza_overhead_slam', 'pza_katana_combo_3hit'] and open(out, 'rb').read().startswith(base),
   'written .skeleton: body bones byte for byte + %s' % [a[0] for a in an])
for nm in res:
    cc = ke.combat_contract(res[nm][0], info[nm])
    ok(cc['format'] == 'pza.combat.contract' and cc['hit_frames_s'] == res[nm][2]['hit_frames_s'] and cc['kenshi_name'] == 'pza_' + nm
       and abs(cc['length_s'] - res[nm][0]['length_s']) < 0.05,
       '%s contract: hits %s s, %.2f s, relocates %s' % (nm, cc['hit_frames_s'], cc['length_s'], cc['relocates']))
ok(ke.combat_contract(res['overhead_slam'][0], info['overhead_slam'])['relocates'], 'the lunge relocates the character (travel %s m)'
   % info['overhead_slam']['travel_m'])

# 6. the sheet reader: a synthesized clip in a .glb -> sheet -> hits, contacts, the spin, and it synthesizes again
for nm in res:
    sp, clip, tel = res[nm]
    g = os.path.join(d, nm + '.glb'); gltf.write_glb(g, m, [clip], tails=rm.get('tails'))
    sh = analyze.analyze(g)
    ok(sh['format'] == 'pza.move.spec' and sh['source']['rig'] == 'kenshi' and 6 <= len(sh['beats']) <= 12,
       '%s: read into %d beats (%s rig)' % (nm, len(sh['beats']), sh['source']['rig']))
    got = [b['t'] for b in sh['beats'] if b['tag'] == 'impact']
    want = tel['hit_frames_s']
    ok(len(got) == len(want) and all(abs(a - b) < 0.05 for a, b in zip(got, want)), '%s: impacts found %s (made at %s)' % (nm, got, want))
    for sd in 'LR':
        w_, g_ = sp['stance_' + sd], sh['stance_' + sd]
        ok(len(w_) == len(g_) and all(abs(a[0] - b[0]) < 0.08 and abs(a[1] - b[1]) < 0.08 for a, b in zip(w_, g_)),
           '%s: stance_%s %s (made %s)' % (nm, sd, g_, w_))
    ok(sh['weapon']['dom'] == 'R', '%s: weapon hand R' % nm)
    clip2, tel2 = passes.synthesize(drv, sh)
    rep = analyze.audit(sh, g, clip2.world, drv.rig.names)
    ok(rep['independent'] and rep['density'] < 0.05, '%s: re-made from its sheet, independent (%d numbers for %d samples)'
       % (nm, rep['sheet_numbers'], rep['reference_samples']))
yk = [b['pelvis']['rot_deg'][1] for b in analyze.analyze(os.path.join(d, 'katana_combo_3hit.glb'))['beats']]
ok(min(yk) < -340, 'katana: sheet yaw stays unwrapped through the spin (lowest %.0f deg)' % min(yk))
# other rigs' names: a Mixamo-named copy of the same clip reads the same
mm = make_biped(props=True)
TO_MIX = {'Bip01 Pelvis': 'Hips', 'Bip01 Spine': 'Spine', 'Bip01 Spine2': 'Spine2', 'Bip01 Neck': 'Neck', 'Bip01 Head': 'Head',
          'Bip01 L Thigh': 'LeftUpLeg', 'Bip01 L Calf': 'LeftLeg', 'Bip01 L Foot': 'LeftFoot', 'Bip01 L Toe0': 'LeftToeBase',
          'Bip01 R Thigh': 'RightUpLeg', 'Bip01 R Calf': 'RightLeg', 'Bip01 R Foot': 'RightFoot', 'Bip01 R Toe0': 'RightToeBase',
          'Bip01 L UpperArm': 'LeftArm', 'Bip01 L Forearm': 'LeftForeArm', 'Bip01 L Hand': 'LeftHand',
          'Bip01 R UpperArm': 'RightArm', 'Bip01 R Forearm': 'RightForeArm', 'Bip01 R Hand': 'RightHand'}
mm.skeleton.names = ['mixamorig:' + TO_MIX.get(n, n.replace(' ', '_')) for n in mm.skeleton.names]
g = os.path.join(d, 'mixamo.glb'); gltf.write_glb(g, mm, [res['overhead_slam'][1]])
shm = analyze.analyze(g)
ok(shm['source']['rig'] == 'mixamo' and [b['t'] for b in shm['beats'] if b['tag'] == 'impact'] ==
   [b['t'] for b in analyze.analyze(os.path.join(d, 'overhead_slam.glb'))['beats'] if b['tag'] == 'impact'],
   'a Mixamo-named skeleton reads to the same hits (%s rig)' % shm['source']['rig'])
try: analyze.match_roles(['a', 'b', 'c']); ok(False, 'unknown bones accepted')
except analyze.AnalyzeError as e: ok(True, 'unknown bone names refused (%s)' % e)


# 7. the plan, item by item, and the smoothness fixes
from motionlab import reference
from motionlab.model import Skeleton
for fam, nm_map in (('rigify', {'Bip01 Pelvis': 'DEF-spine', 'Bip01 L Thigh': 'DEF-thigh.L', 'Bip01 R Thigh': 'DEF-thigh.R',
                                'Bip01 L Foot': 'DEF-foot.L', 'Bip01 R Foot': 'DEF-foot.R', 'Bip01 L Hand': 'DEF-hand.L',
                                'Bip01 R Hand': 'DEF-hand.R', 'Bip01 Head': 'DEF-spine.006'}),
                    ('smpl', {'Bip01 Pelvis': 'Pelvis', 'Bip01 L Thigh': 'L_Hip', 'Bip01 R Thigh': 'R_Hip', 'Bip01 L Foot': 'L_Ankle',
                              'Bip01 R Foot': 'R_Ankle', 'Bip01 L Hand': 'L_Wrist', 'Bip01 R Hand': 'R_Wrist', 'Bip01 Head': 'Head'})):
    sk = Skeleton(); sk.names = [nm_map.get(x, x.replace(' ', '_')) for x in m.skeleton.names]
    got = reference.roles(sk)
    ok(reference.match_rig(sk.names)[0] == fam and all(r in got for r in ('hips', 'l_thigh', 'r_hand', 'head')),
       'reference.py reads a %s skeleton (%d roles)' % (fam, len(got)))
# per-beat grip: a left-handed one-hand beat puts the weapon in the LEFT hand, and the sheet reader reads it back
lefty = {'format': 'pza.move.spec', 'name': 'lefty', 'length_s': 1.2, 'weapon': {'dom': 'R'},
         'stance_L': [[0, 1.2]], 'stance_R': [[0, 1.2]],
         'beats': [{'t': 0.0, 'grip': '1h_L', 'hand_rel': {'L': [0.22, 0.1, 0.15], 'R': [-0.2, -0.05, 0.05]}, 'dir': [0.3, 0.2, 1]},
                   {'t': 0.5, 'tag': 'impact', 'ease': 'fall', 'grip': '1h_L', 'hand_rel': {'L': [-0.15, 0.3, 0.45]}, 'dir': [-0.8, 0, 0.6],
                    'arc': {'plane_normal': [0, 1, 0], 'sweep_deg': -100, 'timing': 'strike'}},
                   {'t': 1.2, 'tag': 'end', 'grip': '1h_L', 'hand_rel': {'L': [0.1, 0.2, 0.3]}}]}
clip, tel = passes.synthesize(drv, lefty)
ok(all(sp['weapon']['dom'] == 'L' for sp in clip.frame_specs), 'a 1h_L sheet holds the weapon in the left hand')
import copy as _copy
mocap = _copy.deepcopy(m)                         # a capture has no weapon bone: the sockets renamed away
mocap.skeleton.names = [n_.replace('Prop', 'Aux') for n_ in mocap.skeleton.names]
g = os.path.join(d, 'lefty.glb'); gltf.write_glb(g, mocap, [clip])
gr = [b['grip'] for b in analyze.analyze(g)['beats']]
ok('1h_L' in gr and '1h_R' not in gr, 'the sheet reader reads a left-handed swing as 1h_L (%s)' % gr)
# impact frames masked on EVERY channel: smoothing leaves the whole hit pose as pass 1 made it
sp0 = passes.load_spec(os.path.join(SPECS, 'overhead_slam.move.json'))
c0, t0 = passes.synthesize(drv, sp0, smooth_iters=0); c4, t4 = passes.synthesize(drv, sp0)
k = t0['hit_frames'][0]
same = np.allclose(c0.frame_specs[k]['root_offset'], c4.frame_specs[k]['root_offset'], atol=1e-6) and \
       np.allclose(c0.frame_specs[k]['weapon']['hand_pos'], c4.frame_specs[k]['weapon']['hand_pos'], atol=1e-6)
moved = not np.allclose(c0.frame_specs[k - 3]['root_offset'], c4.frame_specs[k - 3]['root_offset'], atol=1e-6)
ok(same and moved and t4['passes']['smoothing_rounds'] > 0, 'smoothing moves the frames around a hit but not the hit itself')
# arcs default to minimum-jerk timing: the hand eases into a plain (non-strike) arc end
mj = {'format': 'pza.move.spec', 'name': 'mj', 'length_s': 1.0, 'weapon': {'dom': 'R'}, 'stance_L': [[0, 1]], 'stance_R': [[0, 1]],
      'beats': [{'t': 0.0, 'grip': '1h_R', 'hand_rel': {'R': [-0.35, 0.3, 0.2]}, 'dir': [-1, 0, 0.3]},
                {'t': 0.6, 'hand_rel': {'R': [0.1, 0.3, 0.4]}, 'dir': [0.4, 0, 1], 'arc': {'plane_normal': [0, 1, 0], 'sweep_deg': 90}},
                {'t': 1.0}]}
ok(passes.load_spec(mj)['beats'][1]['arc']['timing'] == 'min_jerk', 'an arc without timing is minimum-jerk')
clip, tel = passes.synthesize(drv, mj, smooth_iters=0)
sk_ = np.array([drv.socket_pos('R', w) for w in clip.world]); sp_ = np.linalg.norm(np.diff(sk_, axis=0), axis=1) * 30
ok(sp_[17] < 0.2 * sp_[5:15].max(), 'minimum-jerk arc eases into its end beat (%.2f m/s at the end, peak %.2f)' % (sp_[17], sp_[5:15].max()))
# a Prop that sits far from its hand (Kenshi's Prop1) orients the blade but the hand grips with its own bone
far = make_biped(props=True); ix = far.skeleton.names.index('Bip01 Prop1')
far.skeleton.rest_t[ix] = np.array(far.skeleton.rest_t[ix]) + np.array([-0.37, 0, 0])
dfar = motion.Driver(motion.Rig(far.skeleton, existing.rigmap_from_skeleton(far)))
wl = dfar.weapon_rig['L']
dn = mx.norm(np.array([0.2, 0.4, 1.0]))
q, t, s, W = dfar.pose({'weapon': {'dom': 'L', 'grip': '1h', 'hand_pos': (0.15, 1.3, 0.35), 'dir': dn}})
ok(dfar.rig.names[wl['sock']] == 'Bip01 L Hand' and not wl['held_item_socket']
   and float(np.degrees(np.arccos(np.clip(dfar.socket_axes('L', W)[0] @ dn, -1, 1)))) < 1.0
   and np.linalg.norm(dfar.socket_pos('L', W) - np.array([0.15, 1.3, 0.35])) < 0.02,
   "a Prop1 sitting at the other hand is not the left hand's socket: the hand holds with its own bone")
# Kenshi's held-item convention on a Prop socket: blade along local +Y, edge along local +Z (F183)
wr = drv.weapon_rig['R']
ok(drv.rig.names[wr['sock']] == 'Bip01 Prop2' and np.allclose(wr['blade'], [0, 1, 0]) and np.allclose(wr['edge'], [0, 0, 1]),
   'Prop2 holds the blade along its +Y with the edge along +Z')
# arms stay out of the torso; nothing jolts away from the hits; feet never snap their heading
for nm in ('overhead_slam', 'katana_combo_3hit'):
    sp, clip, tel = res[nm]
    clip, tel = passes.synthesize(drv, sp)
    ok(tel['arm_torso_min'] >= 0.97, '%s: arms stay out of the torso (smallest ellipse value %.3f, %d elbow turns, %d forward pushes)'
       % (nm, tel['arm_torso_min'], tel['counters']['arm_swivels'], tel['arm_forward_pushes']))
    P = np.asarray(clip.world)[:, :, :3, 3]; acc = np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=2) * 900
    body_b = [i for i, n_ in enumerate(drv.rig.names) if not any(x in n_ for x in ('Prop', 'Finger'))]
    near = set(h + dd for h in tel['hit_frames'] for dd in range(-2, 3))
    worst = max(float(acc[k - 1, body_b].max()) for k in range(1, len(P) - 1) if k not in near)
    ok(worst < 150, '%s: no joint jolts away from the hits (worst %.0f m/s^2)' % (nm, worst))
    yaws = {lg: [float(np.degrees(2 * np.arctan2(sp_['foot_delta'][lg][1], sp_['foot_delta'][lg][3]))) for sp_ in clip.frame_specs] for lg in ('leg_L1', 'leg_R1')}
    turn_e = 0.0
    for k in range(1, len(clip.world)):
        if k in near or clip.frame_specs[k]['weapon']['dom'] != clip.frame_specs[k - 1]['weapon']['dom']: continue
        dm = clip.frame_specs[k]['weapon']['dom']
        e0 = drv.socket_axes(dm, clip.world[k - 1])[1]; e1 = drv.socket_axes(dm, clip.world[k])[1]
        turn_e = max(turn_e, float(np.degrees(np.arccos(np.clip(e0 @ e1, -1, 1)))))
    ok(turn_e < 30, '%s: the blade edge never flips (largest edge turn %.1f deg a frame)' % (nm, turn_e))
    # a snap is a sudden change in how fast the foot turns (a spin turns it fast but steadily)
    step = max(float(np.abs(np.diff(np.unwrap(np.radians(v)), n=2))[[k - 1 for k in range(1, len(v) - 1) if k not in near]].max()) for v in yaws.values())
    ok(np.degrees(step) < 12, '%s: feet turn smoothly (largest change of turning speed %.1f deg a frame per frame)' % (nm, np.degrees(step)))

# 8. one direct check per safeguard
# 'fall' leaves the previous key at the speed it already has (a spin running into a sweep keeps turning)
vt = passes.VecTrack([0.0, 1.0, 2.0], np.array([[0.0], [1.0], [2.0]]), ['smooth', 'smooth', 'fall'])
sl_in = (vt.at(1.0)[0] - vt.at(0.99)[0]) / 0.01; sl_out = (vt.at(1.01)[0] - vt.at(1.0)[0]) / 0.01
ok(abs(sl_in - sl_out) < 0.05 * abs(sl_in), "'fall' keeps the incoming speed (%.2f in, %.2f out)" % (sl_in, sl_out))
# a blade swung exactly through vertical keeps its edge (no flip where 'up' cannot say which way the edge faces)
vert = {'format': 'pza.move.spec', 'name': 'vert', 'length_s': 1.0, 'weapon': {'dom': 'R'}, 'stance_L': [[0, 1]], 'stance_R': [[0, 1]],
        'beats': [{'t': 0.0, 'grip': '1h_R', 'hand_rel': {'R': [-0.15, 0.55, 0.25]}, 'dir': [0, 0, 1]},
                  {'t': 1.0, 'dir': [0, 0, -1]}]}
clip, tel = passes.synthesize(drv, vert, smooth_iters=0)
te = max(float(np.degrees(np.arccos(np.clip(drv.socket_axes('R', clip.world[k - 1])[1] @ drv.socket_axes('R', clip.world[k])[1], -1, 1)))) for k in range(1, len(clip.world)))
ok(te < 30, 'a blade swung through vertical keeps its edge (largest edge turn %.1f deg a frame)' % te)
# the sheet reader: a hard stop at the TOP of a fast raise is a windup, not a hit
raise_ = {'format': 'pza.move.spec', 'name': 'raise', 'length_s': 1.4, 'weapon': {'dom': 'R'}, 'stance_L': [[0, 1.4]], 'stance_R': [[0, 1.4]],
          'beats': [{'t': 0.0, 'grip': '2h', 'hand_rel': {'R': [-0.05, 0.1, 0.3], 'L': [0, 0.05, 0.25]}, 'dir': [0, 0.3, 1]},
                    {'t': 0.35, 'tag': 'impact', 'ease': 'fall', 'hand_rel': {'R': [-0.05, 0.9, 0.05], 'L': [0, 0.8, 0.05]}, 'dir': [0, 0.5, -1]},
                    {'t': 1.4}]}
clip, tel = passes.synthesize(drv, raise_)
g = os.path.join(d, 'raise.glb'); gltf.write_glb(g, m, [clip], tails=rm.get('tails'))
tags = [(b['t'], b['tag']) for b in analyze.analyze(g)['beats']]
ok(not any(tg == 'impact' for t_, tg in tags) and any(tg == 'windup' for t_, tg in tags), 'a hard stop at the top of a raise reads as a windup (%s)' % tags)
# the sheet reader: the weapon changes hands when the other hand is clearly the one working
swap = {'format': 'pza.move.spec', 'name': 'swap', 'length_s': 2.4, 'weapon': {'dom': 'R'}, 'stance_L': [[0, 2.4]], 'stance_R': [[0, 2.4]],
        'beats': [{'t': 0.0, 'grip': '1h_R', 'hand_rel': {'R': [-0.3, 0.1, 0.1], 'L': [0.22, -0.05, 0.05]}, 'dir': [0, 0, 1]},
                  {'t': 0.5, 'grip': '1h_R', 'hand_rel': {'R': [0.15, 0.4, 0.45]}},
                  {'t': 1.0, 'grip': '1h_R', 'hand_rel': {'R': [-0.3, 0.1, 0.1]}},
                  {'t': 1.6, 'grip': '1h_L', 'hand_rel': {'L': [-0.1, 0.4, 0.45], 'R': [-0.22, -0.05, 0.05]}},
                  {'t': 2.4, 'grip': '1h_L', 'hand_rel': {'L': [0.3, 0.1, 0.1]}}]}
clip, tel = passes.synthesize(drv, swap)
g = os.path.join(d, 'swap.glb'); gltf.write_glb(g, mocap, [clip])
gr = [b['grip'] for b in analyze.analyze(g)['beats']]
ok('1h_R' in gr and '1h_L' in gr and gr.index('1h_R') < len(gr) - 1 - gr[::-1].index('1h_L'), 'the sheet reader follows the weapon from the right hand to the left (%s)' % gr)
# an arm reaching across the chest turns its elbow round the torso instead of through it
drv.reset(); q, t, s, W = drv.pose({'weapon': {'dom': 'R', 'grip': '1h', 'hand_pos': (0.25, 1.3, 0.08), 'dir': (1, 0, 0.3)}})
tor = drv.torso(W); ec = min(drv._arm_clear(drv.rig.chain_points(ch, W), tor) for e_, ch in drv.arms if e_['side'] == 'R')
ok(ec >= 0.98 and drv.arm_swivels > 0, 'a right hand reaching across the chest goes round the torso (ellipse value %.3f, %d elbow turns)' % (ec, drv.arm_swivels))
# a stepping foot lifts off and lands with no vertical speed (no stamp)
sp_k, clip_k, tel_k = res['katana_combo_3hit']
clip_k, tel_k = passes.synthesize(drv, sp_k)
fy = np.array([drv.rig.chain_points(ch, w)[-1][1] for w in clip_k.world for e_, ch in drv.legs if e_['side'] == 'L'])
vy = np.diff(fy) * 30
land = [int(round(a * 30)) for a, b in sp_k['stance_L'][1:]]
worst_v = max(abs(float(vy[k - 1])) for k in land)
ok(worst_v < 0.25, 'a stepping foot lands softly (vertical speed into the plant at most %.2f m/s)' % worst_v)
# mirroring: twice gives the sheet back; a mirrored left-handed sheet swings with the right hand and lands its hits at
# the mirrored places; synthesizing a left-handed sheet warns that Kenshi draws the weapon in the right hand
mir2 = passes.mirror_spec(passes.mirror_spec(lefty))
l0 = passes.load_spec(lefty)
same = all(np.allclose(np.r_[a_['pelvis']['pos'], a_['pelvis']['rot_deg'], a_['hand_rel']['L'], a_['hand_rel']['R'], a_['dir'], a_['chest_deg']],
                       np.r_[b_['pelvis']['pos'], b_['pelvis']['rot_deg'], b_['hand_rel']['L'], b_['hand_rel']['R'], b_['dir'], b_['chest_deg']]) and a_['grip'] == b_['grip']
           for a_, b_ in zip(l0['beats'], mir2['beats']))
ok(same and mir2['stance_L'] == l0['stance_L'], 'mirroring a sheet twice gives it back')
cl, tl = passes.synthesize(drv, lefty)
cr, tr = passes.synthesize(drv, passes.mirror_spec(lefty))
k = tl['hit_frames'][0]
pl = drv.socket_pos('L', cl.world[k]); pr = drv.socket_pos('R', cr.world[k])
ok(any('left_hand_weapon' in w for w in tl['warnings']) and not tr['warnings'] and all(sp_['weapon']['dom'] == 'R' for sp_ in cr.frame_specs)
   and abs(pl[0] + pr[0]) < 0.03 and abs(pl[1] - pr[1]) < 0.03 and abs(pl[2] - pr[2]) < 0.03,
   'the mirrored left-handed swing hits with the right hand at the mirrored place (%s vs %s)' % (np.round(pl, 2), np.round(pr, 2)))
# the whole mirrored swing (a turning body, an arc, a chest twist) is the left-handed one reflected, frame by frame
twist = json.loads(json.dumps(lefty)); twist['name'] = 'twist'
twist['beats'][1]['pelvis'] = {'pos': [0.05, 0.95, 0.1], 'rot_deg': [8, -35, 6]}; twist['beats'][1]['chest_deg'] = [5, -20, 4]
cl, tl = passes.synthesize(drv, twist); cr, tr = passes.synthesize(drv, passes.mirror_spec(twist))
worst = max(float(np.linalg.norm(drv.socket_pos('L', a_) * np.array([-1, 1, 1]) - drv.socket_pos('R', b_))) for a_, b_ in zip(cl.world, cr.world))
ok(worst < 0.04, 'a mirrored turning swing is the reflection of the original in every frame (worst %.3f m)' % worst)

# a clip WITH a weapon bone: the reader takes the blade from the bone (Kenshi: Prop2 +Y), the grip point from it, and
# the weapon hand from where it sits, so a sheet read from it rebuilds the blade where the original had it
sp_s = passes.load_spec(os.path.join(SPECS, 'overhead_slam.move.json')); c_s, t_s = passes.synthesize(drv, sp_s)
g = os.path.join(d, 'with_prop.glb'); gltf.write_glb(g, m, [c_s], tails=rm.get('tails'))
sh = analyze.analyze(g)
c2, t2 = passes.synthesize(drv, sh)
p2_ = drv.rig.b('Bip01 Prop2'); pel_ = drv.rig.b('Bip01')
def tipr(Wf): R_ = Wf[p2_][:3, :3] / np.linalg.norm(Wf[p2_][:3, :3], axis=0); return Wf[p2_][:3, 3] + R_ @ np.array([0, 0.85, 0]) - Wf[pel_][:3, 3]
nn_ = min(len(c_s.world), len(c2.world))
dt_ = [float(np.linalg.norm(tipr(c_s.world[k]) - tipr(c2.world[k]))) for k in range(nn_)]
ok(sh['source']['weapon_bone'] == 'Bip01 Prop2' and all(b['grip'] in ('1h_R', '2h') for b in sh['beats']) and float(np.median(dt_)) < 0.25,
   'a clip with a weapon bone is read from the bone and rebuilt with the blade where it was (tip %.2f m median from the original)' % float(np.median(dt_)))
# a clip that opens with the hips turned 40 degrees from the root (a combat stance): the sheet faces the ROOT's way and
# keeps the turn in the pelvis, instead of turning the whole move (in game the character faces its root's way)
c_t, t_t = passes.synthesize(drv, passes.load_spec(os.path.join(SPECS, 'overhead_slam.move.json')), smooth_iters=0)
pb = drv.rig.b('Bip01 Pelvis'); qy = mx.q_axis_angle([0, 1, 0], np.radians(40))
c_t.tracks[pb]['r'] = np.array([mx.q_mul(qy, r_) for r_ in c_t.tracks[pb]['r']])
g = os.path.join(d, 'stance.glb'); gltf.write_glb(g, m, [c_t], tails=rm.get('tails'))
y0 = analyze.analyze(g)['beats'][0]['pelvis']['rot_deg'][1]
ok(abs(y0 - 40) < 6, 'a stance with the hips turned 40 deg from the root keeps that turn in the sheet (start yaw %.1f)' % y0)
# a flight (no weapon): after lift-off the feet ride with the body at leg's length, the empty hands are placed by the
# full arm solver (never let go), and they reach where the sheet puts them
fly = {'format': 'pza.move.spec', 'name': 'fly', 'length_s': 3.0, 'weapon': {'dom': 'R'}, 'stance_L': [[0, 0.8]], 'stance_R': [[0, 0.8]],
       'beats': [{'t': 0.0, 'grip': 'none', 'hand_rel': {'L': [0.2, -0.05, 0.05], 'R': [-0.2, -0.05, 0.05]}},
                 {'t': 0.8, 'pelvis': {'pos': [0, 0.85, 0.05], 'rot_deg': [20, 0, 0]}},
                 {'t': 1.6, 'pelvis': {'pos': [0, 1.6, 1.0], 'rot_deg': [85, 0, 0]}, 'hand_rel': {'L': [0.12, 0.1, 1.0], 'R': [-0.12, 0.1, 1.0]}},
                 {'t': 3.0, 'pelvis': {'pos': [0, 1.7, 3.0], 'rot_deg': [85, 0, 10]}, 'hand_rel': {'L': [0.6, 0.05, 0.45], 'R': [-0.6, 0.05, 0.45]}}]}
clip, tel = passes.synthesize(drv, fly)
pe = drv.rig.b('Bip01'); legs = {e['side']: ch for e, ch in drv.legs}
gap = []
for k in range(int(1.4 * 30), len(clip.world)):
    Wk = clip.world[k]
    for sd, ch in legs.items():
        pts = drv.rig.chain_points(ch, Wk); gap.append(float(np.linalg.norm(pts[-1] - pts[0])) / float(drv.leg_lens[[e['name'] for e, c in drv.legs if e['side'] == sd][0]]))
reach_ok = []
for k in (int(1.6 * 30), len(clip.world) - 1):
    Wk = clip.world[k]; sp_ = clip.frame_specs[k]
    for sd in 'LR':
        sh = drv.rig.chain_points([c for e, c in drv.arms if e['side'] == sd][0], Wk)
        tg = np.asarray(sp_['free_hands'][sd]); hand = sh[-1]
        if np.linalg.norm(tg - sh[0]) < 0.95 * drv.weapon_rig[sd]['reach']: reach_ok.append(float(np.linalg.norm(hand - tg)))
ok(tel['counters']['hand_releases'] == 0 and min(gap) > 0.9 and max(gap) < 1.01 and reach_ok and max(reach_ok) < 0.05,
   'a flight: feet hang at leg length (%.2f-%.2f of the leg), no hand let go, hands within %.3f m of their places' % (min(gap), max(gap), max(reach_ok) if reach_ok else -1))
P = np.asarray(clip.world)[:, :, :3, 3]; acc = np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=2) * 900
body_b = [i for i, n_ in enumerate(drv.rig.names) if not any(x in n_ for x in ('Prop', 'Finger'))]
ok(float(acc[:, body_b].max()) < 150, 'a flight has no joint jolts (worst %.0f m/s^2)' % float(acc[:, body_b].max()))
print('\n%d failed' % len(fails) if fails else '\nall passed')
sys.exit(1 if fails else 0)
