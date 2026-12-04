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

print('\n%d failed' % len(fails) if fails else '\nall passed')
sys.exit(1 if fails else 0)
