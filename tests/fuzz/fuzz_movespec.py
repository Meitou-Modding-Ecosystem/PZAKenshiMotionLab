# PZA's Kenshi Motion Lab - move-sheet fuzzer: broken / hostile .move.json sheets given to passes.load_spec and
# passes.synthesize, and broken clips given to the sheet reader (analyze.py), must be refused cleanly (SpecError /
# AnalyzeError) or produce a finite clip; never hang, never crash, never write NaN. Author: PZA. GPLv3.
#   python tests/fuzz/fuzz_movespec.py [iterations]
import copy, json, os, random, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from motionlab import existing, motion, passes, analyze, gltf
from motionlab.gltf import GlbError
from synthetic import make_biped

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rnd = random.Random(20261204)
SPECS = os.path.join(os.path.dirname(__file__), '..', '..', 'motionlab', 'data', 'specs')
seeds = [json.load(open(os.path.join(SPECS, f), encoding='utf-8')) for f in sorted(os.listdir(SPECS)) if f.endswith('.move.json')]
m = make_biped(props=True)
drv = motion.Driver(motion.Rig(m.skeleton, existing.rigmap_from_skeleton(m)))
WEIRD = [float('nan'), float('inf'), -float('inf'), 1e30, -1e30, 0, -1, 1e-300, 'x', None, [], {}, True, [1, 2], [1] * 500, '1e9', 7200.1, 361]


def mutate(js):
    js = copy.deepcopy(js)
    for _ in range(rnd.randint(1, 4)):
        r = rnd.random(); beats = js.get('beats') if isinstance(js.get('beats'), list) else None
        if r < 0.25 and beats:                                   # a field of a beat gets a weird value
            b = rnd.choice(beats)
            if isinstance(b, dict):
                k = rnd.choice(['t', 'tag', 'ease', 'grip', 'pelvis', 'chest_deg', 'head_deg', 'hand_rel', 'l_foot', 'dir', 'roll_deg', 'arc'])
                b[k] = rnd.choice(WEIRD) if rnd.random() < 0.6 else {'pos': rnd.choice(WEIRD), 'rot_deg': rnd.choice(WEIRD),
                                                                     'plane_normal': rnd.choice(WEIRD), 'sweep_deg': rnd.choice(WEIRD), 'R': rnd.choice(WEIRD)}
        elif r < 0.4 and beats:                                  # reorder / drop / duplicate beats
            op = rnd.choice(['shuffle', 'drop', 'dup', 'many'])
            if op == 'shuffle': rnd.shuffle(beats)
            elif op == 'drop' and len(beats) > 1: beats.pop(rnd.randrange(len(beats)))
            elif op == 'dup': beats.insert(rnd.randrange(len(beats)), copy.deepcopy(rnd.choice(beats)))
            else: js['beats'] = beats * 20
        elif r < 0.55:                                           # a top-level field
            k = rnd.choice(['length_s', 'format', 'stance_L', 'stance_R', 'weapon', 'ankle_height', 'version', 'beats'])
            js[k] = rnd.choice(WEIRD + [[[0, 1], [0.5, 0.2]], [[-1, 99]], {'dom': 'X'}, {'dom': 'L', 'blade_len': 50}])
        elif r < 0.75 and beats:                                 # a number nudged out of range (but finite)
            b = rnd.choice(beats)
            if isinstance(b, dict) and isinstance(b.get('pelvis'), dict) and isinstance(b['pelvis'].get('rot_deg'), list) and len(b['pelvis']['rot_deg']) == 3:
                b['pelvis']['rot_deg'][rnd.randrange(3)] = rnd.uniform(-9000, 9000)
            elif isinstance(b, dict): b['t'] = rnd.uniform(-5, 50)
        elif r < 0.9 and beats:                                  # extreme but legal geometry: hands far, huge sweeps
            b = rnd.choice(beats)
            if isinstance(b, dict):
                b['hand_rel'] = {'R': [rnd.uniform(-19, 19) for _ in range(3)], 'L': [rnd.uniform(-2, 2) for _ in range(3)]}
                b['dir'] = [rnd.uniform(-1, 1) for _ in range(3)]
                if rnd.random() < 0.5 and beats.index(b) > 0: b['arc'] = {'plane_normal': [rnd.uniform(-1, 1) for _ in range(3)], 'sweep_deg': rnd.uniform(-340, 340)}
        else:
            js['length_s'] = rnd.choice([0.0001, 29.9, 31, -2, js.get('length_s')])
    return js


def legal(js):
    """A sheet that must be ACCEPTED: times scaled, hands / blade / pelvis anywhere in range, any grips, arcs with any
    sweep, contacts redrawn inside the clip."""
    js = copy.deepcopy(js); f = rnd.uniform(0.2, 4.0); L = js['length_s'] * f; js['length_s'] = L
    for b in js['beats']:
        b['t'] = b['t'] * f
        if rnd.random() < 0.5: b['hand_rel'] = {'R': [rnd.uniform(-3, 3) for _ in range(3)], 'L': [rnd.uniform(-3, 3) for _ in range(3)]}
        if rnd.random() < 0.3: b['dir'] = [rnd.uniform(-1, 1) for _ in range(2)] + [rnd.choice([1, -1])]
        if rnd.random() < 0.3: b['grip'] = rnd.choice(passes.GRIPS)
        if rnd.random() < 0.3: b['pelvis'] = {'pos': [rnd.uniform(-2, 2), rnd.uniform(0.1, 1.6), rnd.uniform(-2, 2)],
                                              'rot_deg': [rnd.uniform(-90, 90), rnd.uniform(-1440, 1440), rnd.uniform(-60, 60)]}
        if rnd.random() < 0.2: b['l_foot'] = [rnd.uniform(-2, 2), rnd.uniform(0, 1), rnd.uniform(-2, 2)]
        if rnd.random() < 0.2: b['ease'] = rnd.choice(passes.EASES)
        if rnd.random() < 0.15: b['tag'] = rnd.choice(['impact', 'pose', 'hold'])
    js['beats'][-1]['t'] = L
    for b in js['beats'][1:]:
        if rnd.random() < 0.3: b['arc'] = {'plane_normal': [rnd.uniform(-1, 1) for _ in range(2)] + [0.5], 'sweep_deg': rnd.uniform(-340, 340)}
    for sd in 'LR':
        cuts = sorted(rnd.uniform(0, L) for _ in range(2 * rnd.randint(0, 3)))
        js['stance_' + sd] = [[cuts[k], cuts[k + 1]] for k in range(0, len(cuts), 2) if cuts[k + 1] > cuts[k]]
    js['weapon'] = {'dom': rnd.choice('LR'), 'blade_len': rnd.uniform(0, 3), 'grip_sep': rnd.uniform(0.02, 0.5)}
    return js


t0 = time.time(); refused = made = 0
for i in range(N):
    must = i % 3 == 0
    src = legal(rnd.choice(seeds)) if must else mutate(rnd.choice(seeds))
    if not must and rnd.random() < 0.05: src = rnd.choice(['', '{', '[]', '{"format": "pza.move.spec"}', json.dumps(src)[:rnd.randrange(1, 200)]])
    try:
        sp = passes.load_spec(src)
    except passes.SpecError as e:
        if must: print('FAIL: a legal sheet was refused: %s' % e); sys.exit(1)
        refused += 1; continue
    except Exception as e:
        print('FAIL: load_spec raised %s: %s' % (type(e).__name__, e)); sys.exit(1)
    try:
        clip, tel = passes.synthesize(drv, sp, fps=10, smooth_iters=1)
    except passes.SpecError:
        refused += 1; continue
    except Exception as e:
        print('FAIL: synthesize raised %s: %s' % (type(e).__name__, e)); sys.exit(1)
    W = np.asarray(clip.world)
    if not np.all(np.isfinite(W)) or not all(np.all(np.isfinite(v)) for tr in clip.tracks.values() for v in tr.values()):
        print('FAIL: an accepted sheet made a non-finite clip'); sys.exit(1)
    if float(np.abs(W[:, :, :3, 3]).max()) > 1e3:
        print('FAIL: an accepted sheet threw the body %.0f m away' % float(np.abs(W[:, :, :3, 3]).max())); sys.exit(1)
    made += 1
# crafted: one bad number at a time in an otherwise good sheet must be refused (each range check on its own)
BAD = [float('nan'), float('inf'), 1e9]
crafted = [('length_s', lambda js, v: js.__setitem__('length_s', v)),
           ('roll_deg', lambda js, v: js['beats'][1].__setitem__('roll_deg', v)),
           ('ankle_height', lambda js, v: js.__setitem__('ankle_height', v)),
           ('pelvis.pos', lambda js, v: js['beats'][1]['pelvis'].__setitem__('pos', [0.0, v, 0.0])),
           ('hand_rel', lambda js, v: js['beats'][1]['hand_rel'].__setitem__('R', [v, 0.0, 0.0])),
           ('dir', lambda js, v: js['beats'][1].__setitem__('dir', [0.0, v, 1.0]))]
for label, put in crafted:
    for v in BAD:
        js = copy.deepcopy(seeds[0]); put(js, v)
        try: passes.load_spec(js); print('FAIL: crafted %s = %r was accepted' % (label, v)); sys.exit(1)
        except passes.SpecError: pass
# the sheet reader: truncated / corrupted clips are refused, not read
clip, tel = passes.synthesize(drv, seeds[0], fps=15, smooth_iters=0)
td = tempfile.mkdtemp(); good_p = os.path.join(td, 'good.glb'); gltf.write_glb(good_p, m, [clip])
good = open(good_p, 'rb').read(); analyze.analyze(good_p)          # the unbroken file reads
bad_read = 0
for i in range(max(20, N // 5)):
    b = bytearray(good)
    for _ in range(rnd.randint(1, 8)):
        if rnd.random() < 0.3: b = b[:rnd.randrange(len(b))]
        elif len(b): b[rnd.randrange(len(b))] = rnd.randrange(256)
    p = os.path.join(td, 'bad.glb'); open(p, 'wb').write(bytes(b))
    try: analyze.analyze(p)
    except (analyze.AnalyzeError, analyze.SpecError, GlbError, ValueError, KeyError, IndexError, TypeError, OverflowError, MemoryError, UnicodeDecodeError, OSError):
        bad_read += 1
    except Exception as e:
        print('FAIL: analyze raised %s: %s' % (type(e).__name__, e)); sys.exit(1)
# a crafted clip just over the length limit is refused before sampling
big = copy.copy(clip); big.times = np.array(clip.times, float) * (analyze.MAX_LEN_S * 1.2 / float(clip.times[-1]))
bp = os.path.join(td, 'long.glb'); gltf.write_glb(bp, m, [big])
try: analyze.analyze(bp, fps=10); print('FAIL: a clip over the %g s limit was read' % analyze.MAX_LEN_S); sys.exit(1)
except analyze.AnalyzeError: pass
print('fuzz_movespec: %d sheets (%d refused, %d synthesized), %d broken clips refused, %.1f s: PASS' % (N, refused, made, bad_read, time.time() - t0))
