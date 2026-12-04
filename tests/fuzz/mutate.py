# PZA's Kenshi Motion Lab - mutation check: plant known bugs in a scratch copy of the code and make sure the fuzzers
# catch every one (a fuzzer that passes with the bug planted proves nothing). Author: PZA. GPLv3.
#   python tests/fuzz/mutate.py
import os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (file, exact text, replacement, fuzzer + args that must FAIL with the bug planted)
MUTANTS = [
    ('motionlab/profiles.py', "def valid_curve(key, v):\n",
     "def valid_curve(key, v):\n    return True\n", ['tests/fuzz/fuzz_curves.py', '60']),
    ('motionlab/profiles.py', "and bool(np.all(np.isfinite(v))) and float(np.max(np.abs(v))) <= lim)",
     "and True)", ['tests/fuzz/fuzz_curves.py', '120']),
    ('motionlab/curves.py', "if not (np.isfinite(length) and 0 < length <= 600): raise ValueError",
     "if False: raise ValueError", ['tests/fuzz/fuzz_reference.py', '300']),
    # the 2026-11-19 benchmark fixes (tests/test_animals.py must notice each one undone)
    ('motionlab/motion.py', "if neck in r.idx and not self.neck_carries_legs:", "if neck in r.idx:", ['tests/test_animals.py']),
    ('motionlab/motion.py', "tgt = (1 - fold) * (pts0[-1] if tgt is None else np.asarray(tgt)) + fold * ft",
     "tgt = ft if tgt is None else (1 - fold) * np.asarray(tgt) + fold * ft", ['tests/test_animals.py']),
    ('motionlab/motion.py', "le = min(lift, 0.45 * drv.leg_lens.get(e['name'], lift / 0.45))", "le = lift", ['tests/test_animals.py']),
    ('motionlab/motion.py', "                if True:\n                    if hips is not None:",
     "                if hips is not None:\n                    if hips is not None:", ['tests/test_animals.py']),
    # 2026-11-20, two T-posed / lopsided Meshy bodies (tests/test_rest_pose.py must notice each one undone)
    ('motionlab/motion.py', "if rigmap.get('plan') == 'biped': self.lower_arms(rigmap.get('arms', []))", "pass", ['tests/test_rest_pose.py']),
    ('motionlab/motion.py', "if not roll_body or ball[2] <= 0.0: continue", "if ball[2] <= FOOT_ROLL_MIN * rig.height: continue",
     ['tests/test_rest_pose.py']),
    # 2026-12-04, combat moves: the move-sheet reader (fuzz_movespec.py) and the passes / sheet reader (test_combat_passes.py)
    ('motionlab/passes.py', "if not (math.isfinite(x) and lo <= x <= hi): raise SpecError", "if False: raise SpecError",
     ['tests/fuzz/fuzz_movespec.py', '120']),
    ('motionlab/passes.py', "if not np.all(np.isfinite(a)) or float(np.max(np.abs(a))) > lim: raise SpecError",
     "if False: raise SpecError", ['tests/fuzz/fuzz_movespec.py', '120']),
    ('motionlab/analyze.py', "if not (np.isfinite(L) and 0 < L <= MAX_LEN_S): raise AnalyzeError",
     "if not np.isfinite(L): raise AnalyzeError", ['tests/fuzz/fuzz_movespec.py', '30']),
    ('motionlab/passes.py', "cur = next((p for a, b, p in lk if a - 1e-9 <= t <= b + 1e-9), None)", "cur = None",
     ['tests/test_combat_passes.py']),
    ('motionlab/passes.py', "if stops and stops[k]: self.m0[k] = 0.0", "pass", ['tests/test_combat_passes.py']),
    ('motionlab/passes.py', "        if F['impact']: continue ", "        if False: continue ", ['tests/test_combat_passes.py']),
    ('motionlab/passes.py', "F['hand'][dom] = F['hand'][dom] + nrm * (-hit[0] + 0.004 * H)", "pass", ['tests/test_combat_passes.py']),
    ('motionlab/motion.py', "hilt = grip - sep * d", "hilt = grip + sep * d", ['tests/test_combat_passes.py']),
    ('motionlab/analyze.py', "yaw = np.degrees(np.unwrap(np.arctan2(D[:, 0, 2], D[:, 2, 2])))",
     "yaw = np.degrees(np.arctan2(D[:, 0, 2], D[:, 2, 2]))", ['tests/test_combat_passes.py']),
    ('motionlab/analyze.py', "if yv[1] > 0.5 or yv[2] < -0.6:", "if False:", ['tests/test_combat_passes.py']),
]

caught = 0
for i, (rel, old, new, cmd) in enumerate(MUTANTS):
    td = tempfile.mkdtemp(prefix='mlmut%d_' % i)
    for sub in ('motionlab', 'tests'):
        shutil.copytree(os.path.join(ROOT, sub), os.path.join(td, sub), ignore=shutil.ignore_patterns('__pycache__', 'kenshi_curves.json'))
    p = os.path.join(td, rel); src = open(p, encoding='utf-8').read()
    if src.count(old) != 1: print('MUTANT %d: anchor not found in %s (update this file)' % (i, rel)); sys.exit(2)
    open(p, 'w', encoding='utf-8').write(src.replace(old, new))
    r = subprocess.run([sys.executable] + [os.path.join(td, cmd[0])] + cmd[1:], cwd=td, capture_output=True, text=True, timeout=1800)
    ok = r.returncode != 0
    caught += ok
    print('mutant %d (%s): %s' % (i, rel, 'CAUGHT' if ok else 'MISSED  <- the fuzzer did not notice'))
    shutil.rmtree(td, ignore_errors=True)
print('mutation check: %d / %d caught: %s' % (caught, len(MUTANTS), 'PASS' if caught == len(MUTANTS) else 'FAIL'))
sys.exit(0 if caught == len(MUTANTS) else 1)
