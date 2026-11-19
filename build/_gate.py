#!/usr/bin/env python3
"""Performance + correctness gate for a ninfer build.

Runs a fixed set of arms against a known-good baseline and fails (exit 1) on:
  * decode / prefill regression beyond the per-arm tolerance
  * a wrong answer token sequence (needle arms)

Usage:
  python build/_gate.py                 # check build/infer_mini.exe
  python build/_gate.py --update        # re-record the baseline from this build
  python build/_gate.py --exe build/H10.exe --arms 8k,mtp
"""
import argparse, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
BASE = os.path.join(ROOT, 'build', '_gate_baseline.json')

ARMS = {
  '8k':  dict(tasks='tasks_cp8km.txt',   ctx=16384,  max_new=12, extra=["--no-think", ], expect='22 37 18 42 24 48'),
  # ctx 100000 (not 131072/110000): the prompt is 98,155 tokens, and the page pool has to fit in
  # what is left after the 11.76 GB of weights (3.81 GB). At 110,000 tokens the pool asks for
  # 1.97 GB, leaves only 1.23 GB of startup headroom, and the engine *silently* drops to a half
  # speed path (prefill 350 / decode 11.8 instead of 424 / 24.8) with no error line anywhere.
  # Same task, same answer tokens; the pool just has to fit.
  '96k': dict(tasks='tasks_fw96k.txt',   ctx=100000, max_new=8,  extra=["--no-think", ], expect=None),
  '128k': dict(tasks='tasks_true128k.txt', ctx=131072, max_new=6, extra=["--no-think", ], expect=None),
  'mtp': dict(tasks='tasks_t3kL.txt',    ctx=8192,   max_new=63, extra=["--no-think", '--spec','mtp','--draft-tokens','5'], expect=None),
}
TOL = 0.03   # 3% regression is a fail; run-to-run noise on this box is <1%
# The mtp arm is inherently noisier: acceptance depth changes how many tokens a verify step
# retires, so the same binary lands anywhere in +-10% depending on which draft slots hit.
TOL_BY_ARM = {'mtp': 0.12}


def run(exe, arm):
    a = ARMS[arm]
    cmd = [sys.executable, os.path.join(ROOT, 'probe_rebuilt', 'run_capture.py'), exe, MODEL,
           '--tasks', os.path.join(ROOT, a['tasks']), '--ctx', str(a['ctx']),
           '--max-new', str(a['max_new']), '--kv', 'rk4v4-e8'] + a['extra']
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors='replace').stdout
    pre = re.search(r'prefill=([0-9.]+)', out)
    dec = re.search(r'decode=([0-9.]+)', out)
    ids = re.search(r'===IDS \w+=== ([0-9 ]+)', out)
    return dict(prefill=float(pre.group(1)) if pre else 0.0,
                decode=float(dec.group(1)) if dec else 0.0,
                ids=(ids.group(1).strip() if ids else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', default=os.path.join(ROOT, 'build', 'infer_mini.exe'))
    ap.add_argument('--arms', default='8k,96k,mtp')
    ap.add_argument('--update', action='store_true')
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    ref = {}
    if os.path.exists(BASE):
        ref = json.load(open(BASE, encoding='utf-8'))

    result, failed = {}, False
    for arm in arms:
        got = run(args.exe, arm)
        want = ref.get(arm)
        result[arm] = got
        line = '%-4s decode %7.2f  prefill %8.1f' % (arm, got['decode'], got['prefill'])
        if args.update or not want:
            print(line + '   (recorded)')
            continue
        tol = TOL_BY_ARM.get(arm, TOL)
        d_ok = got['decode'] >= want['decode'] * (1 - tol)
        p_ok = got['prefill'] >= want['prefill'] * (1 - tol)
        e_ok = (not ARMS[arm]['expect']) or (got['ids'].startswith(ARMS[arm]['expect']))
        tag = []
        tag.append('decode %+.1f%%' % ((got['decode'] / want['decode'] - 1) * 100 if want['decode'] else 0))
        tag.append('prefill %+.1f%%' % ((got['prefill'] / want['prefill'] - 1) * 100 if want['prefill'] else 0))
        if not e_ok:
            tag.append('WRONG-IDS')
        print(line + '   ' + ' '.join(tag) + ('   FAIL' if not (d_ok and p_ok and e_ok) else ''))
        failed = failed or not (d_ok and p_ok and e_ok)

    if args.update:
        base = ref if ref else {}
        base.update(result)
        with open(BASE, 'w', encoding='utf-8') as f:
            json.dump(base, f, indent=1, sort_keys=True)
        print('baseline updated -> %s' % BASE)
        return 0
    print('GATE: ' + ('FAIL' if failed else 'PASS'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
