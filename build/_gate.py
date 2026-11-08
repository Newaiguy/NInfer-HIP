#!/usr/bin/env python3
"""Performance + correctness gate for a ninfer build.

Runs a fixed set of arms against a known-good baseline and fails (exit 1) on:
  * decode / prefill regression beyond the per-arm tolerance
  * a wrong answer token sequence (needle arms)

Usage:
  python build/_gate.py                 # check build/infer_mini_nordc.exe
  python build/_gate.py --update        # re-record the baseline from this build
  python build/_gate.py --exe build/H10.exe --arms 8k,mtp
"""
import argparse, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
BASE = os.path.join(ROOT, 'build', '_gate_baseline.json')

ARMS = {
  '8k':  dict(tasks='tasks_cp8km.txt',   ctx=16384,  max_new=12, extra=[], expect='22 37 18 42 24 48'),
  # ctx 110000 (not 131072): the prompt is 98k, and on this box a 131072 page pool needs 2.34 GB of
  # KV which no longer fits in the ~2.2 GB left after the weights, so the engine drops to a slow
  # path (prefill 338 / decode 11.7 instead of 422 / 24.9). Same task, same tokens, just a pool that fits.
  '96k': dict(tasks='tasks_fw96k.txt',   ctx=110000, max_new=8,  extra=[], expect=None),
  '128k': dict(tasks='tasks_true128k.txt', ctx=131072, max_new=6, extra=[], expect=None),
  'mtp': dict(tasks='tasks_t3kL.txt',    ctx=8192,   max_new=63, extra=['--spec','mtp','--draft-tokens','2'], expect=None),
}
TOL = 0.03   # 3% regression is a fail; run-to-run noise on this box is <1%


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
    ap.add_argument('--exe', default=os.path.join(ROOT, 'build', 'infer_mini_nordc.exe'))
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
        d_ok = got['decode'] >= want['decode'] * (1 - TOL)
        p_ok = got['prefill'] >= want['prefill'] * (1 - TOL)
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
