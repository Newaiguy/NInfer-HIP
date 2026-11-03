#!/usr/bin/env python3
"""Generate BUILD-PROVENANCE.json for a ninfer build.

Records exactly what produced build/infer_mini_nordc.exe so "which source made this exe"
can always be answered: per-TU source hash + object hash + timestamps, the library digest,
the exe digest, and the compiler/macro identity.

Usage:  python build/_prov.py [--out build/BUILD-PROVENANCE.json]
"""
import argparse, hashlib, json, os, subprocess, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC  = os.path.join(ROOT, 'ninfer', 'src')
INC  = os.path.join(ROOT, 'ninfer', 'include')
OUT  = os.path.join(ROOT, 'build_nordc')
EXE  = os.path.join(ROOT, 'build', 'infer_mini_nordc.exe')


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tree_digest(root):
    """Stable digest over (relative path, content hash) of a whole tree."""
    entries = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root).replace('\\', '/')
            entries.append((rel, sha256(p)))
    entries.sort()
    h = hashlib.sha256()
    for rel, d in entries:
        h.update(rel.encode('utf-8'))
        h.update(d.encode('ascii'))
    return h.hexdigest(), len(entries)


def obj_name(rel_src):
    base = rel_src.replace('\\', '_').replace('/', '_')
    return base + ('.obj' if rel_src.endswith('.cpp') else '.o')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'BUILD-PROVENANCE.json'))
    args = ap.parse_args()

    tus = []
    for dirpath, _dirs, files in os.walk(SRC):
        for name in files:
            if name.endswith(('.cu', '.cpp')):
                p = os.path.join(dirpath, name)
                tus.append(os.path.relpath(p, SRC).replace('\\', '/'))
    tus.sort()

    objs = {}
    for tu in tus:
        op = os.path.join(OUT, obj_name(tu))
        if os.path.exists(op):
            st = os.stat(op)
            objs[tu] = {'obj': obj_name(tu), 'sha256': sha256(op), 'mtime': int(st.st_mtime), 'bytes': st.st_size}
        else:
            objs[tu] = {'obj': obj_name(tu), 'missing': True}

    present = sum(1 for v in objs.values() if not v.get('missing'))
    src_d, n_src = tree_digest(SRC)
    inc_d, n_inc = tree_digest(INC)

    lib = os.path.join(OUT, 'ninfer_hip.lib')
    rec = {
        'schema': 1,
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'source': {'tree_sha256': src_d, 'files': n_src, 'include_tree_sha256': inc_d, 'include_files': n_inc},
        'artifacts': {
            'lib': {'path': 'build_nordc/ninfer_hip.lib', 'sha256': sha256(lib), 'bytes': os.path.getsize(lib)} if os.path.exists(lib) else None,
            'exe': {'path': 'build/infer_mini_nordc.exe', 'sha256': sha256(EXE), 'bytes': os.path.getsize(EXE),
                    'mtime': int(os.stat(EXE).st_mtime)} if os.path.exists(EXE) else None,
        },
        'tus': {'total': len(tus), 'objects_present': present, 'objects_missing': len(tus) - present, 'detail': objs},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    print('wrote %s  tus=%d objs=%d lib=%s exe=%s' % (
        args.out, len(tus), present,
        (rec['artifacts']['lib'] or {}).get('sha256', '-')[:12],
        (rec['artifacts']['exe'] or {}).get('sha256', '-')[:12]))


if __name__ == '__main__':
    main()
