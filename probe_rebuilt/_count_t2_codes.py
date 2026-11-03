#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fast T2 field distribution via byte histogram + 256-entry field contribution table."""
import json, struct, sys
from collections import Counter

# precompute: for byte value v, the 4 fields and their contributions
field_contrib = {}
for v in range(256):
    c = Counter()
    for j in range(4):
        c[(v >> (2 * j)) & 3] += 1
    field_contrib[v] = c

path = sys.argv[1]
with open(path, "rb") as f:
    head = f.read(32)
    (mlen,) = struct.unpack("<Q", head[8:16])
    manifest = json.loads(f.read(mlen).decode("utf-8"))

objs = manifest.get("objects", [])
t2 = []
for o in objs:
    if not isinstance(o, dict):
        continue
    fmt = str(o.get("format", ""))
    if "t2" in fmt.lower():
        t2.append(o)
print("t2 objects:", len(t2), flush=True)
fmts = Counter(str(o.get("format", "")) for o in objs if isinstance(o, dict))
print("format histogram (top 10):", fmts.most_common(10), flush=True)

dist = Counter()
n_sampled = 0
with open(path, "rb") as f:
    for o in t2[:8]:
        off = int(o.get("offset", 0)); n = int(o.get("bytes", 0))
        if n <= 0:
            continue
        take = min(n, 2 * 1024 * 1024)
        f.seek(off); blob = f.read(take)
        n_sampled += len(blob)
        hist = Counter(blob)
        for v, cnt in hist.items():
            for k, c in field_contrib[v].items():
                dist[k] += cnt * c

tot = sum(dist.values())
print(f"sampled {n_sampled} bytes -> {tot} fields", flush=True)
if tot:
    for k in (0, 1, 2, 3):
        w = {0: "0", 1: "+1", 2: "0", 3: "-1"}[k]
        print(f"  field {k} (w={w}): {dist[k]}  {100.0*dist[k]/tot:.2f}%", flush=True)
    zeros = dist[0] + dist[2]
    print(f"  ZERO: {100.0*zeros/tot:.2f}%   NON-ZERO: {100.0*(tot-zeros)/tot:.2f}%", flush=True)