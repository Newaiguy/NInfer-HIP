
import hashlib, os, sys
cur = r"D:\ninfer-hip-migrate\ninfer"
ref = r"\\?\D:\ninfer-hip-migrate\releases\infer-hip-0.1.0-pre-r6\src\infer"
def hashes(root, subs):
    out = {}
    for sub in subs:
        base = os.path.join(root, sub)
        for dp, dn, fn in os.walk(base):
            for f in fn:
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root).replace("\\", "/")
                try:
                    with open(p, "rb") as fh:
                        out[rel] = hashlib.sha256(fh.read()).hexdigest()
                except Exception as e:
                    out[rel] = "ERR:" + str(e)
    return out
subs = ["src", "include"]
a = hashes(cur, subs)
b = hashes(ref, subs)
print("current files:", len(a), " r6 files:", len(b))
only_a = sorted(set(a) - set(b))
only_b = sorted(set(b) - set(a))
diff = sorted(k for k in set(a) & set(b) if a[k] != b[k])
print("only in current:", len(only_a))
for k in only_a[:40]: print("  +", k)
print("only in r6:", len(only_b))
for k in only_b[:40]: print("  -", k)
print("differing:", len(diff))
for k in diff[:80]: print("  *", k)
