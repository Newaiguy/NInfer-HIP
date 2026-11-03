import hashlib, os, sys
root = r"D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r2"
man = os.path.join(root, "MANIFEST.sha256")
rows = []
n = 0
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    for fn in sorted(filenames):
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, root).replace("\\", "/")
        if rel == "MANIFEST.sha256":
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                h.update(b)
        rows.append((rel, h.hexdigest(), os.path.getsize(p)))
        n += 1
rows.sort()
with open(man, "w", encoding="utf-8", newline="\n") as f:
    f.write("# ninfer-hip 0.1.0-pre-r2 MANIFEST (sha256, path relative to this directory)\n")
    f.write("# format: <sha256>  <relative/path>\n")
    f.write("# files: %d  bytes: %d\n" % (len(rows), sum(r[2] for r in rows)))
    for rel, dig, size in rows:
        f.write("%s  %s\n" % (dig, rel))
print("MANIFEST_JSON", n, sum(r[2] for r in rows))
