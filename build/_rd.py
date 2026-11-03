import sys
for f in sys.argv[1:]:
    print("=====", f)
    d = open(f, "rb").read().decode("utf-8", "replace")
    for line in d.splitlines():
        if line.startswith("===") or "prefill=" in line:
            print(repr(line))
