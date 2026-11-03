import glob, os, re, struct
pat = b"gather_columns"
for p in glob.glob(r"D:\\ninfer-hip-migrate\\build_nordc\\_lib_members\\*"):
    try:
        d = open(p, "rb").read()
    except Exception:
        continue
    if pat in d:
        # count occurrences and check if it appears as a defined symbol (COFF: value/type bytes)
        print(os.path.basename(p), len(d), d.count(pat))
