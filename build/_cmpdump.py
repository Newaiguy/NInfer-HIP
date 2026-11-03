import sys, hashlib, os
a, b = sys.argv[1], sys.argv[2]
names = ["kpages","vpages","kscale","vscale","tables","rows","pos"]
for n in names:
    fa = os.path.join(a, n + "_14.bin")
    fb = os.path.join(b, n + "_14.bin")
    if not os.path.exists(fa) or not os.path.exists(fb):
        print(n, "MISSING", os.path.exists(fa), os.path.exists(fb))
        continue
    da = open(fa,'rb').read(); db = open(fb,'rb').read()
    if da == db:
        print(n, "IDENTICAL bytes=%d sha=%s" % (len(da), hashlib.sha256(da).hexdigest()[:16]))
    else:
        nd = sum(1 for x,y in zip(da,db) if x!=y)
        first = next(i for i,(x,y) in enumerate(zip(da,db)) if x!=y)
        print(n, "DIFF bytes=%d/%d ndiff=%d first=%d" % (len(da),len(db),nd,first))
