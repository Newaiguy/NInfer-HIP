import os
for name in os.listdir("E:\\"):
    if "infer" in name.lower():
        p = os.path.join("E:\\", name)
        try:
            isl = os.path.islink(p); tgt = os.readlink(p) if isl else ""
        except Exception as e:
            isl, tgt = "EXC", str(e)
        print(repr(name), "isdir", os.path.isdir(p), "islink", isl, "target", tgt)
        try:
            print("   stat", os.stat(p))
        except Exception as e:
            print("   stat EXC", type(e).__name__, e)
