import os, re, subprocess
build=r"D:\ninfer-hip-migrate\build"
# need per-exe hipfat dumps
import glob
print([os.path.basename(p) for p in glob.glob(build+r"\*hipfat*")])
