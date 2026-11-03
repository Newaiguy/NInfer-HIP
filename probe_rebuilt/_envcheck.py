import os, sys
print("NINFER_NORDC =", repr(os.environ.get("NINFER_NORDC")))
print("nordc == 1 →", os.environ.get("NINFER_NORDC") == "1")