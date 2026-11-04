
import difflib
d=r"D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache"
a=open(d+r"\prompt.cu.bak_kstage_20261029",encoding="utf-8",errors="replace").read().splitlines()
b=open(d+r"\prompt.cu",encoding="utf-8",errors="replace").read().splitlines()
diff=list(difflib.unified_diff(a,b,"bak_1029","cur",n=2))
print("difflines",len(diff))
print("\n".join(diff[:200]))
