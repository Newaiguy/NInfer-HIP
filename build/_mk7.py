import os,hashlib
S=r"D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r7"
block = """
=== 最终构建 2026-11-02（探针清理后）===
exe: bin/ninfer_mini_nordc.exe
size: 193,910,272 B
sha256: f1de74ae1c279be5420707127fe86b38dc07f6d4b166eb0b14f470998ccd9a3c

四项验证（探针清理后重测，与清理前一致）:
  AR   8K (prompt 2845)  prefill 849.3  decode 36.52
  AR  32K (prompt 31483) prefill 749.0  decode 31.69
  MTPdw2 (prompt 2845)   prefill 852.9  decode 74.61
  126K needle (prompt 126306) prefill 363.8 decode 20.72  输出 K8M2Q9 正确

本版清理: linear_topk.cpp 的 NINFER_LTK_RDBG 块(54行)、
draft.cpp 的 trunk_dbg/pstat/prop_dbg/prop_ent 全部调试块(-5779 B)，
其中 trunk_dbg 块曾 cudaMemsetAsync(value_flat,0x3F) 污染 V，已移除。
"""
p=os.path.join(S,"VERSION.txt")
txt=open(p,encoding="utf-8").read()
if "最终构建 2026-11-02" not in txt:
    txt=txt.rstrip()+"\n"+block
    open(p,"w",encoding="utf-8",newline="\n").write(txt)
n=0;b=0;lines=[]
for root,dirs,files in os.walk(S):
    for f in files:
        if f=="MANIFEST.sha256": continue
        fp=os.path.join(root,f)
        rel=os.path.relpath(fp,S).replace(os.sep,"/")
        h=hashlib.sha256(open(fp,"rb").read()).hexdigest()
        sz=os.path.getsize(fp); n+=1; b+=sz
        lines.append(f"{h}  {rel}")
lines.sort(key=lambda x:x.split("  ",1)[1])
open(os.path.join(S,"MANIFEST.sha256"),"w",encoding="utf-8",newline="\n").write(f"# files: {n} bytes: {b}\n"+"\n".join(lines)+"\n")
print("files",n,"bytes",b)