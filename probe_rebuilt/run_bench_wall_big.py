import os, subprocess, sys
ROOT=r"D:\ninfer-hip-migrate"; OUT=os.path.join(ROOT,"build_nordc")
BINS=os.path.join(ROOT,"bench_bins")
ROCM_BIN=r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS=r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
def vc_env():
    bat=os.path.join(OUT,"_env.bat")
    with open(bat,"w",newline="\r\n") as f:
        f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
    r=subprocess.run(["cmd","/c",bat],capture_output=True,text=True,errors="replace")
    env={}
    for line in r.stdout.splitlines():
        if "=" in line:
            k,v=line.split("=",1); env[k.upper()]=v
    return env
ENV=vc_env()
EXE=os.path.join(OUT,"bench_vec_wall.exe")
def bench(binp,ty,rb,rows,k,iters,cols=1):
    r=subprocess.run([EXE,binp,str(ty),str(rb),str(rows),str(k),str(iters),str(cols)],
                     capture_output=True,text=True,errors="replace",env=ENV)
    return (r.stdout or r.stderr or "").strip()

def replicate(src, dst, n):
    sz=os.path.getsize(src)
    if os.path.exists(dst) and os.path.getsize(dst)==sz*n: return sz*n
    with open(src,'rb') as f: d=f.read()
    with open(dst,'wb') as f:
        for _ in range(n): f.write(d)
    return sz*n

cases=[
 ("blk.1.ffn_down.weight.bin",21,7480,5120,17408,32,"IQ3_S ffn_down x32(1.23GB)"),
 ("blk.1.ffn_down.weight.bin",21,7480,5120,17408,128,"IQ3_S ffn_down x128(4.9GB)"),
 ("blk.2.ffn_up.weight.bin",21,2200,17408,5120,32,"IQ3_S ffn_up x32(1.23GB)"),
 ("output.weight.bin",12,2880,248320,5120,1,"Q4_K lm_head 715MB"),
 ("token_embd.weight.bin",22,1640,248320,5120,1,"IQ2_S embd 407MB"),
 ("blk.28.ffn_down.weight.bin",12,9792,5120,17408,1,"Q4_K ffn_down 50MB(cache)"),
]
print("=== cols=1 (decode) ===")
for fn,ty,rb,rows,k,n,label in cases:
    src=os.path.join(BINS,fn)
    if not os.path.exists(src): print("skip",fn); continue
    if n>1:
        dst=os.path.join(BINS,fn.replace(".bin","_x%d.bin"%n))
        tot=replicate(src,dst,n); rows2=rows*n
    else:
        dst=src; tot=os.path.getsize(src); rows2=rows
    it=max(3, int(2_500_000_000/ max(tot,1)))
    print("%-34s size=%6.2fGB rows=%d -> %s" % (label, tot/1e9, rows2,
          bench(dst,ty,rb,rows2,k,it,1)), flush=True)
print("=== cols=4 ===")
for fn,ty,rb,rows,k,n,label in cases[:3]:
    src=os.path.join(BINS,fn)
    dst=os.path.join(BINS,fn.replace(".bin","_x%d.bin"%n)) if n>1 else src
    tot=os.path.getsize(dst); rows2=rows*n
    it=max(3, int(2_500_000_000/max(tot,1)))
    print("%-34s -> %s" % (label, bench(dst,ty,rb,rows2,k,it,4)), flush=True)
