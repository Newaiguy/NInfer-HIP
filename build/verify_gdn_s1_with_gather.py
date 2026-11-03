# GDN s1 完整对拍（修正）：o_proj CPU 参考必须应用 GGUF input_columns gather
# 旧脚本直接 on_cpu @ outW.T，和旧引擎错错相抵；这里改为 on_cpu[ic] @ outW.T
import numpy as np, os, struct, json
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu=lambda x:x/(1+np.exp(-x))
def bf(n, shp=None):
    u=np.fromfile(n,dtype='<u2').astype('<u4'); f=(u<<np.uint32(16)).view('<f4')
    return f.reshape(*shp) if shp else f
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def dm(bk,rows):
    off,sh,fmt=obj_of(bk); bb=BB[fmt]; fn=DEQF[fmt]; nb=sh[1]//256; rb=nb*bb; M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb; M[r]=np.concatenate([fn(data[base+i*bb:base+(i+1)*bb]) for i in range(nb)])
    return M

# GGUF GDN output input_columns: tiled column c -> grouped activation index
f = open(r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer','rb')
hd=f.read(32); jb=struct.unpack('<Q',hd[8:16])[0]; f.seek(32); hdr=json.loads(f.read(jb))
objs={o['id']:o for o in hdr['objects']}
ic_obj=objs['auxiliary/000000']; f.seek(249856+ic_obj['offset'])
ic=np.frombuffer(f.read(ic_obj['bytes']),dtype='<i4').astype(np.int64)
assert len(ic)==6144 and sorted(ic.tolist())==list(range(6144))

# 输入数据（同旧脚本：decode s1）
gidx,step=0,1
h=bf('gdn_h_%d_s%d.bin'%(gidx,step),(1,5120)).astype(np.float64)
o_eng=bf('gdn_o_%d_s%d.bin'%(gidx,step)).reshape(48,128).astype(np.float64)
on_eng=bf('gdn_on_%d_s%d.bin'%(gidx,step)).reshape(48,128).astype(np.float64)
x_eng=bf('gdn_x_after_%d.bin'%gidx).reshape(1,5120).astype(np.float64)

# 用 CPU scan 结果和 gated_rmsnorm 重建（沿用已验证的 o_eng，隔离 o_proj）
real=gidx+gidx//3
z_eng=bf('gdn_z_%d_s%d.bin'%(gidx,step)).reshape(48,128).astype(np.float64)
n_off,_,_=obj_of('text/layers/%d/gdn/norm'%real); wn=read_bf16_obj(n_off,128).astype(np.float64)
inv=1.0/np.sqrt((o_eng**2).mean(axis=1,keepdims=True)+1e-6)
on_cpu=o_eng*inv*wn*silu(z_eng)
print('gated output vs engine on: cos=%.9f normratio=%.6f' % (cos(on_cpu,on_eng),np.linalg.norm(on_cpu)/np.linalg.norm(on_eng)))

# output projection with and without official gather
outW=dm('text/layers/%d/gdn/output'%real,5120).astype(np.float64)
on_flat=on_cpu.reshape(-1)
y_bad=(on_flat@outW.T)
y_good=(on_flat[ic]@outW.T)
x_bad=h[0]+y_bad
x_good=h[0]+y_good
print('engine x_after norm:',np.linalg.norm(x_eng))
print('CPU no-gather x: norm=%.6f cos(engine)=%.8f' % (np.linalg.norm(x_bad),cos(x_bad,x_eng)))
print('CPU gathered x:  norm=%.6f cos(engine)=%.8f' % (np.linalg.norm(x_good),cos(x_good,x_eng)))
print('projection delta |good-bad|:',np.linalg.norm(y_good-y_bad))
