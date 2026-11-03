# 自包含逐层 decode step1 验证（layer_all10, 17:10 run）
# 每层 GDN: x_in -> norm_control h -> CPU proj q/k/v/z -> conv(engine state) -> scan(engine state) 
#          -> gated_rmsnorm -> o_proj -> +x = mixer 输出, 对比 engine gdn
# 然后 FFN 对比 engine mlp
import numpy as np, struct, os, json

ART=r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR=249856
data=open(ART,'rb').read()
f=open(ART,'rb'); hd=f.read(32); jb=struct.unpack('<Q',hd[8:16])[0]; f.seek(32)
hdr=json.loads(f.read(jb))
binds=hdr['bindings']; objmap={o['id']:o for o in hdr['objects']}
def obj_of(bk):
    v=binds[bk]
    if 'parts' in v:
        p=v['parts'][0]; o=objmap[p['object']]; shape=o['shape']; fmt=o['format']
        row_elems=shape[1]; start_row=p['range'][0]//row_elems
        nrows=(p['range'][1]-p['range'][0])//row_elems
        blockbytes={'gguf_iq4_xs':136,'gguf_iq2_xs':74,'gguf_iq2_xxs':66,'gguf_iq2_s':82,
                    'gguf_iq3_s':110,'gguf_iq3_xxs':98,'gguf_iq4_nl':144,'gguf_q4_k':144,
                    'gguf_q8_0':34,'gguf_q2_k':34}.get(fmt,0)
        rowbytes=(row_elems//256)*blockbytes
        return o['offset']+start_row*rowbytes,(nrows,row_elems),fmt
    o=objmap[v['object']]; return o['offset'],o['shape'],o['format']
def h2f(u): return struct.unpack('<e',struct.pack('<H',u))[0]
TABLE4=np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113],dtype=np.int8)
iq3s=[int(x) for x in np.frombuffer(open('iq3s_grid.bin','rb').read(),dtype='<u4')]
iq3xxs=[int(x) for x in np.frombuffer(open('iq3xxs_grid.bin','rb').read(),dtype='<u4')]
def ksigns(v): return v^((v.bit_count()&1)<<7)
def grid_bytes(g):
    b=[(g>>(8*e))&0xFF for e in range(4)]
    return [x-256 if x>=128 else x for x in b]
def deq_iq4xs_block(b0):
    d=h2f(struct.unpack('<H',b0[0:2])[0]); sh=struct.unpack('<H',b0[2:4])[0]; sc_l=b0[4:8]
    out=np.zeros(256,np.float32)
    for u in range(8):
        ls=(sc_l[u//2]>>(4*(u&1))&0xF)|(((sh>>(2*u))&3)<<4)
        s=d*float(ls-32)
        lo0,lo1=struct.unpack('<II',b0[8+16*u:16+16*u]); hi0,hi1=struct.unpack('<II',b0[16+16*u:24+16*u])
        for j,qj in enumerate([lo0,lo1,hi0,hi1]):
            base=u*32+4*j
            for k in range(4):
                bb=(qj>>(8*k))&0xFF
                out[base+k]=float(TABLE4[bb&0xF])*s
                out[base+16+k]=float(TABLE4[bb>>4])*s
    return out
def deq_iq3s_block(b0):
    d=h2f(struct.unpack('<H',b0[0:2])[0]); out=np.zeros(256,np.float32)
    qs=b0[2:66]; qh=b0[66:74]; signs=b0[74:106]; scales=b0[106:110]
    for ib in range(8):
        db=d*(1+2*((scales[ib//2]>>(4*(ib&1)))&0xF))
        for il in range(4):
            g1=grid_bytes(iq3s[qs[8*ib+2*il+0]|((qh[ib]<<(8-2*il))&256)])
            g2=grid_bytes(iq3s[qs[8*ib+2*il+1]|((qh[ib]<<(7-2*il))&256)])
            sg=signs[4*ib+il]
            for j in range(4):
                out[32*ib+8*il+j+0]=db*g1[j]*(-1.0 if(sg&(1<<j)) else 1.0)
                out[32*ib+8*il+j+4]=db*g2[j]*(-1.0 if(sg&(1<<(j+4))) else 1.0)
    return out
def deq_iq3xxs_block(b0):
    d=h2f(struct.unpack('<H',b0[0:2])[0]); out=np.zeros(256,np.float32)
    qs=b0[2:66]; qh=b0[66:74]; scales=b0[74:98]
    for ib in range(8):
        for il in range(4):
            db=d*(0.5+((scales[(ib*4+il)//8]>>(4*((ib*4+il)%8)))&0xF)*0.125)
            g1=grid_bytes(iq3xxs[qs[8*ib+2*il+0]|((qh[ib]<<(8-2*il))&256)])
            g2=grid_bytes(iq3xxs[qs[8*ib+2*il+1]|((qh[ib]<<(7-2*il))&256)])
            for j in range(4):
                out[32*ib+8*il+j+0]=db*g1[j]
                out[32*ib+8*il+j+4]=db*g2[j]
    return out
# q4k 由 layer_bisect 提供
import importlib.util
spec=importlib.util.spec_from_file_location('lb','layer_bisect.py')
lb=importlib.util.module_from_spec(spec)
import sys
sys.argv=['x']
spec.loader.exec_module(lb)
DEQF=lb.DEQF; BB=lb.BB
def matmul_quant(off,rows,k,fmt,hcol):
    blockbytes=BB[fmt]; deqfn=DEQF[fmt]
    out=np.zeros(rows,np.float32); nblk=k//256
    for r in range(rows):
        rowoff=off+r*nblk*blockbytes; acc=0.0
        for bb in range(nblk):
            b0=data[HDR+rowoff+bb*blockbytes:HDR+rowoff+(bb+1)*blockbytes]
            acc+=float(np.dot(deqfn(b0),hcol[bb*256:(bb+1)*256]))
        out[r]=acc
    return out
def read_bf16_obj(off,n):
    u=np.frombuffer(data[HDR+off:HDR+off+n*2],dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').copy()
def silu(x): return x/(1+np.exp(-x))
def bf(name):
    u=np.fromfile(name,dtype='<u2').reshape(-1).astype('<u4'); return (u<<np.uint32(16)).view('<f4')
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))

D=open('layer_all10.bin','rb').read()
def get_all(tag,l):
    pos=0; out=[]
    while pos+72<=len(D):
        h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
        t2=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2==tag and ll==l:
            u=np.frombuffer(D[pos+72:pos+72+d*tt*2],dtype='<u2').astype('<u4')
            out.append((u<<np.uint32(16)).view('<f4').reshape(tt,d))
        pos+=72+d*tt*2
    return out

real_attn={3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
gidx=0
for layer in range(64):
    if layer in real_attn:
        attn_out=get_all('attn',layer); mlp_all=get_all('mlp',layer)
        if len(attn_out)<2 or len(mlp_all)<2: print(f'layer {layer}: skip'); break
        eng_attn=attn_out[1][0].astype(np.float32)
        eng_mlp=mlp_all[1][0].astype(np.float32)
        cpu_mlp=lb.ffn_cpu(eng_attn,layer)
        cm=cos(cpu_mlp,eng_mlp)
        print(f'layer {layer:2d} (ATTN): ffn cos={cm:.6f}{"  <<< DIVERGE" if cm<0.9 else ""}')
        if cm<0.9: break
        continue
    # GDN layer
    xin=get_all('gdn-in',layer)[1][0].astype(np.float32)
    e_gdn=get_all('gdn',layer)[1][0].astype(np.float32)
    e_mlp=get_all('mlp',layer)[1][0].astype(np.float32)
    k=5120
    in_off,in_sh,_=obj_of(f'text/layers/{layer}/input_norm')
    inw=read_bf16_obj(in_off,k)
    inv=1.0/np.sqrt(np.mean(xin.astype(np.float64)**2)+1e-6)
    h=(xin.astype(np.float32)*float(inv)*(inw+1.0)).astype(np.float32)
    def proj(bk,rows):
        off,sh,fmt=obj_of(bk)
        return matmul_quant(off,rows,k,fmt,h)
    q=proj(f'text/layers/{layer}/gdn/query',2048); kk=proj(f'text/layers/{layer}/gdn/key',2048)
    v=proj(f'text/layers/{layer}/gdn/value',6144); z=proj(f'text/layers/{layer}/gdn/z',6144)
    # conv
    conv_off,conv_sh,_=obj_of(f'text/layers/{layer}/gdn/convolution')
    cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2],dtype='<u2').astype('<u4')
    W=(cu<<np.uint32(16)).view('<f4').reshape(4,10240)
    csf=bf(f'conv_state_in_{gidx}_s1.bin')
    w0=csf[0:10240]; w1=csf[10240:20480]; w2=csf[20480:30720]
    p=np.concatenate([q,kk,v])
    conv_pre=W[0]*w0+W[1]*w1+W[2]*w2+W[3]*p
    conv_out=silu(conv_pre).astype(np.float32)
    qc=conv_out[:2048].astype(np.float64).reshape(16,128); kc=conv_out[2048:4096].astype(np.float64).reshape(16,128)
    vc=conv_out[4096:].astype(np.float64).reshape(48,128); zc=z.astype(np.float64).reshape(48,128)
    g=np.fromfile(f'gdn_g_{gidx}_s1.bin',dtype='<f4').astype(np.float64)
    bta=np.fromfile(f'gdn_beta_{gidx}_s1.bin',dtype='<f4').astype(np.float64)
    st=np.fromfile(f'gdn_state_in_{gidx}_s1.bin',dtype='<f4').reshape(48,128,128).astype(np.float64)
    def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)
    kn=l2norm(kc); qn=l2norm(qc)
    scale=1.0/np.sqrt(128)
    o=np.zeros((48,128),np.float64)
    for vh in range(48):
        qh=vh//3
        alpha=float(np.exp(g[vh])); bv=float(bta[vh])
        partial=st[vh]@kn[qh]
        delta=bv*(vc[vh]-alpha*partial)
        o[vh]=(alpha*st[vh]+np.outer(delta,kn[qh]))@qn[qh]*scale
    n_off,_,_=obj_of(f'text/layers/{layer}/gdn/norm')
    normw=read_bf16_obj(n_off,128)
    inv2=1.0/np.sqrt(np.mean(o.astype(np.float64)**2,axis=1,keepdims=True)+1e-6)
    on=(o*inv2*normw[None,:]*silu(zc)).ravel().astype(np.float32)
    out_off,out_sh,out_fmt=obj_of(f'text/layers/{layer}/gdn/output')
    delta=matmul_quant(out_off,out_sh[0],6144,out_fmt,on)
    cpu_gdn=xin.astype(np.float32)+delta
    cg=cos(cpu_gdn,e_gdn)
    cpu_mlp=lb.ffn_cpu(cpu_gdn,layer)
    cm=cos(cpu_mlp,e_mlp)
    flag=''
    if cg<0.99 or cm<0.99: flag='  <<< DIVERGE'
    print(f'layer {layer:2d} (gidx {gidx:2d}): gdn cos={cg:.6f} | ffn cos={cm:.6f}{flag}')
    if flag:
        print(f'    |xin|={np.linalg.norm(xin):.2f} |delta|={np.linalg.norm(delta):.2f} |e_gdn-xin|={np.linalg.norm(e_gdn-xin):.2f}')
        break
    gidx+=1