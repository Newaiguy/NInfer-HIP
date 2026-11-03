# CPU 完整 prefill 链验证 (embed->64层->lm_head), 用修好的反量化.
# 用法: python cpu_full_prefill.py  [start_layer] [end_layer] [--lmhead]
import numpy as np, struct, sys
exec(open('layer_bisect.py').read().split('if __name__')[0])

silu = lambda xm: xm/(1+np.exp(-xm))
iq1m_tbl = np.frombuffer(open('iq1s_grid.bin','rb').read(), dtype='<i1').reshape(2048,8).astype(np.float32)
def deq_iq1m_block(b0):
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0]>>12)|((sc[1]>>8)&0xF0)|((sc[2]>>4)&0xF00)|(sc[3]&0xF000)
    d = struct.unpack('<e', struct.pack('<H', su))[0]
    out = np.zeros(256, np.float32)
    qs = b0[0:32]; qh = b0[32:48]; y = 0
    for ib in range(8):
        dl1 = d*(2*((sc[ib//2]>>(6*(ib%2)+0))&0x7)+1)
        dl2 = d*(2*((sc[ib//2]>>(6*(ib%2)+3))&0x7)+1)
        qb = qs[4*ib:4*ib+4]; hb = qh[2*ib:2*ib+2]
        idx = [qb[0]|((hb[0]<<8)&0x700), qb[1]|((hb[0]<<4)&0x700), qb[2]|((hb[1]<<8)&0x700), qb[3]|((hb[1]<<4)&0x700)]
        dlt = [(-0.125 if (hb[0]&0x08) else 0.125), (-0.125 if (hb[0]&0x80) else 0.125), (-0.125 if (hb[1]&0x08) else 0.125), (-0.125 if (hb[1]&0x80) else 0.125)]
        for l in range(2): out[y:y+8] = dl1*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
        for l in range(2,4): out[y:y+8] = dl2*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
    return out
DEQF['gguf_iq1_m'] = deq_iq1m_block
BB['gguf_iq1_m'] = 56

attn = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}

def embed_row(tok):
    off, sh, fmt = obj_of('text/token_embedding')
    bpb=BB[fmt]; nblk=5120//256; rb=nblk*bpb
    deqfn=DEQF[fmt]
    rowoff=off+tok*rb
    out=np.zeros(5120,np.float32)
    for bb in range(nblk):
        b0=data[HDR+rowoff+bb*bpb:HDR+rowoff+(bb+1)*bpb]
        out[bb*256:(bb+1)*256]=deqfn(b0)
    return out

def gdn_cpu_delta(x, layer):
    k=5120
    in_off,_,_=obj_of(f'text/layers/{layer}/input_norm'); inw=read_bf16_obj(in_off,k)
    inv=1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6)
    h=(x.astype(np.float32)*float(inv)*(inw+1.0)).astype(np.float32)
    def proj(bk,rows):
        off2,sh2,fmt2=obj_of(bk); return matmul_quant(off2,rows,k,fmt2,h)
    q=proj(f'text/layers/{layer}/gdn/query',2048); kk=proj(f'text/layers/{layer}/gdn/key',2048); v=proj(f'text/layers/{layer}/gdn/value',6144); z=proj(f'text/layers/{layer}/gdn/z',6144)
    conv_off,_,_=obj_of(f'text/layers/{layer}/gdn/convolution')
    cu=np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2],dtype='<u2').astype('<u4')
    W=(cu<<np.uint32(16)).view('<f4').reshape(4,10240)
    qkv=np.concatenate([q,kk,v])
    qkv_c=silu((W[3].astype(np.float64)*qkv.astype(np.float64)).astype(np.float32)).astype(np.float32)
    qc,kc,vc=qkv_c[:2048],qkv_c[2048:4096],qkv_c[4096:]
    qm=qc.reshape(16,128).astype(np.float64); km=kc.reshape(16,128).astype(np.float64); vm=vc.reshape(48,128).astype(np.float64)
    kn=km/np.sqrt((km*km).sum(-1,keepdims=True)+1e-6); qn=qm/np.sqrt((qm*qm).sum(-1,keepdims=True)+1e-6)
    o=np.zeros((48,128))
    for vh in range(48):
        o[vh]=(np.outer(vm[vh],kn[vh//3])@qn[vh//3])/np.sqrt(128)
    n_off,_,_=obj_of(f'text/layers/{layer}/gdn/norm'); normw=read_bf16_obj(n_off,128)
    inv2=1.0/np.sqrt(np.mean(o**2,axis=1,keepdims=True)+1e-6)
    on=(o*inv2*normw[None,:]*silu(z.reshape(48,128))).astype(np.float32).ravel()
    out_off,_,ofmt=obj_of(f'text/layers/{layer}/gdn/output')
    return matmul_quant(out_off,5120,6144,ofmt,on)

def deq_q4k_block(b0):
    d=h2f(struct.unpack('<H',b0[0:2])[0]); dmin=h2f(struct.unpack('<H',b0[2:4])[0])
    scales=b0[4:16]; q=b0[16:144]
    out=np.zeros(256,np.float32)
    def gsm(j):
        if j<4: return scales[j]&63, scales[j+4]&63
        return (scales[j+4]&0xF)|((scales[j-4]>>6)<<4), (scales[j+4]>>4)|((scales[j]>>6)<<4)
    for j in range(0,256,64):
        sc0,m0=gsm((j//64)*2+0); sc1,m1=gsm((j//64)*2+1)
        d1=d*sc0; m1v=dmin*m0; d2=d*sc1; m2v=dmin*m1
        for l in range(32):
            out[j+l]=d1*(q[(j//64)*32+l]&0xF)-m1v
            out[j+32+l]=d2*(q[(j//64)*32+l]>>4)-m2v
    return out

def lmhead(x, idxs):
    fn_off,_,_=obj_of('text/final_norm'); fnw=read_bf16_obj(fn_off,5120)
    inv=1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6)
    xf=(x*inv*(fnw+1.0)).astype(np.float32)
    oh_off, oh_sh, _ = obj_of('text/output_head')
    nblk2=5120//256; rb2=nblk2*144
    lg=np.zeros(len(idxs))
    for j,r in enumerate(idxs):
        rowoff=oh_off+r*rb2; acc=0.0
        for bb in range(nblk2):
            b0=data[HDR+rowoff+bb*144:HDR+rowoff+(bb+1)*144]
            acc+=float(np.dot(deq_q4k_block(b0),xf[bb*256:(bb+1)*256]))
        lg[j]=acc
    return lg

def main():
    start = int(sys.argv[1]) if len(sys.argv)>1 else 0
    end   = int(sys.argv[2]) if len(sys.argv)>2 else 64
    x = embed_row(9419).astype(np.float32)
    gidx = 0; worst = 1.0
    for layer in range(64):
        if layer < start: 
            if layer in attn: pass
            else: gidx += 1
            continue
        if layer >= end: break
        if layer in attn:
            fi = sum(1 for q in range(layer) if q in attn)
            c = cos(x, get_all0('attn-in', fi)); worst=min(worst,c)
            # 用引擎 attn 输出 (CPU attention 太慢; attn 已验证)
            x = get_all0('attn', layer).astype(np.float32)
            x = ffn_cpu(x, layer)
        else:
            c = cos(x, get_all0('gdn-in', gidx)); worst=min(worst,c)
            if c < 0.999:
                print(f'  layer {layer} (gidx {gidx}) x vs eng gdn-in cos={c:.6f} <== DIVERGE')
            x = (x + gdn_cpu_delta(x, layer)).astype(np.float32)
            x = ffn_cpu(x, layer)
            gidx += 1
        print(f'  layer {layer} ok, |x|={np.linalg.norm(x):.1f} (worst cos so far {worst:.6f})')
    if '--lmhead' in sys.argv:
        idxs = list(range(0,60000,97)) + list(range(60000,120000,97)) + list(range(120000,180000,97)) + list(range(180000,248320,97)) + [148636, 32875, 82159, 9419, 98560]
        idxs = sorted(set(idxs))
        lg = lmhead(x, idxs)
        best = idxs[int(np.argmax(lg))]
        print('CPU argmax among sampled:', best, 'score', round(float(lg.max()),4))
        np.save('cpu_full_logits_sample.npy', np.vstack([np.array(idxs), lg]))
    else:
        np.save('cpu_full_hidden.npy', x)

if __name__ == '__main__':
    def get_all0(tag,l):
        pos=0
        while pos+72<=len(D):
            h2=struct.unpack('<18i',D[pos:pos+72]); d,ll,tt=h2[15],h2[16],h2[17]
            t=D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
            if t==tag and ll==l:
                u=np.frombuffer(D[pos+72:pos+72+d*tt*2],dtype='<u2').astype('<u4')
                return (u<<np.uint32(16)).view('<f4').reshape(tt,d).squeeze(0)
            pos+=72+d*tt*2
        raise KeyError((tag,l))
    D = open('layers_fix.bin','rb').read()
    main()
