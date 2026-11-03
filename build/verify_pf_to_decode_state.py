# 决定性: 68-token prefill GDN state 末态 == decode s1 的 state_in?
# prefill q/k/v/g/beta (同 run 10-26 12:34) 从零递推 68 token, 末态 vs gdn_state_in_0_s1
import numpy as np
def bf(n, shp=None):
    u=np.fromfile(n,dtype='<u2').astype('<u4'); f=(u<<np.uint32(16)).view('<f4')
    return f.reshape(*shp) if shp else f
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def l2norm(xm): return xm/np.sqrt((xm*xm).sum(axis=-1,keepdims=True)+1e-6)

T=68; Hq,Hv,Dd=16,48,128
q = bf('gdn_q_pf.bin',(T,2048)).astype(np.float64)
k = bf('gdn_k_pf.bin',(T,2048)).astype(np.float64)
v = bf('gdn_v_pf.bin',(T,6144)).astype(np.float64)
g = np.fromfile('gdn_g_pf.bin',dtype='<f4').astype(np.float64)   # 内存 idx = t*48 + vh (column-major [48,T])
bt = np.fromfile('gdn_beta_pf.bin',dtype='<f4').astype(np.float64)
g = g.reshape(T, 48)   # [token, vhead] 直接对应内存顺序
bt = bt.reshape(T, 48)
st = np.zeros((48,128,128),np.float64)
scale=1.0/np.sqrt(Dd)
for t in range(T):
    qm=q[t].reshape(Hq,Dd); km=k[t].reshape(Hq,Dd); vm=v[t].reshape(Hv,Dd)
    kn=l2norm(km); qn=l2norm(qm)
    for vh in range(Hv):
        qh=vh//(Hv//Hq)
        alpha=float(np.exp(g[t,vh])); bv=float(bt[t,vh])
        partial=st[vh]@kn[qh]
        delta=bv*(vm[vh]-alpha*partial)
        st[vh]=alpha*st[vh]+np.outer(delta,kn[qh])
print('prefill 递推末态 norm=%.4f' % np.linalg.norm(st))
st_s1 = np.fromfile('gdn_state_in_0_s1.bin',dtype='<f4').reshape(48,128,128).astype(np.float64)
print('decode s1 state_in norm=%.4f' % np.linalg.norm(st_s1))
c = cos(st, st_s1)
print('prefill末态 vs decode s1 state_in: cos=%.8f  normratio=%.4f  %s' % (
    c, np.linalg.norm(st)/np.linalg.norm(st_s1), 'OK' if c>0.999 else '**FAIL**'))