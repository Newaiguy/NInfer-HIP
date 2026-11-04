
import os, hashlib, glob
root=r"D:\ninfer-hip-migrate"
r1=os.path.join(root,"releases","ninfer-hip-0.1.0-pre-r1")
cur=os.path.join(root,"ninfer","src")
def find(tree, name):
    out=[]
    for dp,dn,fn in os.walk(tree):
        for f in fn:
            if f==name: out.append(os.path.join(dp,f))
    return out
def h(p):
    return hashlib.sha256(open(p,'rb').read()).hexdigest()
names=["gguf_linear.cpp","ggml_bridge.cu","decode.cpp","causal_softmax_attention.cpp",
       "context_kv_materialize.cpp","dynamic_grouped_conv.cpp","linear_topk.cpp","draft.cpp","prompt.cu"]
for n in names:
    a=find(r1,n); b=find(cur,n)
    if not a or not b:
        print(n,"MISSING r1=%d cur=%d"%(len(a),len(b))); continue
    # match by suffix
    for cp in b:
        rel=os.path.relpath(cp,cur)
        cand=[x for x in a if x.endswith(rel.replace("\\","/")) or x.replace("\\","/").endswith(rel.replace("\\","/"))]
        if cand:
            d=h(cand[0])!=h(cp)
            print(("DIFF " if d else "same "),rel,len(open(cp,'rb').read()),"->",cand[0][len(r1):])
        else:
            print("noR1",rel)
