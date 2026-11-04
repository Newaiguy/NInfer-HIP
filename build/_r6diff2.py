
import difflib, os
root=r"D:\ninfer-hip-migrate"
stage=os.path.join(root,"build","_r6stage")
cur={"ggml_bridge.h":r"infer\src\ops\linear\gguf\ggml_bridge.h",
     "ggml_bridge_vec.cuh":r"infer\src\ops\linear\gguf\ggml_bridge_vec.cuh",
     "recurrent.cuh":r"infer\src\ops\linear_attention\gated_delta_net\recurrent.cuh"}
for k,relp in cur.items():
    a=open(os.path.join(root,relp),encoding="utf-8",errors="replace").read().splitlines()
    b=open(os.path.join(stage,k),encoding="utf-8",errors="replace").read().splitlines()
    d=list(difflib.unified_diff(b,a,fromfile="r6/"+k,tofile="cur/"+k,lineterm="",n=1))
    print("="*20,k,"diff lines",len(d))
    print("\n".join(d[:120]))
