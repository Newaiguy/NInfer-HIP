import json,subprocess
tok=open(r'D:\ninfer-hip-migrate\build\_tok.txt').read().strip()
def api(method,url,data=None):
    cmd=['curl.exe','-sS','-X',method,url,'-H','Authorization: Bearer '+tok,'-H','Accept: application/vnd.github+json']
    if data is not None:
        open(r'D:\ninfer-hip-migrate\build\_tmpbody.json','w',encoding='utf-8').write(json.dumps(data,ensure_ascii=False))
        cmd+=['-H','Content-Type: application/json; charset=utf-8','--data-binary','@D:\\ninfer-hip-migrate\\build\\_tmpbody.json']
    r=subprocess.run(cmd,capture_output=True)
    return json.loads(r.stdout.decode('utf-8','replace'))
rel=api('GET','https://api.github.com/repos/Newaiguy/NInfer-HIP/releases/429969948')
body=rel['body']
note='> ⚠️ **本版已被 [v0.1.0-pre-r4](https://github.com/Newaiguy/NInfer-HIP/releases/tag/v0.1.0-pre-r4) 取代**：本版 exe 会把引擎诊断行（`[mtp-diag]` / `[rmsnorm-ptr]` / `[attn-fallback]`）串进聊天输出。请改用 pre-r4 的 exe。'
if 'pre-r4' not in body.split(chr(10))[0]:
    body=note+chr(10)+chr(10)+body
out=api('PATCH','https://api.github.com/repos/Newaiguy/NInfer-HIP/releases/429969948',{'body':body})
print('r3 patched:', out.get('id'), 'len', len(out.get('body','')))