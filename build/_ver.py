import re
def ver(p):
    d=open(p,'rb').read()
    s=set(m.group(0).decode('latin1') for m in re.finditer(rb'(?:AMD )?clang version [0-9][0-9A-Za-z.-]*',d))
    return s
for tag,p in [("SHIP",r"D:\ninfer-hip-migrate\build\old6.exe"),("NEW",r"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe")]:
    print(tag, sorted(ver(p))[:6])