import io, json, zlib, struct, base64, copy
def png(w,h,pix):
    raw=b"".join(b"\x00"+bytes(pix[y*w*3:(y+1)*w*3]) for y in range(h))
    def chunk(t,d):
        c=t+d
        return struct.pack(">I",len(d))+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))
            +chunk(b"IDAT",zlib.compress(raw,6))+chunk(b"IEND",b""))
W=H=448
pix=bytearray(W*H*3)
for y in range(H):
    for x in range(W):
        i=(y*W+x)*3
        pix[i:i+3]= bytes((230,20,20)) if (x<W//2 and y<H//2) else bytes((0,0,0))
data=png(W,H,pix)
src=json.load(io.open(r"D:\ninfer-hip-migrate\build\_req_bars.json",encoding="utf-8"))
d=copy.deepcopy(src); d["max_tokens"]=40
for part in d["messages"][0]["content"]:
    if part.get("type")=="image_url":
        part["image_url"]["url"]="data:image/png;base64,"+base64.b64encode(data).decode()
    elif part.get("type")=="text":
        part["text"]="A red square sits in one corner of this black image. Which corner: top-left, top-right, bottom-left, or bottom-right? Answer with one of these four."
io.open(r"D:\ninfer-hip-migrate\build\_req_corner.json","w",encoding="utf-8").write(json.dumps(d))
print("corner png written (true answer: top-left)")
