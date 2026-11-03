
import struct, sys, io

path = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
f = open(path, "rb")
magic = f.read(4)
ver = struct.unpack("<I", f.read(4))[0]
ntensor = struct.unpack("<Q", f.read(8))[0]
nkv = struct.unpack("<Q", f.read(8))[0]
print("magic", magic, "ver", ver, "ntensors", ntensor, "nkv", nkv)

def rd_str():
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)

SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
FMT = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}

tokens = None
for i in range(nkv):
    key = rd_str().decode("utf-8", "replace")
    t = struct.unpack("<I", f.read(4))[0]
    if t == 8:
        val = rd_str()
        if key == "tokenizer.ggml.model":
            print("tok model:", val.decode("utf-8","replace"))
    elif t == 9:
        at = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if at == 8:
            arr = [rd_str() for _ in range(n)]
            if key == "tokenizer.ggml.tokens":
                tokens = arr
                print("tokens:", n)
        elif at in SZ:
            sz = SZ[at]
            data = f.read(sz * n)
            if key == "tokenizer.ggml.tokens" and at == 5:
                pass
        else:
            print("unhandled array type", at, key); break
    elif t in SZ:
        val = struct.unpack(FMT[t], f.read(SZ[t]))[0]
    else:
        print("unhandled", t, key); break

f.close()
if tokens is None:
    print("NO TOKENS"); sys.exit(1)

def dec(ids):
    out = bytearray()
    for i in ids:
        pieces = tokens[i].decode("latin1")
        # byte fallback <0xNN>
        j = 0
        while j < len(pieces):
            if pieces[j] == "<" and pieces[j:j+3] == "<0x" and pieces[j+5:j+6] == ">":
                try:
                    out.append(int(pieces[j+3:j+5], 16)); j += 6; continue
                except ValueError:
                    pass
            out.append(ord(pieces[j])); j += 1
    return out.decode("utf-8", "replace")

cases = {
 "bf16":          [40,4021,2649,866,5975,11,8754,1970,11,466,2528,8976,5757,13,353,1044],
 "int4 chunked":  [760,3766,1414,321,2193,635,524,6435,866,2610,11,53916,11,466,87941,1928],
 "int4 wmma529":  [2,220,100669,3709,96221,96656,97155,97152,108620,129933,4960,271,12,2972,99927,98822],
 "int4 wmma4781": [71093,12305,198,27,1773,29,198,8442,198,13962,2972,75,319,85,19,4],
 "bf16 4781":     [40,3172,1151,539,36586,279,1379,12,10522,999,13,353,1436,488,2224,3133],
 "int8 run1":     [2,220,17,13,498,8678,9891,25,1412,0,0,0,0,0,0,0],
}
for k, v in cases.items():
    print("=== " + k + " ===")
    print(repr(dec(v)))
