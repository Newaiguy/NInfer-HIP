# Verify ninfer embed output against GGUF token_embd (IQ2_S) dequant reference.
# layers_dump.bin record[0] = embed (-1, 7, 5120) bf16.
import struct, json, numpy as np

GRID = json.load(open(r'D:\ninfer-hip-migrate\build\iq2s_grid.json'))  # 1024 uint64

def bf16arr(buf):
    u = np.frombuffer(buf, dtype='<u2')
    return (u.astype(np.uint32) << 16).view(np.float32)

def bf16_of_2(b):
    # GGUF block scale d is IEEE fp16 (ggml_half), not bf16.
    return struct.unpack('<e', b)[0]

def dequant_iq2s_block(blk):
    """82-byte block -> 256 floats, llama.cpp dequantize_row_iq2_s order."""
    d = bf16_of_2(blk[0:2])
    qs = blk[2:66]        # 64B: [0:32) grid idx, [32:64) signs
    qh = blk[66:74]       # 8B
    sc = blk[74:82]       # 8B
    out = np.empty(256, dtype=np.float32)
    o = 0
    for ib in range(8):
        db0 = d * (0.5 + (sc[ib] & 0xF)) * 0.25
        db1 = d * (0.5 + (sc[ib] >> 4)) * 0.25
        for l in range(4):
            dl = db0 if l < 2 else db1
            gidx = qs[ib*4 + l] | ((qh[ib] << (8 - 2*l)) & 0x300)
            g = GRID[gidx]
            sgn = qs[32 + ib*4 + l]
            # g is 8 int8 bytes (little-endian uint64 -> byte j at shift 8j)
            for j in range(8):
                gv = ((g >> (8*j)) & 0xFF)
                gv = gv - 256 if gv >= 128 else gv
                out[o] = dl * gv * (-1.0 if (sgn & (1 << j)) else 1.0)
                o += 1
    return out

GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
DATA_BEGIN = 10994848
EMB_OFF = 715182080
# token_embd dims [5120, 248320] row-major: row = token, 5120 cols.
ROW_BYTES = (5120 // 256) * 82  # 20 blocks * 82 = 1640

ids = [9906, 13, 966, 345, 1252, 412, 0]

# engine embed dump: first record of layers_dump.bin (header layer=-1, t=7)
dump = open(r'D:\ninfer-hip-migrate\build\layers_dump.bin', 'rb').read()
hdr = struct.unpack('<18i', dump[0:72])
tag = bytes(b if 0 <= b < 256 else 0 for b in hdr[:15]).split(b'\x00')[0]
print('record0 header:', hdr[15], hdr[16], hdr[17], 'tag=', tag)
assert hdr[15] == 5120 and hdr[16] == -1 and hdr[17] == 7, 'expected embed record'
eng = bf16arr(dump[72:72 + 5120*7*2]).reshape(7, 5120)

f = open(GGUF, 'rb')
f.seek(DATA_BEGIN + EMB_OFF)
ref = np.zeros((7, 5120), dtype=np.float32)
for r, tid in enumerate(ids):
    f.seek(DATA_BEGIN + EMB_OFF + tid * ROW_BYTES)
    blk = f.read(ROW_BYTES)
    for i in range(20):
        ref[r, i*256:(i+1)*256] = dequant_iq2s_block(blk[i*82:(i+1)*82])

def cos(a, b):
    a = a.ravel(); b = b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

print('cos(eng, ref) =', cos(eng, ref))
for r in range(7):
    print(f'row {r} (id {ids[r]}): cos={cos(eng[r], ref[r]):.7f} maxdiff={float(np.max(np.abs(eng[r]-ref[r]))):.4f}')
# per-block check to locate any mismatched block
for r in range(1):
    for i in range(20):
        c = cos(eng[r, i*256:(i+1)*256], ref[r, i*256:(i+1)*256])
        if c < 0.9999:
            print(f'row{r} block{i} cos={c:.6f}')
