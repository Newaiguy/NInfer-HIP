# 决定性：artifact gdn/output 的列序 vs GGUF ssm_out 的列序
# 如果 artifact 保持 GGUF 的 tiled value-head 列序，而引擎没有 input_columns 置换 → 引擎 BUG
# 如果 artifact 已 untile 成 grouped，引擎 direct 乘就正确
import numpy as np, struct, json, os

os.chdir(r'D:\ninfer-hip-migrate\build')
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856

# ---------- GGUF 解析 ----------
def parse_gguf(gpath):
    gf = open(gpath, 'rb'); gf.read(8)
    n_t = struct.unpack('<Q', gf.read(8))[0]; n_kv = struct.unpack('<Q', gf.read(8))[0]
    def rs():
        n = struct.unpack('<Q', gf.read(8))[0]; return gf.read(n).decode('utf-8', 'replace')
    def rv(t):
        if t == 8: n = struct.unpack('<Q', gf.read(8))[0]; gf.read(n); return
        if t == 9: et = struct.unpack('<I', gf.read(4))[0]; n = struct.unpack('<Q', gf.read(8))[0]; [rv(et) for _ in range(n)]; return
        if t in (0, 1, 7): gf.read(1)
        elif t in (2, 3): gf.read(2)
        elif t in (4, 5, 6): gf.read(4)
        elif t in (10, 11): gf.read(8)
        elif t == 12: gf.read(8)
    for _ in range(n_kv): rs(); rv(struct.unpack('<I', gf.read(4))[0])
    info = {}
    for _ in range(n_t):
        nm = rs(); nd = struct.unpack('<I', gf.read(4))[0]
        dims = struct.unpack('<%dQ' % nd, gf.read(8 * nd))
        qt = struct.unpack('<I', gf.read(4))[0]; off = struct.unpack('<Q', gf.read(8))[0]
        info[nm] = (dims, qt, off)
    DATA = (gf.tell() + 31) & ~31  # GGUF tensor 数据 32 字节对齐
    return gf, info, DATA

gguf_f, info, DATA = parse_gguf(GGUF)

# layer_bisect 的反量化实现（验证过）—— 独立命名空间
lb = open('layer_bisect.py').read().split('if __name__')[0]
lb = lb.replace("open('iq1m_grid_2048.bin'", "open(r'D:/ninfer-hip-migrate/build/iq1m_grid_2048.bin'")
ns = {}
exec(compile(lb, 'layer_bisect.py', 'exec'), ns)
DEQF, BB = ns['DEQF'], ns['BB']

a = open(ART, 'rb')
hd = a.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; a.seek(32)
hdr = json.loads(a.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

def deq_row(src_off, ncols, fmt, src, row):
    rb = (ncols // 256) * BB[fmt]
    if src == 'gguf':
        gguf_f.seek(src_off + row * rb)
        raw = gguf_f.read(rb)
    else:
        a.seek(ART_HDR + src_off + row * rb)
        raw = a.read(rb)
    blocks = [raw[i * BB[fmt]:(i + 1) * BB[fmt]] for i in range(ncols // 256)]
    return np.concatenate([DEQF[fmt](b) for b in blocks])

# ---------- GGUF ssm_out row0 (tiled) ----------
dims, qt, off = info['blk.0.ssm_out.weight']   # GGUF 存 (6144, 5120): 每行 6144 列, 5120 行
Grow = deq_row(DATA + off, dims[0], 'gguf_iq1_m', 'gguf', 0)
print('GGUF ssm_out row0 mean abs', np.abs(Grow).mean())

# ---------- artifact gdn/output row0 ----------
v = binds['text/layers/0/gdn/output']
if 'parts' in v:
    p = v['parts'][0]; o = objs[p['object']]; start_row = p['range'][0] // o['shape'][1]
else:
    o = objs[v['object']]; start_row = 0
fmt_a = o['format']; ncols_a = o['shape'][1]
print('artifact:', fmt_a, o['shape'], 'start_row', start_row)
Wart = deq_row(o['offset'], ncols_a, fmt_a, 'art', start_row)
print('artifact row0 mean abs', np.abs(Wart).mean())

# ---------- 列序判定 ----------
# 官方 input_columns: tiled col c -> grouped idx input_columns[c]
GDN_HEAD_DIM, GDN_KEY_HEADS, GDN_VALUE_HEADS = 128, 16, 48
per_key = GDN_VALUE_HEADS // GDN_KEY_HEADS  # 3
cols = np.arange(6144)
th, lane = cols // GDN_HEAD_DIM, cols % GDN_HEAD_DIM
gh = (th % GDN_KEY_HEADS) * per_key + th // GDN_KEY_HEADS
ic = gh * GDN_HEAD_DIM + lane

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

print('\n=== 列序判定 (row0) ===')
print('A) artifact 直接 == GGUF (tiled 保持):  cos =', cos(Wart, Grow))
print('B) artifact[input_columns] == GGUF (已 untile): cos =', cos(Wart[ic], Grow))
print('   (if B >> A: artifact 已是 grouped 列序, 引擎 direct 乘正确)')
print('   (if A >> B: artifact 保持 tiled 列序, 引擎必须加 input_columns 置换)')

print('\nGGUF row0[:8]    :', np.round(Grow[:8], 4))
print('Wart row0[:8]     :', np.round(Wart[:8], 4))
print('Wart[ic][:8]      :', np.round(Wart[ic][:8], 4))