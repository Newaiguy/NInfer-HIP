# 从 ggml-common.h 提取 iq3s_grid (512 u32) 与 iq3xxs_grid (256 u32) 存为二进制.
import re, struct
SRC = r'D:\ninfer-hip-migrate\lucebox-eval\server\deps\llama.cpp\ggml\src\ggml-common.h'
txt = open(SRC, encoding='utf-8', errors='replace').read()
for name, n in [('iq3s_grid', 512), ('iq3xxs_grid', 256)]:
    m = re.search(rf'GGML_TABLE_BEGIN\(uint32_t, {name}, {n}\)\s*\n(.*?)GGML_TABLE_END\(\)', txt, re.S)
    if not m:
        print(name, 'NOT FOUND'); continue
    vals = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))]
    assert len(vals) == n, (name, len(vals))
    with open(f'{name}.bin', 'wb') as f:
        f.write(struct.pack(f'<{n}I', *vals))
    print(name, 'saved', len(vals), 'u32 =', n*4, 'bytes')