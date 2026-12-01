p='D:/ninfer-hip-migrate/OPTIMIZATION-LOG.md'
before=len(open(p,'rb').read())
txt = """
- 否决 D：把 ki 循环的 #pragma unroll 2 改成全展开（QKKs=16）—— 8K prefill 733.1（对照 969.0）、32K 374.3（对照 790.6），-53%。该 kernel 本就 256 VGPR 且有 spill，全展开后寄存器压力爆掉。已回退到 unroll 2。
- 重启后复核（build/infer_mini_qk3.exe 220,390,400 B sha256 407B4A94331307CF4A6A00ED1A29573DD9D3CF01713658ECB1E06824E24BC6EB，库 462 成员）：8K 979.3/55.13、32K 784.0/45.46、94K（tasks_ab_94k.txt prompt=95038）484.8/30.13，三档 token 与参照逐位一致。
"""
with open(p,'ab') as f: f.write(txt.encode('utf-8'))
print('LOG',before,'->',len(open(p,'rb').read()))
