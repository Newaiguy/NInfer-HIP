
import struct, json, numpy as np
exec(open(r"D:\ninfer-hip-migrate\build\_mtp_orderdeq3.py").read().split('cands={')[0])
def cos(a,b):
    na=np.linalg.norm(a); nb_=np.linalg.norm(b)
    return 0.0 if na==0 or nb_==0 else float(a@b/(na*nb_))

tests = [
  # (art row, gguf tensor, gguf row, label)
  (6143,  'blk.64.attn_q.weight', 6143,  'concat: q last'),
  (6143,  'blk.64.attn_q.weight', 12031, 'deint: q last = h23d255'),
  (7168,  'blk.64.attn_q.weight', 6144,  'concat: gate row0'),
  (7168,  'blk.64.attn_q.weight', 256,   'deint: gate row0 = h0 gate d0'),
  (7169,  'blk.64.attn_q.weight', 257,   'deint: gate row1'),
  (13311, 'blk.64.attn_q.weight', 12287, 'gate last (both)'),
  (256,   'blk.64.attn_q.weight', 256,   'concat: q row256=attn_q 256'),
  (256,   'blk.64.attn_q.weight', 512,   'deint: q row256 = h1 d0 = attn_q 512'),
]
for artrow, name, grow, label in tests:
    a = artv(artrow)
    g = ggv(name, grow)
    print("art %5d vs %s[%5d] cos=%+0.4f   %s" % (artrow, name.split('.')[-2], grow, cos(a,g), label))
