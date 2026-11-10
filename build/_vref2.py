"""Sweep layout hypotheses for the engine's vision qkv projection against mmproj weights."""
import sys

import numpy as np

sys.path.insert(0, r"D:\ninfer-hip-migrate\build")
import _gguf_probe as g

DUMP = r"D:\ninfer-hip-migrate\build\vdump"
T = 784
H = 1152


def main():
    buf, meta, tensors, data_start, align = g.parse()
    by = {t["name"]: t for t in tensors}
    wqkv = g.decode(buf, by["v.blk.0.attn_qkv.weight"], data_start).reshape(3456, 1152).astype(np.float32)
    bqkv = g.decode(buf, by["v.blk.0.attn_qkv.bias"], data_start).astype(np.float32)

    norm1 = np.fromfile(DUMP + r"\l0_norm1.f32", dtype=np.float32)
    qkv = np.fromfile(DUMP + r"\l0_qkv.f32", dtype=np.float32)

    x_tok = norm1.reshape(T, H)
    x_dim = norm1.reshape(H, T)

    refs = {
        "tok@W.T": x_tok @ wqkv.T + bqkv,                      # (T, 3456)
        "W@dim": (wqkv @ x_dim).T + bqkv,                      # (T, 3456)
        "W@dim-nobias": (wqkv @ x_dim).T,
        "tok@W.T-nobias": x_tok @ wqkv.T,
    }
    cands = {
        "qkv(tok,3456)": qkv.reshape(T, 3456),
        "qkv(3456,tok)": qkv.reshape(3456, T).T,
    }
    for cn, c in cands.items():
        for rn, r in refs.items():
            d = np.abs(c - r).max()
            if d < 1.0:
                print("MATCH %-16s %-16s max=%.4f" % (cn, rn, d))
            else:
                print("      %-16s %-16s max=%.4f" % (cn, rn, d))

    # per-block statistics for the most likely pair
    c = cands["qkv(tok,3456)"]
    r = refs["tok@W.T"]
    print("candidate mean/std", float(c.mean()), float(c.std()))
    print("ref       mean/std", float(r.mean()), float(r.std()))
    print("first row cand", c[0, :6])
    print("first row ref ", r[0, :6])


if __name__ == "__main__":
    main()
