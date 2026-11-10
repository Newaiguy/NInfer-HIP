"""Numerically compare the engine's vision block-0 dumps against a numpy reference."""
import json
import os
import struct
import sys

import numpy as np

ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
DUMP = r"D:\ninfer-hip-migrate\build\vdump"


def load_artifact():
    f = open(ART, "rb")
    size = os.path.getsize(ART)
    buf = f.read(1024 * 1024)
    i = buf.find(b"{")
    obj, _ = json.JSONDecoder().raw_decode(buf[i:i + 900000].decode("utf-8", errors="replace"))
    index = {o["id"]: o for o in obj["objects"]}
    bindings = obj["bindings"]
    base = size - obj["files"][0]["payload_bytes"]

    def read(object_id):
        o = index[object_id]
        n = 1
        for d in o["shape"]:
            n *= d
        f.seek(base + o["offset"])
        raw = f.read(2 * n)
        return np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)

    def tensor(name):
        entry = bindings[name]
        chunks = []
        if "object" in entry:
            chunks.append(read(entry["object"]))
        else:
            for part in entry.get("parts", []):
                values = read(part["object"])
                lo, hi = part.get("range") or [0, values.size]
                chunks.append(values[lo:hi])
        bits = np.concatenate(chunks).astype(np.uint32)
        vals = (bits << 16).view(np.float32)
        return vals

    return tensor


def load_dump(name):
    path = os.path.join(DUMP, name + ".f32")
    data = np.fromfile(path, dtype=np.float32)
    return data


def main():
    tensor = load_artifact()
    for key in ("l0_norm1", "l0_qkv", "l0_attn_out", "l0_x_attn", "l0_norm2", "l0_up", "l0_down"):
        arr = load_dump(key)
        print("%-12s elems=%d std=%.5f mean=%.5f" % (key, arr.size, arr.std(), arr.mean()))

    h = 1152
    t = 784
    wq = tensor("vision/layers/0/attention/query").reshape(h, h)
    wk = tensor("vision/layers/0/attention/key").reshape(h, h)
    wv = tensor("vision/layers/0/attention/value").reshape(h, h)
    bq = tensor("vision/layers/0/attention/query_bias")
    bk = tensor("vision/layers/0/attention/key_bias")
    bv = tensor("vision/layers/0/attention/value_bias")

    norm1 = load_dump("l0_norm1").reshape(h, t).T  # (t, h) hypothesis
    qkv = load_dump("l0_qkv")
    print("qkv size", qkv.size, "expected", 3 * h * t)

    def diff(a, b):
        n = min(a.size, b.size)
        return float(np.max(np.abs(a.ravel()[:n] - b.ravel()[:n])))

    for name, w, b in (("q", wq, bq), ("k", wk, bk), ("v", wv, bv)):
        ref = norm1 @ w.T + b
        # hypothesis A: dumped as (tokens, dim)
        cand_a = qkv[: t * h].reshape(t, h)
        # hypothesis B: dumped as (dim, tokens)
        cand_b = qkv[: t * h].reshape(h, t).T
        print("%s  A(tok,dim) max=%.5f   B(dim,tok) max=%.5f" % (name, diff(cand_a, ref), diff(cand_b, ref)))


if __name__ == "__main__":
    main()
