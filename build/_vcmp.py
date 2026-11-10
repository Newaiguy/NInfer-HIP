"""Compare artifact vision layer-0 weights against the reference mmproj GGUF."""
import json
import math
import os
import struct

ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
GGUF = r"D:\ninfer-hip-migrate\build\mmproj-qwen3.8-27b-bf16.gguf"


def read_gguf(path):
    f = open(path, "rb")
    f.read(4)
    struct.unpack("<I", f.read(4))
    n_t = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    def rs():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def rv(t):
        if t in (0, 1):
            return f.read(1)[0]
        if t in (2, 3):
            return struct.unpack("<H", f.read(2))[0]
        if t in (4, 5):
            return struct.unpack("<I", f.read(4))[0]
        if t == 6:
            return struct.unpack("<f", f.read(4))[0]
        if t == 7:
            return f.read(1)[0]
        if t == 8:
            return rs()
        if t == 9:
            at = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rv(at) for _ in range(n)]
        if t == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if t == 11:
            return struct.unpack("<q", f.read(8))[0]
        if t == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(t)

    align = 32
    for _ in range(n_kv):
        k = rs()
        v = rv(struct.unpack("<I", f.read(4))[0])
        if k == "general.alignment":
            align = int(v)
    pos = f.tell()
    data = (pos + align - 1) // align * align
    info = {}
    for _ in range(n_t):
        name = rs()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        tt = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        info[name] = (dims, tt, off)
    return f, data, info


def gguf_bf16(f, data, info, name):
    dims, tt, off = info[name]
    n = 1
    for d in dims:
        n *= d
    f.seek(data + off)
    if tt == 30:  # BF16
        raw = f.read(2 * n)
        return [struct.unpack("<f", struct.pack("<I", struct.unpack("<H", raw[2 * i:2 * i + 2])[0] << 16))[0]
                for i in range(n)]
    if tt == 0:  # F32
        return list(struct.unpack("<%df" % n, f.read(4 * n)))
    raise ValueError("unsupported gguf type %d for %s" % (tt, name))


class Artifact:
    def __init__(self, path):
        self.f = open(path, "rb")
        size = os.path.getsize(path)
        buf = self.f.read(1024 * 1024)
        i = buf.find(b"{")
        self.obj, _ = json.JSONDecoder().raw_decode(buf[i:i + 900000].decode("utf-8", errors="replace"))
        self.index = {o["id"]: o for o in self.obj["objects"]}
        self.bindings = self.obj["bindings"]
        self.base = size - self.obj["files"][0]["payload_bytes"]

    def bf16(self, binding):
        entry = self.bindings[binding]
        if "object" in entry:
            return self._read(entry["object"])
        out = []
        for part in entry.get("parts", []):
            values = self._read(part["object"])
            lo, hi = part.get("range", [0, len(values)])
            out.extend(values[lo:hi])
        return out

    def _read(self, object_id):
        o = self.index[object_id]
        n = 1
        for d in o["shape"]:
            n *= d
        self.f.seek(self.base + o["offset"])
        raw = self.f.read(2 * n)
        return [struct.unpack("<f", struct.pack("<I", struct.unpack("<H", raw[2 * i:2 * i + 2])[0] << 16))[0]
                for i in range(n)]


def cmp(label, a, b):
    n = min(len(a), len(b))
    diffs = [abs(a[i] - b[i]) for i in range(n)]
    mx = max(diffs)
    mean = sum(diffs) / n
    exact = sum(1 for d in diffs if d == 0.0)
    print("%-34s n=%d max=%.6g mean=%.6g exact=%d/%d" % (label, n, mx, mean, exact, n))


def main():
    f, data, info = read_gguf(GGUF)
    art = Artifact(ART)
    h = 1152
    names = sorted(n for n in info if n.startswith("v.blk.0."))
    print("gguf layer0 tensors:", names)
    qkv = gguf_bf16(f, data, info, "v.blk.0.attn_qkv.weight")
    for idx, part in enumerate(("attention/query", "attention/key", "attention/value")):
        ref = qkv[idx * h * h:(idx + 1) * h * h]
        mine = art.bf16("vision/layers/0/" + part)
        cmp("layer0 " + part + " vs qkv[%d]" % idx, mine, ref)
    cmp("layer0 attention/output vs attn_out", art.bf16("vision/layers/0/attention/output"),
        gguf_bf16(f, data, info, "v.blk.0.attn_out.weight"))
    cmp("layer0 mlp/fc1 vs ffn_up", art.bf16("vision/layers/0/mlp/fc1"),
        gguf_bf16(f, data, info, "v.blk.0.ffn_up.weight"))
    cmp("layer0 mlp/fc2 vs ffn_down", art.bf16("vision/layers/0/mlp/fc2"),
        gguf_bf16(f, data, info, "v.blk.0.ffn_down.weight"))


if __name__ == "__main__":
    main()
