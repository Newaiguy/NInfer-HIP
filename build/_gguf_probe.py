"""Careful GGUF parser for the mmproj so the vision weights can be read as a reference."""
import struct
import sys

import numpy as np

PATH = r"D:\ninfer-hip-migrate\build\mmproj-qwen3.8-27b-bf16.gguf"

# ggml types we might meet
TYPE_NAMES = {
    0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0",
    12: "q4_k", 13: "q5_k", 14: "q6_k", 15: "q8_k", 16: "iq2_xxs", 17: "iq2_xs",
    18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs",
    24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64", 29: "iq1_m", 30: "bf16",
}

BLOCK = {
    "f32": (1, 4), "f16": (1, 2), "bf16": (1, 2), "q4_0": (32, 18), "q4_1": (32, 20),
    "q5_0": (32, 22), "q5_1": (32, 24), "q8_0": (32, 34), "q4_k": (256, 144),
    "q5_k": (256, 176), "q6_k": (256, 210), "q8_k": (256, 292), "i8": (1, 1),
}

ALIGN = 32


def read_str(buf, pos):
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return buf[pos:pos + n].decode("utf-8", errors="replace"), pos + n


def read_value(buf, pos, vtype):
    if vtype == 0:
        return struct.unpack_from("<B", buf, pos)[0], pos + 1
    if vtype == 1:
        return struct.unpack_from("<b", buf, pos)[0], pos + 1
    if vtype == 2:
        return struct.unpack_from("<H", buf, pos)[0], pos + 2
    if vtype == 3:
        return struct.unpack_from("<h", buf, pos)[0], pos + 2
    if vtype == 4:
        return struct.unpack_from("<I", buf, pos)[0], pos + 4
    if vtype == 5:
        return struct.unpack_from("<i", buf, pos)[0], pos + 4
    if vtype == 6:
        return struct.unpack_from("<f", buf, pos)[0], pos + 4
    if vtype == 7:
        return bool(struct.unpack_from("<B", buf, pos)[0]), pos + 1
    if vtype == 8:
        return read_str(buf, pos)
    if vtype == 9:
        (etype,) = struct.unpack_from("<I", buf, pos)
        (count,) = struct.unpack_from("<Q", buf, pos + 4)
        pos += 12
        items = []
        for _ in range(count):
            item, pos = read_value(buf, pos, etype)
            items.append(item)
        return items, pos
    if vtype == 10:
        return struct.unpack_from("<Q", buf, pos)[0], pos + 8
    if vtype == 11:
        return struct.unpack_from("<q", buf, pos)[0], pos + 8
    if vtype == 12:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    raise ValueError("unknown value type %d" % vtype)


def parse():
    with open(PATH, "rb") as f:
        buf = f.read()

    magic, version = struct.unpack_from("<4sI", buf, 0)
    assert magic == b"GGUF", magic
    tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
    pos = 24
    meta = {}
    for _ in range(kv_count):
        key, pos = read_str(buf, pos)
        (vtype,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        value, pos = read_value(buf, pos, vtype)
        meta[key] = value

    tensors = []
    for _ in range(tensor_count):
        name, pos = read_str(buf, pos)
        (n_dims,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        dims = list(struct.unpack_from("<%dQ" % n_dims, buf, pos))
        pos += 8 * n_dims
        (ttype,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        (offset,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})

    align = int(meta.get("general.alignment", ALIGN))
    data_start = (pos + align - 1) // align * align
    return buf, meta, tensors, data_start, align


def decode(buf, tensor, data_start):
    info = TYPE_NAMES[tensor["type"]]
    count = 1
    for d in tensor["dims"]:
        count *= d
    start = data_start + tensor["offset"]
    if info == "f32":
        arr = np.frombuffer(buf, dtype="<f4", count=count, offset=start)
    elif info == "f16":
        arr = np.frombuffer(buf, dtype="<f2", count=count, offset=start).astype(np.float32)
    elif info == "bf16":
        raw = np.frombuffer(buf, dtype="<u2", count=count, offset=start)
        arr = ((raw.astype(np.uint32) << 16).view(np.float32))
    else:
        return None
    return arr


def main():
    buf, meta, tensors, data_start, align = parse()
    print("version=%d tensors=%d kv=%d data_start=%d align=%d" % (
        struct.unpack_from("<I", buf, 4)[0], len(tensors), len(meta), data_start, align))
    print("arch=%s clip.has_vision=%s" % (meta.get("general.architecture"), meta.get("clip.has_vision_encoder")))

    by_name = {t["name"]: t for t in tensors}
    for probe in ("v.blk.0.ln1.weight", "v.blk.0.ln2.weight", "v.blk.0.ffn_up.bias"):
        t = by_name.get(probe)
        if t is None:
            print("%-24s MISSING" % probe)
            continue
        arr = decode(buf, t, data_start)
        if arr is None:
            print("%-24s type=%s (not float)" % (probe, TYPE_NAMES[t["type"]]))
            continue
        print("%-24s type=%-5s dims=%-14s n=%-8d mean=%+.4f std=%.4f" % (
            probe, TYPE_NAMES[t["type"]], t["dims"], arr.size, arr.mean(), arr.std()))

    if "v.blk.0.ln1.weight" in by_name:
        t = by_name["v.blk.0.ln1.weight"]
        target = t["dims"][0]
        base = data_start + t["offset"]
        print("\nsearching data base for ln1 mean~1.0 (target %d elems):" % target)
        best = None
        for delta in range(-data_start, 4096 * 64):
            start = base + delta
            if start < 0 or start + 2 * target > len(buf):
                continue
            raw = np.frombuffer(buf, dtype="<u2", count=min(target, 64), offset=start)
            vals = (raw.astype(np.uint32) << 16).view(np.float32)
            score = abs(float(np.mean(vals)) - 1.0)
            if best is None or score < best[0]:
                best = (score, delta, float(np.mean(vals)))
        print("best delta=%d mean=%.4f score=%.4f" % (best[1], best[2], best[0]))


if __name__ == "__main__":
    main()
