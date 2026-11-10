"""Convert the mmproj vision weights into bf16 raw files the engine can upload directly."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\ninfer-hip-migrate\build")
import _gguf_probe as g

OUT = r"D:\ninfer-hip-migrate\build\vision-bf16"


def main():
    buf, meta, tensors, data_start, _ = g.parse()
    by = {t["name"]: t for t in tensors}
    depth = int(meta.get("clip.vision.block_count", 27))
    os.makedirs(OUT, exist_ok=True)

    def get(name):
        t = by[name]
        arr = g.decode(buf, t, data_start)
        if arr is None:
            raise SystemExit("unsupported type for " + name)
        return arr.astype(np.float32)

    files = []

    def write(name, data):
        arr = np.asarray(data, dtype=np.float32).ravel()
        bits = (arr.view(np.uint32) >> 16).astype(np.uint16)
        fname = name.replace("/", "__") + ".bf16"
        with open(os.path.join(OUT, fname), "wb") as fp:
            fp.write(bits.tobytes())
        files.append((name, fname, int(arr.size)))

    for i in range(depth):
        p = "vision/layers/%d/" % i
        qkv = get("v.blk.%d.attn_qkv.weight" % i)          # [1152, 3456] flat, out-major
        write(p + "attention/qkv", qkv)
        write(p + "attention/output", get("v.blk.%d.attn_out.weight" % i))
        write(p + "mlp/fc1", get("v.blk.%d.ffn_up.weight" % i))
        write(p + "mlp/fc2", get("v.blk.%d.ffn_down.weight" % i))

    write("vision/merger/fc1", get("mm.0.weight"))
    write("vision/merger/fc2", get("mm.2.weight"))
    write("vision/post_ln_weight", get("v.post_ln.weight"))
    write("vision/post_ln_bias", get("v.post_ln.bias"))

    for i in range(depth):
        p = "vision/layers/%d/" % i
        write(p + "norm1_weight", get("v.blk.%d.ln1.weight" % i))
        write(p + "norm1_bias", get("v.blk.%d.ln1.bias" % i))
        write(p + "norm2_weight", get("v.blk.%d.ln2.weight" % i))
        write(p + "norm2_bias", get("v.blk.%d.ln2.bias" % i))
        write(p + "attention/qkv_bias", get("v.blk.%d.attn_qkv.bias" % i))
        write(p + "attention/output_bias", get("v.blk.%d.attn_out.bias" % i))
        write(p + "mlp/fc1_bias", get("v.blk.%d.ffn_up.bias" % i))
        write(p + "mlp/fc2_bias", get("v.blk.%d.ffn_down.bias" % i))

    with open(os.path.join(OUT, "manifest.tsv"), "w", encoding="utf-8") as fp:
        fp.write("# name\tfile\telems\n")
        for name, fname, count in files:
            fp.write("%s\t%s\t%d\n" % (name, fname, count))

    total = sum(c for _, _, c in files) * 2
    print("wrote %d tensors, %.3f GB into %s" % (len(files), total / 1e9, OUT))


if __name__ == "__main__":
    main()
