# Patch .ninfer artifact: de-interleave the gdn value/z weight rows back to GGUF
# head-major order. Interleave (artifact row r of the 6144-row segment):
#   artifact block i (rows [128*i, 128*i+128)) == GGUF block (16*(i%3) + i//3)
# De-interleave: GGUF block gb sits at artifact block b = 3*(gb%16) + gb//16.
# For each gdn layer: value rows [4096, 10240) of the parent object, z rows [10240, 16384).
# Operates on one .ninfer copy; writes only the affected byte ranges via mmap.
import struct, json, mmap, sys, os, shutil, hashlib

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
OUT = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s_fixed.ninfer'
ART_HDR = 249856
BLOCK = {'gguf_iq4_xs': 136, 'gguf_iq2_xs': 74, 'gguf_iq2_xxs': 66, 'gguf_iq2_s': 82,
         'gguf_iq3_s': 110, 'gguf_iq3_xxs': 98, 'gguf_iq4_nl': 144, 'gguf_q4_k': 144,
         'gguf_q8_0': 34, 'gguf_q2_k': 84}

def main():
    # parse header for objects/bindings
    with open(ART, 'rb') as f:
        hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
        hdr = json.loads(f.read(jb))
    objs = {o['id']: o for o in hdr['objects']}
    binds = hdr['bindings']

    # collect segments to fix: (file_offset_of_block0, nrows, ncols, blockbytes)
    targets = []  # (segment_start_byte_in_file, nrows, ncols, bb)
    for name, v in binds.items():
        if not name.startswith('text/layers/') or 'gdn/' not in name:
            continue
        field = name.split('/')[-1]
        if field not in ('value', 'z'):
            continue
        if 'parts' not in v:
            continue
        p = v['parts'][0]
        o = objs[p['object']]
        fmt = o.get('format')
        if fmt not in BLOCK:
            print(f'skip {name}: format {fmt}')
            continue
        ncols = o.get('shape', [0, 0])[1]
        nrows = (p['range'][1] - p['range'][0]) // ncols
        if ncols % 256 != 0:
            raise SystemExit(f'{name}: ncols {ncols} not multiple of 256')
        bb = BLOCK[fmt]
        rowbytes = (ncols // 256) * bb
        start_row = p['range'][0] // ncols
        seg_base = ART_HDR + o['offset'] + start_row * rowbytes
        targets.append((name, seg_base, nrows, ncols, bb, rowbytes))
        print(f'target {name}: seg_base={seg_base} nrows={nrows} ncols={ncols} bb={bb}')

    if not targets:
        raise SystemExit('no targets')

    size = os.path.getsize(ART)
    print(f'artifact size {size}')

    # dry-run: verify de-interleave reconstruction by reading, WITHOUT writing
    with open(ART, 'rb') as f:
        for name, seg_base, nrows, ncols, bb, rowbytes in targets:
            if nrows != 6144:
                print(f'WARN {name}: nrows={nrows} (expected 6144)')
                continue
            # For each GGUF block gb (128 rows), the data lives at artifact block b.
            # Verify the permutation is a bijection over 48 blocks first.
            perm = [3 * (gb % 16) + (gb // 16) for gb in range(48)]
            assert sorted(perm) == list(range(48)), 'permutation not bijective'
            # For verification: read artifact block b, must equal GGUF block 16*(b%3)+b//3.
            # We cannot check against GGUF here (offline), but we can check the inverse:
            # collect block b from artifact, and make sure writing perm back is identity.
            block_bytes = 128 * rowbytes
            f.seek(seg_base)
            buf = f.read(nrows * rowbytes)
            # reconstruct: new[gb*block_bytes:(gb+1)*block_bytes] = old[b*block_bytes:(b+1)*block_bytes]
            new = bytearray(nrows * rowbytes)
            for gb in range(48):
                b = 3 * (gb % 16) + (gb // 16)
                new[gb*block_bytes:(gb+1)*block_bytes] = buf[b*block_bytes:(b+1)*block_bytes]
            # round-trip: de-interleave then re-interleave must return original
            back = bytearray(nrows * rowbytes)
            for b in range(48):
                gb = 16 * (b % 3) + (b // 3)
                back[b*block_bytes:(b+1)*block_bytes] = new[gb*block_bytes:(gb+1)*block_bytes]
            assert bytes(back) == buf, f'round-trip failed for {name}'
            print(f'{name}: dry-run round-trip OK ({nrows} rows)')
    print('DRY-RUN PASSED. Artifact NOT modified.')

if __name__ == '__main__':
    main()
