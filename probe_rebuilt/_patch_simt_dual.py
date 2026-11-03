# Rewrite the SIMT decode kernel main loop: each warp processes TWO keys per batch
# (batch 4 -> 8 effective), halving the per-batch __syncthreads count at @100k.
import io

path = r"D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_simt.cuh"
s = open(path, encoding="utf-8").read()

# 1) shared arrays: s_batch becomes [QR][8] (4 warps x 2 keys)
old_shared = "    __shared__ float s_batch[QR][4];"
new_shared = "    __shared__ float s_batch[QR][8];  // 4 warps x 2 keys per batch"
assert s.count(old_shared) == 1, "s_batch decl"
s = s.replace(old_shared, new_shared)

# 2) main loop 191-301 with dual-key batches
old_loop = s[s.index("    for (int kb = split_start; kb < split_end; kb += Batch) {"):s.index("    if (tid == 0) {\n#pragma unroll\n        for (int r = 0; r < QR; ++r) {\n            partial_m[(q0 + r) * gridDim.y + split] = m[r] * scale;")]

new_loop = '''    for (int kb = split_start; kb < split_end; kb += 2 * Batch) {
        // Two keys per warp per batch: key_a = kb + warp (original), key_b = kb + Batch + warp.
        // All four warps cover 8 keys per batch, so the number of batches -- and therefore the
        // three __syncthreads() per batch -- is halved versus the single-key loop. This is the
        // dominant cost at long context (each CTA runs ~362 batches at 100k with 69 splits).
        const int key_a = kb + warp;
        const int key_b = kb + Batch + warp;
        float s[QR][2];
#pragma unroll
        for (int r = 0; r < QR; ++r) { s[r][0] = -CUDART_INF_F; s[r][1] = -CUDART_INF_F; }

        // ---- QK for key_a ----
        if (key_a < split_end) {
            if constexpr (KQ4) {
                const int page = block_table[key_a >> kPagedKVPageShift];
                const int page_off = key_a & kPagedKVPageMask;
                const std::int64_t code_off = q4_0_code_offset<Geometry::KVHeads>(
                    page, kv_head, page_off, (d0 / kQ4_0Block) * kQ4_0Block) + (d0 & 15);
                const std::int64_t scale_off = q4_0_scale_offset<Geometry::KVHeads>(
                    page, kv_head, page_off, d0);
                const std::uint64_t codes8 = *reinterpret_cast<const std::uint64_t*>(
                    reinterpret_cast<const std::uint8_t*>(cache_k) + code_off);
                const __half sc = cache_k_scale[scale_off];
                float fv[8];
                q4_0_dequant8(fv, codes8, (d0 & 16) == 0, sc);
#pragma unroll
                for (int r = 0; r < QR; ++r)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[r][0] += qr[r][j] * fv[j];
            } else if constexpr (KFp16) {
                const int page = block_table[key_a >> kPagedKVPageShift];
                const int page_off = key_a & kPagedKVPageMask;
                const __half* k_row =
                    reinterpret_cast<const __half*>(cache_k) +
                    paged_kv_element_offset<D, Geometry::KVHeads>(page, kv_head, page_off, 0) +
                    d0;
#pragma unroll
                for (int r = 0; r < QR; ++r)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[r][0] += qr[r][j] * __half2float(k_row[j]);
            } else {
                const __nv_bfloat16* k_row = simt_k_ptr<Geometry>(cache_k, block_table, kv_head,
                                                                  key_a, d0);
#pragma unroll
                for (int r = 0; r < QR; ++r)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[r][0] += qr[r][j] * __bfloat162float(k_row[j]);
            }
        }
        // ---- QK for key_b ----
        if (key_b < split_end) {
            if constexpr (KQ4) {
                const int page = block_table[key_b >> kPagedKVPageShift];
                const int page_off = key_b & kPagedKVPageMask;
                const std::int64_t code_off = q4_0_code_offset<Geometry::KVHeads>(
                    page, kv_head, page_off, (d0 / kQ4_0Block) * kQ4_0Block) + (d0 & 15);
                const std::int64_t scale_off = q4_0_scale_offset<Geometry::KVHeads>(
                    page, kv_head, page_off, d0);
                const std::uint64_t codes8 = *reinterpret_cast<const std::uint64_t*>(
                    reinterpret_cast<const std::uint8_t*>(cache_k) + code_off);
                const __half sc = cache_k_scale[scale_off];
                float fv[8];
                q4_0_dequant8(fv, codes8, (d0 & 16) == 0, sc);
#pragma unroll
                for (int r = 0; r < QR; ++r)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[r][1] += qr[r][j] * fv[j];
            } else if constexpr (KFp16) {
                const int page = block_table[key_b >> kPagedKVPageShift];
                const int page_off = key_b & kPagedKVPageMask;
                const __half* k_row =
                    reinterpret_cast<const __half*>(cache_k) +
                    paged_kv_element_offset<D, Geometry::KVHeads>(page, kv_head, page_off, 0) +
                    d0;
#pragma unroll
                for (int r = 0; r < QR; ++r)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[r][1] += qr[r][j] * __half2float(k_row[j]);
            } else {
                const __nv_bfloat16* k_row = simt_k_ptr<Geometry>(cache_k, block_table, kv_head,
                                                                  key_b, d0);
#pragma unroll
                for (int r = 0; r < QR; ++r)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[r][1] += qr[r][j] * __bfloat162float(k_row[j]);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int r = 0; r < QR; ++r) {
                s[r][0] += __shfl_xor_sync(0xffffffffu, s[r][0], off);
                s[r][1] += __shfl_xor_sync(0xffffffffu, s[r][1], off);
            }
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < QR; ++r) {
                s_batch[r][warp * 2]     = s[r][0];
                s_batch[r][warp * 2 + 1] = s[r][1];
            }
        __syncthreads();
        if (tid == 0) {
#pragma unroll
            for (int r = 0; r < QR; ++r) {
                float bmax = -CUDART_INF_F;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    if (kb + w < split_end) bmax = fmaxf(bmax, s_batch[r][w]);
                float bs = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    if (kb + w < split_end) bs += __expf(s_batch[r][w] * scale - bmax);
                m_upd[r] = bmax;
                l_batch[r] = bs;
            }
        }
        __syncthreads();
        float p[QR][2], alpha[QR];
#pragma unroll
        for (int r = 0; r < QR; ++r) {
            const float m_new = fmaxf(m[r], m_upd[r]);
            alpha[r] = __expf(m[r] - m_new);
            l[r]     = l[r] * alpha[r] + l_batch[r];
            m[r]     = m_new;
            p[r][0]  = (key_a < split_end) ? __expf(s[r][0] * scale - m_upd[r]) : 0.0f;
            p[r][1]  = (key_b < split_end) ? __expf(s[r][1] * scale - m_upd[r]) : 0.0f;
        }
        const bool any = key_a < split_end || key_b < split_end;
        if (any) {
            if constexpr (KQ4) {
                if (key_a < split_end) {
                    const int page = block_table[key_a >> kPagedKVPageShift];
                    const int page_off = key_a & kPagedKVPageMask;
                    const std::int64_t code_off = q4_0_code_offset<Geometry::KVHeads>(
                        page, kv_head, page_off, (d0 / kQ4_0Block) * kQ4_0Block) + (d0 & 15);
                    const std::int64_t scale_off = q4_0_scale_offset<Geometry::KVHeads>(
                        page, kv_head, page_off, d0);
                    const std::uint64_t codes8 = *reinterpret_cast<const std::uint64_t*>(
                        reinterpret_cast<const std::uint8_t*>(cache_v) + code_off);
                    const __half sc = cache_v_scale[scale_off];
                    float fv[8];
                    q4_0_dequant8(fv, codes8, (d0 & 16) == 0, sc);
#pragma unroll
                    for (int r = 0; r < QR; ++r)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            o[r][j] = o[r][j] * alpha[r] + p[r][0] * fv[j];
                }
                if (key_b < split_end) {
                    const int page = block_table[key_b >> kPagedKVPageShift];
                    const int page_off = key_b & kPagedKVPageMask;
                    const std::int64_t code_off = q4_0_code_offset<Geometry::KVHeads>(
                        page, kv_head, page_off, (d0 / kQ4_0Block) * kQ4_0Block) + (d0 & 15);
                    const std::int64_t scale_off = q4_0_scale_offset<Geometry::KVHeads>(
                        page, kv_head, page_off, d0);
                    const std::uint64_t codes8 = *reinterpret_cast<const std::uint64_t*>(
                        reinterpret_cast<const std::uint8_t*>(cache_v) + code_off);
                    const __half sc = cache_v_scale[scale_off];
                    float fv[8];
                    q4_0_dequant8(fv, codes8, (d0 & 16) == 0, sc);
#pragma unroll
                    for (int r = 0; r < QR; ++r)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            o[r][j] = o[r][j] * alpha[r] + p[r][1] * fv[j];
                }
            } else {
                if (key_a < split_end) {
                    const __half* v_row = simt_v_ptr<Geometry>(cache_v, block_table, kv_head,
                                                               key_a, d0);
#pragma unroll
                    for (int r = 0; r < QR; ++r)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            o[r][j] = o[r][j] * alpha[r] + p[r][0] * __half2float(v_row[j]);
                }
                if (key_b < split_end) {
                    const __half* v_row = simt_v_ptr<Geometry>(cache_v, block_table, kv_head,
                                                               key_b, d0);
#pragma unroll
                    for (int r = 0; r < QR; ++r)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            o[r][j] = o[r][j] * alpha[r] + p[r][1] * __half2float(v_row[j]);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < QR; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) o[r][j] *= alpha[r];
        }
        __syncthreads();  // guards the next batch's s_batch/m_upd writes
    }

'''

assert old_loop in s, "old loop not found"
s = s.replace(old_loop, new_loop)
open(path, "w", encoding="utf-8", newline="\n").write(s)
print("SIMT dual-key loop written")