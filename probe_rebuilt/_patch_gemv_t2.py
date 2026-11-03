# Patch ternary_rowsplit_gemv.cuh + ternary_rowsplit_gemm.cu:
#   add t2_codec (iamwavecut bit0/bit1) support to every PQ2 gemv kernel and launcher.
import io

CUH = r"D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemv.cuh"
CU  = r"D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemm.cu"

# ---------------- CUH: tile kernel signature ----------------
s = open(CUH, encoding="utf-8").read()

s = s.replace(
    """void ternary_pq2_gemv_tile_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ codes,
                                  const std::uint8_t* __restrict__ scales,
                                  __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                  std::int32_t groups_per_row, std::int32_t tokens,
                                  std::int32_t out_row_stride) {""",
    """void ternary_pq2_gemv_tile_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ codes,
                                  const std::uint8_t* __restrict__ scales,
                                  __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                  std::int32_t groups_per_row, std::int32_t tokens,
                                  std::int32_t out_row_stride, std::int32_t t2_codec) {""")

# tile kernel decode
s = s.replace(
    """        const float weight0 = static_cast<float>(static_cast<int>(raw & 3u) - 1);
        const float weight1 = static_cast<float>(static_cast<int>((raw >> 2) & 3u) - 1);
        const float weight2 = static_cast<float>(static_cast<int>((raw >> 4) & 3u) - 1);
        const float weight3 = static_cast<float>(static_cast<int>((raw >> 6) & 3u) - 1);""",
    """        const float weight0 = t2_codec ? t2_field(raw & 3u)
                                       : static_cast<float>(static_cast<int>(raw & 3u) - 1);
        const float weight1 = t2_codec ? t2_field((raw >> 2) & 3u)
                                       : static_cast<float>(static_cast<int>((raw >> 2) & 3u) - 1);
        const float weight2 = t2_codec ? t2_field((raw >> 4) & 3u)
                                       : static_cast<float>(static_cast<int>((raw >> 4) & 3u) - 1);
        const float weight3 = t2_codec ? t2_field((raw >> 6) & 3u)
                                       : static_cast<float>(static_cast<int>((raw >> 6) & 3u) - 1);""")

# smem kernel signature
s = s.replace(
    """void ternary_pq2_gemv_smem_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ codes,
                                  const std::uint8_t* __restrict__ scales,
                                  __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                  std::int32_t groups_per_row) {""",
    """void ternary_pq2_gemv_smem_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ codes,
                                  const std::uint8_t* __restrict__ scales,
                                  __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                  std::int32_t groups_per_row, std::int32_t t2_codec) {""")

# smem kernel decode (dot_a / dot_b use the (raw & 3u) - 1 chain)
old_smem_decode = """        const float dot_a = fmaf(static_cast<float>(static_cast<int>(raw_a & 3u) - 1), low.x,
                                 fmaf(static_cast<float>(static_cast<int>((raw_a >> 2) & 3u) - 1),
                                      low.y,
                                      fmaf(static_cast<float>(static_cast<int>((raw_a >> 4) & 3u) - 1),
                                           high.x,
                                           static_cast<float>(static_cast<int>((raw_a >> 6) & 3u) - 1) *
                                               high.y)));
        const float dot_b = fmaf(static_cast<float>(static_cast<int>(raw_b & 3u) - 1), low.x,
                                 fmaf(static_cast<float>(static_cast<int>((raw_b >> 2) & 3u) - 1),
                                      low.y,
                                      fmaf(static_cast<float>(static_cast<int>((raw_b >> 4) & 3u) - 1),
                                           high.x,
                                           static_cast<float>(static_cast<int>((raw_b >> 6) & 3u) - 1) *
                                               high.y)));"""
new_smem_decode = """        const float dot_a = t2_codec
            ? fmaf(t2_field(raw_a & 3u), low.x,
                   fmaf(t2_field((raw_a >> 2) & 3u), low.y,
                        fmaf(t2_field((raw_a >> 4) & 3u), high.x,
                             t2_field((raw_a >> 6) & 3u) * high.y)))
            : fmaf(static_cast<float>(static_cast<int>(raw_a & 3u) - 1), low.x,
                   fmaf(static_cast<float>(static_cast<int>((raw_a >> 2) & 3u) - 1),
                        low.y,
                        fmaf(static_cast<float>(static_cast<int>((raw_a >> 4) & 3u) - 1),
                             high.x,
                             static_cast<float>(static_cast<int>((raw_a >> 6) & 3u) - 1) *
                                 high.y)));
        const float dot_b = t2_codec
            ? fmaf(t2_field(raw_b & 3u), low.x,
                   fmaf(t2_field((raw_b >> 2) & 3u), low.y,
                        fmaf(t2_field((raw_b >> 4) & 3u), high.x,
                             t2_field((raw_b >> 6) & 3u) * high.y)))
            : fmaf(static_cast<float>(static_cast<int>(raw_b & 3u) - 1), low.x,
                   fmaf(static_cast<float>(static_cast<int>((raw_b >> 2) & 3u) - 1),
                        low.y,
                        fmaf(static_cast<float>(static_cast<int>((raw_b >> 4) & 3u) - 1),
                             high.x,
                             static_cast<float>(static_cast<int>((raw_b >> 6) & 3u) - 1) *
                                 high.y)));"""
assert old_smem_decode in s, "smem decode block not found"
s = s.replace(old_smem_decode, new_smem_decode)

# smem_multi kernel signature
s = s.replace(
    """void ternary_pq2_gemv_smem_multi_kernel(const __nv_bfloat16* __restrict__ x,
                                        const std::uint8_t* __restrict__ codes,
                                        const std::uint8_t* __restrict__ scales,
                                        __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                        std::int32_t groups_per_row, std::int32_t tokens,
                                        std::int32_t out_row_stride, std::int32_t chunk_groups) {""",
    """void ternary_pq2_gemv_smem_multi_kernel(const __nv_bfloat16* __restrict__ x,
                                        const std::uint8_t* __restrict__ codes,
                                        const std::uint8_t* __restrict__ scales,
                                        __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                        std::int32_t groups_per_row, std::int32_t tokens,
                                        std::int32_t out_row_stride, std::int32_t chunk_groups,
                                        std::int32_t t2_codec) {""")

# smem_multi decode
old_multi = """                    w[r][0] = static_cast<float>(static_cast<int>(raw & 3u) - 1);
                    w[r][1] = static_cast<float>(static_cast<int>((raw >> 2) & 3u) - 1);
                    w[r][2] = static_cast<float>(static_cast<int>((raw >> 4) & 3u) - 1);
                    w[r][3] = static_cast<float>(static_cast<int>((raw >> 6) & 3u) - 1);"""
new_multi = """                    w[r][0] = t2_codec ? t2_field(raw & 3u)
                                       : static_cast<float>(static_cast<int>(raw & 3u) - 1);
                    w[r][1] = t2_codec ? t2_field((raw >> 2) & 3u)
                                       : static_cast<float>(static_cast<int>((raw >> 2) & 3u) - 1);
                    w[r][2] = t2_codec ? t2_field((raw >> 4) & 3u)
                                       : static_cast<float>(static_cast<int>((raw >> 4) & 3u) - 1);
                    w[r][3] = t2_codec ? t2_field((raw >> 6) & 3u)
                                       : static_cast<float>(static_cast<int>((raw >> 6) & 3u) - 1);"""
assert old_multi in s, "smem_multi decode block not found"
s = s.replace(old_multi, new_multi)

open(CUH, "w", encoding="utf-8", newline="\n").write(s)
print("CUH patched (kernels take t2_codec)")

# ---------------- CU: pass t2_codec at every launch ----------------
c = open(CU, encoding="utf-8").read()
t2_expr = "static_cast<std::int32_t>(w.qtype == QType::T2_G128_FP16)"

# launch_pq2_gemv (plain kernel, T==1)
c = c.replace(
    """        static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), w.n,
        groups_per_row);""",
    """        static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), w.n,
        groups_per_row, """ + t2_expr + """);""")

# launch_pq2_gemv_tile: plain kernel (tokens <= 1)
c = c.replace(
    """            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), w.n,
            groups_per_row);""",
    """            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), w.n,
            groups_per_row, """ + t2_expr + """);""")

# launch_pq2_gemv_tile: tile kernel (tokens > 1)
c = c.replace(
    """            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), w.n,
            groups_per_row, tokens, out_row_stride);""",
    """            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), w.n,
            groups_per_row, tokens, out_row_stride, """ + t2_expr + """);""")

# smem kernel launches (gpu_time + plain; both have identical call text up to groups)
c = c.replace(
    """                    static_cast<__nv_bfloat16*>(out.data) /* token 0 row-major = out */,
                    w.n, groups);""",
    """                    static_cast<__nv_bfloat16*>(out.data) /* token 0 row-major = out */,
                    w.n, groups, """ + t2_expr + """);""")

open(CU, "w", encoding="utf-8", newline="\n").write(c)
print("CU patched (launchers pass t2_codec)")
