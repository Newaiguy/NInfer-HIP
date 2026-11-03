# Add t2_codec to the three WMMA-family kernel signatures and their launch call sites.
f = r"D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_mma_prefill.cuh"
s = open(f, encoding="utf-8").read()

# 1) pq2_rowsplit_gemm_mma_kernel<Full> (software-fragment)
old = """void pq2_rowsplit_gemm_mma_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ codes,
                                  const std::uint8_t* __restrict__ scales,
                                  __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                  std::int32_t k, std::int32_t cols,
                                  std::int32_t out_row_stride) {"""
new = """void pq2_rowsplit_gemm_mma_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ codes,
                                  const std::uint8_t* __restrict__ scales,
                                  __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                  std::int32_t k, std::int32_t cols,
                                  std::int32_t out_row_stride, std::int32_t t2_codec) {"""
assert s.count(old) == 1, "gemm_mma signature"
s = s.replace(old, new)

# 2) pq2_rowsplit_wmma_kernel (smem-fragment WMMA v1) -- note 31-space column alignment
old = """void pq2_rowsplit_wmma_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint8_t* __restrict__ codes,
                              const std::uint8_t* __restrict__ scales,
                              __nv_bfloat16* __restrict__ out, std::int32_t rows,
                              std::int32_t k, std::int32_t cols,
                              std::int32_t out_row_stride) {"""
new = """void pq2_rowsplit_wmma_kernel(const __nv_bfloat16* __restrict__ x,
                               const std::uint8_t* __restrict__ codes,
                               const std::uint8_t* __restrict__ scales,
                               __nv_bfloat16* __restrict__ out, std::int32_t rows,
                               std::int32_t k, std::int32_t cols,
                               std::int32_t out_row_stride, std::int32_t t2_codec) {"""
assert s.count(old) == 1, "wmma v1 signature"
s = s.replace(old, new)

# 3) pq2_rowsplit_wmma2_body
old = """__device__ __forceinline__ void pq2_rowsplit_wmma2_body(const __nv_bfloat16* __restrict__ x,
                                                       const std::uint8_t* __restrict__ codes,
                                                       const std::uint8_t* __restrict__ scales,
                                                       __nv_bfloat16* __restrict__ out,
                                                       std::int32_t rows, std::int32_t k,
                                                       std::int32_t cols,
                                                       std::int32_t out_row_stride,
                                                       uint2* __restrict__ lut_storage) {"""
new = """__device__ __forceinline__ void pq2_rowsplit_wmma2_body(const __nv_bfloat16* __restrict__ x,
                                                       const std::uint8_t* __restrict__ codes,
                                                       const std::uint8_t* __restrict__ scales,
                                                       __nv_bfloat16* __restrict__ out,
                                                       std::int32_t rows, std::int32_t k,
                                                       std::int32_t cols,
                                                       std::int32_t out_row_stride,
                                                       uint2* __restrict__ lut_storage,
                                                       std::int32_t t2_codec) {"""
assert s.count(old) == 1, "wmma2 body signature"
s = s.replace(old, new)

# 4) All wmma2 kernel bodies pass t2_codec down (5 launch sites inside kernels call body).
s = s.replace(
    "out_row_stride, lut_storage);",
    "out_row_stride, lut_storage, t2_codec);")

# 5) The 4 wmma2 __global__ kernels need a t2_codec parameter so they can forward it.
#    They all have identical shape: (x, codes, scales, out, rows, k, cols, out_row_stride)
for name in ("pq2_rowsplit_wmma2_kernel", "pq2_rowsplit_wmma2_bn16_kernel",
             "pq2_rowsplit_wmma2_r32c16_kernel", "pq2_rowsplit_wmma2_r16c16_kernel",
             "pq2_rowsplit_wmma2_r32c32_kernel"):
    old = f"void {name}(const __nv_bfloat16* __restrict__ x,\n"
    old += "                                       const std::uint8_t* __restrict__ codes,\n"
    old += "                                       const std::uint8_t* __restrict__ scales,\n"
    old += "                                       __nv_bfloat16* __restrict__ out, std::int32_t rows,\n"
    old += "                                       std::int32_t k, std::int32_t cols,\n"
    old += "                                       std::int32_t out_row_stride) {"
    new = old.replace("std::int32_t out_row_stride) {", "std::int32_t out_row_stride,\n"
                                                       "                                       std::int32_t t2_codec) {")
    assert s.count(old) == 1, f"{name} signature"
    s = s.replace(old, new)

open(f, "w", encoding="utf-8", newline="\n").write(s)
print("mma_prefill.cuh kernels take t2_codec")
