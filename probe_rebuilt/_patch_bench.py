c = open("bench_gemv_wall.cu").read()

# 1. include the engine header (brings the engine's v9_pipe kernel)
inc = '''#include <hip/hip_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "ops/linear/ternary/ternary_rowsplit_gemv.cuh"'''
c = c.replace(
    "#include <hip/hip_runtime.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>",
    inc, 1)
c = c.replace("typedef unsigned long long ull;",
              "using namespace ninfer::ops;\nusing namespace ninfer::ops::detail;\ntypedef unsigned long long ull;", 1)

# 2. rename the bench-local t2f to avoid clashing with anything engine-side
c = c.replace("t2f(", "bench_t2f(")
c = c.replace("__device__ __forceinline__ float bench_t2f(unsigned f)",
              "__device__ __forceinline__ float bench_t2f(unsigned f)")

# 3. add the pipe report after the noldsm report
old = """    report("noldsm (DRAM+ALU)", bench_fn([&] {
        gemv_v9_variant<true, false><<<grid, kThreads, 0>>>(
            d_x, d_codes, d_scales, d_out, kRows, kGroups);
    }, 20));"""
new = old + """
    report("pipe (engine v9_pipe)", bench_fn([&] {
        ternary_pq2_gemv_smem_v9_pipe_kernel<true><<<grid, kThreads, smem>>>(
            d_x, d_codes, d_scales, d_out, kRows, kGroups);
    }, 20));"""
if "pipe (engine" not in c:
    c = c.replace(old, new, 1)

open("bench_gemv_wall.cu", "w").write(c)
print("patched:", "pipe (engine" in c)
