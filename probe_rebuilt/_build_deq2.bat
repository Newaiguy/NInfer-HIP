@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
cd D:\ninfer-hip-migrate\build
"C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe" --offload-arch=gfx1201 -mno-wavefrontsize64 -std=c++20 -O2 -ID:\ninfer-hip-migrate\shim -ID:\ninfer-hip-migrate\ninfer\src -ID:\ninfer-hip-migrate\ninfer\include -ID:\ninfer-hip-migrate\ninfer\third_party -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\include -ID:\ninfer-hip-migrate\ninfer\third_party\cub -D__HIP_PLATFORM_AMD__ -D__CUDACC__ -DGGML_USE_HIP -DRDNA4 -DNINFER_HW_WMMMA -DNINFER_K_TILE standalone_deq_iq2xxs.cu D:\ninfer-hip-migrate\build_nordc\ninfer_hip.lib -o standalone_deq_iq2xxs.exe -lhipblas
echo BUILD_RC=%ERRORLEVEL%
