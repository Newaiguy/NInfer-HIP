@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
cd /d D:\ninfer-hip-migrate\probe_rebuilt
hipcc.exe --offload-arch=gfx1201 -mno-wavefrontsize64 -std=c++20 -O2 -I D:\ninfer-hip-migrate\shim -I D:\ninfer-hip-migrate\ninfer\src -I D:\ninfer-hip-migrate\ninfer\include -I D:\ninfer-hip-migrate\rocwmma_include -D__HIP_PLATFORM_AMD__ -D__CUDACC__ -DGGML_USE_HIP -DRDNA4 -DNINFER_HW_WMMMA -DNINFER_K_TILE -DNINFER_ACCEPT_FORCE_SINGLE append_int4_probe.cu -o append_int4_probe.exe 2>&1
echo RC=%ERRORLEVEL%