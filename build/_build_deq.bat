@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
cd /d D:\ninfer-hip-migrate\build
hipcc --offload-arch=gfx1201 -mno-wavefrontsize64 -std=c++20 -O2 ^
  -D__HIP_PLATFORM_AMD__ -D__CUDACC__ -DGGML_USE_HIP -DRDNA4 ^
  -ID:\ninfer-hip-migrate\shim -ID:\ninfer-hip-migrate\ninfer\src ^
  -ID:\ninfer-hip-migrate\ninfer\include -ID:\ninfer-hip-migrate\ninfer\third_party ^
  -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src ^
  -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\include ^
  standalone_deq.cu -o standalone_deq.exe -LD:\ninfer-hip-migrate\build_nordc ^
  ..\build_nordc\ninfer_hip.lib
echo COMPILE_RC=%ERRORLEVEL%