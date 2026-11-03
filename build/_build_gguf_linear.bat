@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
cd /d D:\ninfer-hip-migrate
hipcc --offload-arch=gfx1201 -mno-wavefrontsize64 -std=c++20 -O2 ^
  -D__HIP_PLATFORM_AMD__ -D__CUDACC__ -DNINFER_HW_WMMMA -DNINFER_K_TILE -DNINFER_ACCEPT_FORCE_SINGLE ^
  -ID:\ninfer-hip-migrate\shim -ID:\ninfer-hip-migrate\ninfer\src ^
  -ID:\ninfer-hip-migrate\ninfer\include -ID:\ninfer-hip-migrate\ninfer\third_party ^
  -ID:\ninfer-hip-migrate\ninfer\third_party\cub -ID:\ninfer-hip-migrate\ninfer\third_party\llama-jinja ^
  -ID:\ninfer-hip-migrate\ninfer\third_party\spdlog\include ^
  -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src ^
  -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\include ^
  -c ninfer\src\ops\linear\gguf\gguf_linear.cpp -o build_nordc\ops_linear_gguf_gguf_linear.cpp.o
echo HIPCC_RC=%ERRORLEVEL%