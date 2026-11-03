@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=%PATH%;C:\Program Files\AMD\ROCm\7.2\bin
cd /d D:\ninfer-hip-migrate
hipcc --offload-arch=gfx1201 -mno-wavefrontsize64 -std=c++20 -O2 ^
 -ID:\ninfer-hip-migrate\shim -ID:\ninfer-hip-migrate\ninfer\src -ID:\ninfer-hip-migrate\ninfer\include ^
 -ID:\ninfer-hip-migrate\ninfer\third_party -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src ^
 -ID:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\include -ID:\ninfer-hip-migrate\ninfer\third_party\cub ^
 -ID:\ninfer-hip-migrate\ninfer\third_party\llama-jinja -ID:\ninfer-hip-migrate\ninfer\third_party\spdlog\include ^
 -D__HIP_PLATFORM_AMD__ -D__CUDACC__ -DGGML_USE_HIP -DRDNA4 -DNINFER_HW_WMMMA -DNINFER_K_TILE -DNINFER_ACCEPT_FORCE_SINGLE ^
 -Rpass-analysis=kernel-resource-usage -c ninfer\src\ops\softmax_attention\dense\causal_cache\prompt.cu -o build\_resusage.o > build\_resusage.txt 2>&1
echo RC=%ERRORLEVEL%
