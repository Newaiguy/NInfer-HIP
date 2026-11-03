@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
set CUDA_LAUNCH_BLOCKING=1
set NINFER_SAMPLE_PROBE=1
set NINFER_GGUF_MIX_PROBE=1
D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe "E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer" Hello --ctx 512 --max-new 8 --no-graph
echo EXIT=%ERRORLEVEL%