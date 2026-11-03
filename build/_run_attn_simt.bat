@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
set NINFER_DEBUG_LAYERS=1
set NINFER_ATTN_PROBE=1
set NINFER_ATTN_SIMT=1
D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe "E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer" x --ctx 512 --ids D:\ninfer-hip-migrate\build\ids_hello.txt --max-new 1 --no-graph 2>&1 | grep -E "attnprobe|EXIT" | head -10
echo EXIT=%ERRORLEVEL%
