@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
set NINFER_GDN_STATE_PROBE=1
set NINFER_CONV_PROBE=1
set NINFER_ATTN_PROBE=1
set NINFER_SAMPLE_PROBE=1
set NINFER_DEBUG_LAYERS=1
D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe "E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer" x --ctx 1024 --ids D:\ninfer-hip-migrate\build\ids_chat.txt --max-new 4 --no-graph > gen_68probe.log 2>&1
echo EXIT=%ERRORLEVEL% >> gen_68probe.log
