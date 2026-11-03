@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
set NINFER_GDN_STATE_PROBE=1
set NINFER_CONV_PROBE=1
set NINFER_CONV_STATE_DUMP=1
set NINFER_LAYER_PROBE=1
D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe "E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer" x --ctx 512 --ids D:\ninfer-hip-migrate\build\ids_official.txt --max-new 2 --no-graph 2>&1 | findstr /C:"convprobe" /C:"stateprobe" /C:"layer" /C:"decode" /C:"EXIT"
echo EXIT=%ERRORLEVEL%
