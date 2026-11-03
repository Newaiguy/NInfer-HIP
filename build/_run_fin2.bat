@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
set NINFER_FINAL_HIDDEN_DUMP=1
set NINFER_SAMPLE_PROBE=1
D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe "E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer" "The capital of France is" --ctx 512 --max-new 1 --no-graph
echo EXIT=%ERRORLEVEL%
