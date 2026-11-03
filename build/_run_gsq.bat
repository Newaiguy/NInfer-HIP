@echo off
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe "E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer" "Hello" --ctx 512 --max-new 8 --no-graph
echo EXIT=%ERRORLEVEL%
